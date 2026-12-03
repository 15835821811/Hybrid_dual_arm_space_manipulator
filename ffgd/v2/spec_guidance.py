"""Calibrate the physical update and compare registered intervention locations."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch

from ..architecture_guard import LegacySentinel
from ..api import task_codec
from ..contracts import Candidate
from ..geometry import Geometry
from ..orchestration import atomic_json
from ..physics import DifferentiableTree, tensor
from ..problem_io import load_problem
from ..propagation import Propagator, native_subtree_momentum
from ..robot import Robot
from ..trajectory import knots
from ..validation import input_identity
from .campaign import BlockedWork, done
from .history import check_digest, digest, read_json
from .spec_dataset import _write_frozen
from .task_condition import estimate_task_hint


G0 = 'LEARNED_PRIOR_WITHOUT_GUIDANCE'
G1 = 'D_POST_OPTIMIZATION'
GUIDED = 'GUIDED_DIFFUSION'
TRANSPORTS = {'G2':'retain_network_noise', 'G3':'reconstruct_noise', 'G4':'direct_ddim_state'}


def reference_receipt(task_path, receipt_path, policy):
    """Evaluate the common endpoint provider once, reading the public task only."""
    state_name = read_json(task_path)['initial'].get('snapshot_file')
    state = None if state_name is None else task_path.parent/state_name
    identity = dict(public_problem_sha256=digest(task_path), public_initial_sha256=None if state is None else digest(state),
                    schema='ffgd_shared_public_reference_v2', policy=policy)
    if receipt_path.is_file():
        value = read_json(receipt_path)
        if any(value[key] != expected for key,expected in identity.items()):
            raise ValueError(f'Public reference receipt no longer matches {task_path}')
        return value
    guard = LegacySentinel(allowed_data_reads=[task_path] if state is None else [task_path,state], call_backend='trace')
    with guard:
        robot, snapshot, task, _ = load_problem(task_path)
        primary = estimate_task_hint(robot, snapshot, task, policy)
    audit = guard.report()
    if not audit['file_audit_enforced'] or audit['forbidden_calls']:
        raise ValueError('Cached endpoint estimation did not enforce the public-read-only contract')
    if primary is None:
        lanes = dict(estimate=None, fixed=None, equivalent_wall_seconds=0.)
        value = dict(identity, H0=lanes, PRIMARY=lanes, architecture_audit=audit)
    else:
        fixed = primary['fixed']
        baseline = primary
        if policy['strategy'] == 'H1':
            baseline = dict(fixed=fixed, chosen=primary['h0'], status='H0_USED',
                            costs=dict(initial_path_evaluations=1, jacobian_evaluations=0, trial_path_evaluations=0,
                                       propagation_mass_rows=primary['costs']['h0_reference_mass_rows']),
                            wall_seconds=fixed['wall_seconds']+primary['h0_reference_seconds'])
        value = dict(identity, H0=dict(estimate=baseline, fixed=fixed, equivalent_wall_seconds=baseline['wall_seconds']),
                     PRIMARY=dict(estimate=primary, fixed=fixed, equivalent_wall_seconds=primary['wall_seconds']),
                     architecture_audit=audit)
    _write_frozen(receipt_path, value)
    return value


def _options(work):
    path = work.root/'configs/ffgd/v2/guidance.json'
    options = read_json(path)
    if options['schema'] != 'ffgd_registered_guidance_v2':
        raise ValueError('Unregistered V2 physics intervention protocol')
    return dict(read_json(work.root/options['preset']), **options), path


def _shared_plan(work, options):
    from ffgd_v2_guidance_ablation import planning_preset

    checkpoint = read_json(work.output/'checkpoints/main_manifest.json')
    check_digest(checkpoint['checkpoint'],checkpoint['checkpoint_hash'])
    plan = planning_preset(work.root,options,checkpoint)
    plan.update(frontend_separate=True, selection_policy=options['score_policy'],
                nonlearned_mode_amplitude_rad=options['common_nonlearning_amplitude_rad'], detailed_diagnostics=True)
    if plan['total_physical_budget'] != work.config['initial_budgets']['physical_optimization']:
        raise ValueError('The development optimizer budget changed')
    return plan


def _methods(plan, options):
    from ffgd_v2_guidance_ablation import baseline_plan

    methods = {'G0':(G0,baseline_plan(plan, True)), 'G1':(G1,baseline_plan(plan, False))}
    for key, name in TRANSPORTS.items():
        trial = deepcopy(plan)
        trial['budget']['sampling'].update(guidance_transport=name, guidance_placement=options['g2_g3_g4_placement'])
        methods[key] = (GUIDED,trial)
    for name in options['g2_alternate_placements']:
        trial = deepcopy(methods['G2'][1])
        trial['budget']['sampling']['guidance_placement'] = name
        methods['G2_'+name] = (GUIDED,trial)
    return methods


def verify_update(work):
    from ..calibration_constraints import energy_gradients

    report = work.output/'ablations/update_audit.json'
    gradients = energy_gradients(work.log_dir,count=1,control_points=24,collision_aggregation='violation_norm',
                                 bodyframe_backend=True,joint_peak_penalty=True,full_path_backend=True,
                                 boundary_origin='initial_position',task_objective='tolerance_violation_norm')
    if not gradients['passed'] or any(row['free_dim'] != 323 for row in gradients['rows']):
        atomic_json(report, dict(gradient_checks=gradients, passed=False))
        raise ValueError(f'The common full-space direction derivative audit failed: {report}')
    log = work.log_dir/'guidance_tests.log'
    args=[sys.executable,'-m','pytest','-q','ffgd/tests/test_v2_guidance.py','ffgd/tests/test_baselines.py']
    process=subprocess.run(args,cwd=work.root,capture_output=True,encoding='utf-8',errors='replace')
    log.write_text(process.stdout+process.stderr,encoding='utf-8')
    if process.returncode:
        raise ValueError(f'Guidance trust region or V1 compatibility tests failed: {log}')
    atomic_json(report, dict(passed=True, gradient_checks=gradients, control_cap_rad=.05, full_free_dimension=323,
                             software_tests_exit=process.returncode, shared_updater='ffgd.diffusion.build_guidance_step'))
    return done([report,log], '全自由空间物理方向导数、共同更新器、信赖域和 V1 回归通过')


def _development(work, options, output):
    from ffgd_v2_hint16 import _check_public_case, _planner_snapshot

    directory = work.output/'diagnostics/hint16'
    frozen = read_json(directory/'manifest.json')
    per_layer = Counter()
    chosen = []
    for row in frozen['problems']:
        layer = row['stratum']
        if per_layer[layer] >= options['development_tasks_per_stratum']:
            continue
        path = _check_public_case(directory/'public', row)
        chosen.append(dict(row, public_file=str(path)))
        per_layer[layer]+=1
    backend, source = _planner_snapshot(work.root,output)
    plan = _shared_plan(work,options)
    methods = _methods(plan,options)
    frozen_protocol = output/'protocol.json'
    _write_frozen(frozen_protocol, dict(task_selection='First registered tasks from each Hint16 stratum',
                                       tasks=chosen, counts=dict(per_layer),
                                       methods={name:list(config) for name,config in methods.items()},
                                       source_sha256=source, checkpoint_sha256=digest(plan['checkpoint']),
                                       numerical_profile_sha256=digest(plan['profile'])))
    return backend, source, chosen, methods


def _measure_guidance(work, backend, source, folder, task, methods):
    from ffgd_v2_guidance_ablation import paired_initializers, run_budgeted_case

    problem = Path(task['public_file'])
    policy = read_json(work.output/'diagnostics/endpoint_decision.json')
    reference = folder/'public_hint.json'
    reference_receipt(problem,reference,policy)
    reference_input = dict(path=str(reference),sha256=digest(reference),strategy='PRIMARY')
    stages = {}
    for key, (kind, plan) in methods.items():
        work.progress(dict(operation='MATCHED_GUIDANCE_MATRIX', task=task['id'], mechanism=key))
        configured = dict(plan, public_hint_receipt=reference_input,
                          detailed_diagnostics=kind != G1)
        entry = folder/key
        identity = sha256(entry.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
        stages[key] = run_budgeted_case(entry, problem, kind, configured, backend, source,
                                        runtime_root=work.output/'cli_runtime'/identity)
    paired_initializers(stages, 'G0','G1')
    origins={stage['public_reference_origin_sha256'] for stage in stages.values() if stage['run'] is not None}
    if len(origins)>1:
        raise ValueError('Matched guidance methods did not use the same residual origin')
    return stages


def _direct_cost_operand(problem, manifest, bound):
    from .task_condition import EndpointHint, residual_codec

    robot, snapshot, task, _ = load_problem(problem)
    estimate = manifest['public_prior']['endpoint_estimate']
    codec = residual_codec(robot, snapshot, task, None if estimate is None else EndpointHint.from_estimate(estimate))
    if (sha256(snapshot.state.tobytes()).hexdigest() != manifest['initial_state_hash']
            or sha256(codec.offset.tobytes()).hexdigest() != manifest['public_reference_origin_sha256']):
        raise ValueError('G4 audit could not reproduce the public residual origin')
    grid = np.unique(np.r_[np.linspace(0., task.duration, manifest['guide_uniform_intervals']+1),
                           knots(codec.n)*task.duration, [pose.time for pose in task.poses],
                           [t for interval in task.intervals for t in (interval.start, interval.end)],
                           [t for pulse in task.target_force_pulses for t in (pulse.start, (pulse.start+pulse.end)/2, pulse.end)]])
    if len(grid) != manifest['guide_grid_points']:
        raise ValueError('G4 audit could not reproduce the physical guide grid')
    scale = manifest['physical_coordinate_scale']

    def smoothness(state):
        free = scale * ((bound['mean'] + bound['scale'] * state.astype(np.float64)) / scale)
        acceleration = codec.evaluate(tensor(free), grid, 2)
        return float(torch.trapezoid(acceleration.square().mean(-1), tensor(grid))/task.duration)

    return smoothness


def _audit_update_counts(updates, counts, sampling, folder):
    expected = dict(energy_evaluations=sum(1+row['trials'] for row in updates),
                    gradient_evaluations=len(updates), local_metric_refreshes=sampling.guide_steps)
    if counts != expected or any(
        not 1 <= row['trials'] <= sampling.line_trials
        or row['trials'] != len(row['trial_evaluations'])
        or row['proposed_maximum_control_change'] > sampling.max_control_change+1.e-12
        or row['accepted_maximum_control_change'] > sampling.max_control_change+1.e-12
        for row in updates
    ):
        raise ValueError(f'Guidance trace disagrees with physical calls or control cap: {folder}')


def _audit_mechanism_candidate(key, folder, raw, sampling, alpha, nodes, atol, bound=None, smoothness=None):
    from ..diffusion import guidance_indices

    identity = dict(seed=raw['seed'], index=raw['index'], candidate_status=raw['status'],
                    observed_network_calls=raw['observed_network_calls'])
    raw_file = folder/'candidate.json'
    if not raw['sampled']:
        return dict(identity, status='INCOMPLETE_SAMPLING', trace_sha256={str(raw_file):digest(raw_file)})
    if raw['observed_network_calls'] != len(nodes) or raw['ddim_noise_levels'] != nodes:
        raise ValueError(f'Observed DDIM nodes differ from the registered schedule: {folder}')
    counts = raw['total_physical_counts']
    if key == 'G1':
        optimization, initializer = folder/'optimization_result.json', folder/'initial_free.npy'
        post = read_json(optimization)
        initial = np.load(initializer, allow_pickle=False)
        steps = post['trace']
        if (raw['initializer'] != 'UNGUIDED_DDIM' or raw['initial_hash'] != sha256(initial.tobytes()).hexdigest()
                or post['status'] != 'FINISHED' or [row['index'] for row in steps] != list(range(sampling.guide_steps))
                or any(row['noise_level'] != 0 or len(row['updates']) != sampling.updates_per_step for row in steps)
                or {name:post[name] for name in counts} != counts):
            raise ValueError(f'Post-optimization evidence differs from its registered budget or initializer: {folder}')
        _audit_update_counts([update for row in steps for update in row['updates']], counts, sampling, folder)
        return dict(identity, status='OBSERVED', physical_counts=counts, post_optimization_steps=len(steps),
                    trace_sha256={str(path):digest(path) for path in (raw_file,optimization,initializer)})

    trace_file, arrays_file = folder/'denoising.json', folder/'denoising.npz'
    observed_file, noise_file = folder/'observed_network_inputs.npy', folder/'initial_noise.npy'
    candidate_file = folder/'candidate.npz'
    trace = read_json(trace_file)
    with np.load(arrays_file, allow_pickle=False) as data:
        inputs, clean, guided, outputs = (data[name] for name in ('input','clean','guided','output'))
    observed = np.load(observed_file, allow_pickle=False)
    noise = np.load(noise_file, allow_pickle=False)
    placement = set(guidance_indices(sampling))
    transport = TRANSPORTS.get(key, sampling.guidance_transport)
    direct = transport == 'direct_ddim_state'
    reconstructed = transport == 'reconstruct_noise'
    if (len(trace) != len(nodes) or inputs.ndim != 2 or len(inputs) != len(nodes)
            or observed.shape != (len(nodes),1,inputs.shape[1])
            or any(values.shape != inputs.shape or not np.isfinite(values).all() for values in (inputs,clean,guided,outputs))
            or inputs.dtype != np.float32 or outputs.dtype != np.float32 or clean.dtype != np.float64 or guided.dtype != np.float64
            or sampling.guidance_transport != transport or raw['post_sampling_trajectory_repair_calls'] != 0
            or not np.array_equal(inputs, observed[:,0]) or not np.array_equal(outputs[:-1], observed[1:,0])
            or not np.array_equal(inputs[0], noise) or raw['initial_noise_hash'] != sha256(noise.tobytes()).hexdigest()):
        raise ValueError(f'Observed network inputs, initial noise or DDIM trace differ: {folder}')
    with np.load(candidate_file, allow_pickle=False) as candidate:
        final_free = bound['mean']+bound['scale']*outputs[-1].astype(np.float64)
        if not np.array_equal(candidate['free'], final_free):
            raise ValueError(f'Final candidate differs from the last DDIM output: {folder}')

    consumed, contrast, equivalence_errors, objective_errors, updates = [], [], [], [], []
    for index, row in enumerate(trace):
        active = index in placement
        if (row['index'] != index or row['noise_level'] != nodes[index] or row['active'] != active
                or len(row['updates']) != (sampling.updates_per_step if active else 0)
                or row['guidance_transport'] != transport
                or row['intervention_space'] != ('ddim_state' if direct else 'predicted_clean')
                or row['decomposition_reference'] != ('guided_clean' if reconstructed else 'network_clean')):
            raise ValueError(f'Guidance trace has the wrong intervention at step {index}: {folder}')
        updates.extend(row['updates'])
        current = alpha[nodes[index]]
        following = alpha[nodes[index+1]] if index+1 < len(nodes) else 1.
        a, sigma, a_next, sigma_next = np.sqrt([current,1.-current,following,1.-following]).astype(np.float32)
        x, x0, z, actual = inputs[index], clean[index].astype(np.float32), guided[index].astype(np.float32), outputs[index]
        unguided = a_next*x0+sigma_next*((x-a*x0)/sigma)
        retained = a_next*z+sigma_next*((x-a*x0)/sigma)
        expected = retained
        if direct:
            expected = z
        elif reconstructed:
            expected = a_next*z+sigma_next*((x-a*z)/sigma)
        accepted = any(update['accepted'] for update in row['updates'])
        if not np.array_equal(expected, actual) or (not accepted and not np.array_equal(actual, unguided)):
            raise ValueError(f'Production DDIM transition has incorrect operands at step {index}: {folder}')
        if key == 'G2':
            unit_a, unit_sigma, next_a, next_sigma = np.sqrt([current,1.-current,following,1.-following])
            baseline64 = next_a*clean[index]+next_sigma*((x-unit_a*clean[index])/unit_sigma)
            actual64 = next_a*guided[index]+next_sigma*((x-unit_a*clean[index])/unit_sigma)
            equivalent64 = baseline64+next_a*(guided[index]-clean[index])
            equivalence_errors.append(float(np.max(abs(actual64-equivalent64))))
            if equivalence_errors[-1] > atol:
                raise ValueError(f'G2 state-plus-scaled-delta identity failed at step {index}: {folder}')
        if direct and active:
            measured = row['energies_before_guidance']['smoothness']
            at_next, at_clean = smoothness(unguided), smoothness(x0)
            if not np.isclose(measured, at_next, atol=atol, rtol=atol):
                raise ValueError(f'G4 guide cost was not evaluated at the unguided DDIM output at step {index}: {folder}')
            objective_errors.append(abs(at_next-measured))
            if not np.isclose(measured, at_clean, atol=atol, rtol=atol):
                contrast.append(index)
        if reconstructed and index+1 < len(nodes) and not np.array_equal(actual, retained):
            contrast.append(index)
        if index+1 < len(nodes) and accepted and not np.array_equal(actual, unguided):
            consumed.append(index)
    _audit_update_counts(updates, counts, sampling, folder)
    return dict(identity, status='OBSERVED', transport=transport, no_post_sampling_repair=True,
                exact_float32_transition=True, exact_observed_network_inputs=True, physical_counts=counts,
                nonfinal_changed_steps_consumed=consumed, distinct_operand_steps=contrast,
                planner_reported_nonfinal_steps=raw.get('nonfinal_guided_steps_consumed'),
                g2_equivalence_max_absolute_error=max(equivalence_errors, default=None),
                direct_smoothness_max_absolute_error=max(objective_errors, default=None),
                trace_sha256={str(path):digest(path) for path in (raw_file,trace_file,arrays_file,observed_file,noise_file,candidate_file)})


def _audit_mechanism(key, stage, problem, checkpoint, atol):
    from ..diffusion import SamplingBudget, sampling_schedule
    from ..model_io import bind_free_coordinates

    if stage['run'] is None:
        return dict(run=None, status='NO_PLANNING_RUN', nonfinal_updates=0, candidate_evidence=[
            dict(seed=row['seed'], index=row['candidate_index'], candidate_status=row['status'], status='NO_PLANNING_RUN')
            for row in stage['records']])
    run = Path(stage['run'])
    manifest_path = run/'planning_manifest.json'
    manifest = read_json(manifest_path)
    sampling = SamplingBudget(**manifest['budget']['sampling'])
    alpha, nodes = sampling_schedule(sampling)
    alpha, nodes = alpha.numpy(), list(nodes)
    rows = [read_json(run/f"candidate_{row['candidate_index']:03d}"/'candidate.json') for row in stage['records']]
    if [row['seed'] for row in rows] != manifest['budget']['seeds']:
        raise ValueError(f'Mechanism candidate identities differ from the frozen seeds: {run}')
    bound, smoothness = None, None
    if key != 'G1' and any(row['sampled'] for row in rows):
        bound = bind_free_coordinates(checkpoint, read_json(problem)['task']['duration'])
        if key == 'G4':
            smoothness = _direct_cost_operand(problem, manifest, bound)
    evidence = [_audit_mechanism_candidate(key, run/f"candidate_{row['index']:03d}", row, sampling,
                                           alpha, nodes, atol, bound, smoothness) for row in rows]
    return dict(run=str(run), status='OBSERVED' if any(row['status']=='OBSERVED' for row in evidence) else 'INCOMPLETE_SAMPLING',
                nonfinal_updates=sum(len(row.get('nonfinal_changed_steps_consumed',[])) for row in evidence),
                network_calls=[row['observed_network_calls'] for row in evidence], candidate_evidence=evidence,
                manifest_sha256=digest(manifest_path))


def verify_mechanisms(work):
    from ffgd_v2_guidance_ablation import paired_initializers

    options, _ = _options(work)
    output = work.output/'ablations/guidance'
    backend, source, tasks, methods = _development(work,options,output)
    checkpoint = torch.load(methods['G4'][1]['checkpoint'], map_location='cpu', weights_only=False)
    probes=[]
    confirmed=set()
    matched_initializers = 0
    for task in tasks:
        folder=output/'tasks'/task['id']
        arms=_measure_guidance(work,backend,source,folder,task,{key:methods[key] for key in ('G0','G1','G2','G3','G4')})
        info={}
        for key, stage in arms.items():
            if len(stage['records'])!=len(options['candidate_seeds']):
                raise ValueError('Guidance contract probe missed a candidate')
            info[key] = _audit_mechanism(key, stage, Path(task['public_file']), checkpoint, options['equivalence_float64_atol'])
            if any(row.get('nonfinal_changed_steps_consumed') and (key=='G2' or row['distinct_operand_steps'])
                   for row in info[key]['candidate_evidence']):
                confirmed.add(key)
        paired = paired_initializers(arms, 'G0', 'G1')
        matched_initializers += paired
        probes.append(dict(task=task['id'], modes=info, paired_bare_and_post_initializers=paired))
        if confirmed == set(TRANSPORTS) and matched_initializers:
            break
    checks = work.output/'ablations/guidance_contract.json'
    record = dict(schema='ffgd_guidance_trace_audit_v2', probes=probes, verified_nonfinal_modes=sorted(confirmed),
                  state_equivalence_atol=options['equivalence_float64_atol'],
                  post_equals_bare_start=bool(matched_initializers), paired_initializers=matched_initializers,
                  probe_protocol_sha256=digest(output/'protocol.json'))
    if confirmed != set(TRANSPORTS) or not matched_initializers:
        failure = work.log_dir/'guidance_contract_failure.json'
        atomic_json(failure, record)
        raise ValueError(f'Guidance consumption or the bare/post initializer pair lacks evidence: {failure}')
    _write_frozen(checks, record)
    return done([checks], 'G0–G4 的实际调用、G1 初值配对和非末步引导传递已核验')


def _summarize_observed_budget(stages, measures):
    from ffgd_compare_joint_pairs import distribution

    rows = [row for stage in stages for row in stage['records']]
    measured = [row for row in rows if not row.get('accounting_incomplete')]
    return dict(observed_budget={measure:distribution(row['accounting'][measure] for row in measured)
                                 for measure in measures}, measured_backend_count_rows=len(measured),
                unmeasured_backend_count_rows=len(rows)-len(measured))


def compare_guidance(work):
    from ffgd_analyze_joint_pair_test import method_stats
    from ffgd_compare_joint_pairs import distribution

    options, _ = _options(work)
    output = work.output/'ablations/guidance'
    backend,source,tasks,methods = _development(work,options,output)
    keys = tuple(methods)
    rows = []
    for index,task in enumerate(tasks):
        shift = index % len(keys)
        order = keys[shift:] + keys[:shift]
        ordered = {key:methods[key] for key in order}
        arms = _measure_guidance(work,backend,source,output/'tasks'/task['id'],task,ordered)
        rows.append(dict(task,stages=arms,order=list(order)))
    summary = {key:method_stats(rows,key,options['wall_checkpoints_seconds']) for key in keys}
    for key in keys:
        observed = [r['stages'][key] for r in rows]
        summary[key]['pullback_fraction'] = distribution(value for stage in observed for row in stage['records']
                                                         for value in row['pullback'] if value is not None)
        summary[key].update(_summarize_observed_budget(observed,options['total_physical_budget']))
    inloop = [key for key in keys if key not in ('G0','G1')]
    chosen = max(inloop,key=lambda key:(summary[key]['tasks_passed'],summary[key]['candidate_passes'],-keys.index(key)))
    comparison,schedule = output/'comparison.json',output/'schedule_comparison.json'
    _write_frozen(comparison,dict(tasks=len(rows),cases=rows,methods=summary,selected_inloop=chosen,source_sha256=source))
    _write_frozen(schedule,dict(methods={key:summary[key] for key in inloop if key.startswith('G2')},
                                selection_order=['strict_tasks','strict_candidates','registered_order'],
                                selected_inloop=chosen, main_candidate_budget=options['total_physical_budget']))
    report = output/'report.md'
    report.write_text(f'# 去噪引导开发消融\n\n共 {len(rows)} 个开发任务，每个方法使用三枚配对种子。\n\n'
                      f'选定的去噪内配置为 `{chosen}`。通过率、失败门与调用量见 [comparison.json](comparison.json)。\n', encoding='utf-8')
    return done([comparison,schedule,report], f'同预算五种机制和三种 G2 位置完成配对对照，保留 {chosen}')


def audit_baselines(work):
    from ffgd_v2_guidance_ablation import NONLEARNED, paired_initializers, run_budgeted_case
    from ffgd_v2_prior_ablation import _path_signatures

    options, _ = _options(work)
    output = work.output/'ablations/guidance'
    backend, source, _, _ = _development(work,options,output)
    analysis = read_json(output/'comparison.json')
    plan = _shared_plan(work,options)
    records = []
    strata = set()
    full_template_groups = set()
    matched_templates = matched_initializers = 0
    for case in analysis['cases']:
        if case['stratum'] in strata:
            continue
        strata.add(case['stratum'])
        problem = Path(case['public_file'])
        shared = output/'tasks'/case['id']/'public_hint.json'
        comparisons = {name:case['stages'][key] for name,key in (('B3','G0'),('B4','G1'),('B5',analysis['selected_inloop']))}
        for name, method in zip(('B0','B1','B2'),NONLEARNED):
            receipt = dict(path=str(shared),sha256=digest(shared),strategy='PRIMARY' if name=='B2' else 'H0')
            trial = dict(plan,public_hint_receipt=receipt,detailed_diagnostics=False)
            entry = work.output/'ablations/baselines'/case['id']/name
            identity = sha256(entry.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
            stage = run_budgeted_case(entry, problem, method, trial, backend, source,
                                      runtime_root=work.output/'cli_runtime'/identity)
            templates = [None] * len(stage['records'])
            if stage['run'] is not None:
                raw = read_json(Path(stage['run'])/'planning_result.json')
                templates = [candidate.get('initializer') for candidate in raw['records']]
            stage['templates'] = templates
            if len(templates) == 3 and all(template is not None for template in templates):
                full_template_groups.add(name)
            comparisons[name] = stage
        template_pairs = [(left, right) for left, right in zip(comparisons['B1']['templates'], comparisons['B2']['templates'])
                          if left is not None and right is not None]
        reference_stages = [comparisons[key] for key in ('B2','B3','B4','B5') if comparisons[key]['run'] is not None]
        if (any(left != right for left, right in template_pairs) or
                len({stage['public_reference_origin_sha256'] for stage in reference_stages}) > 1):
            raise ValueError('B1/B2 templates or B2–B5 public residual references diverged')
        paired = paired_initializers({key:comparisons[key] for key in ('B3','B4','B5')}, 'B3','B4')
        diversity = {key:_path_signatures(stage, problem) if stage['run'] is not None else []
                     for key, stage in comparisons.items()}
        matched_templates += len(template_pairs)
        matched_initializers += paired
        records.append(dict(task=case['id'], stratum=case['stratum'], comparisons=comparisons, path_diversity=diversity,
                            compared_B1_B2_templates=len(template_pairs), paired_B3_B4_initializers=paired))
    report = work.output/'ablations/baseline_audit.json'
    measurement = dict(tasks=records, candidates_per_method=3, physical_budget=plan['total_physical_budget'],
                       same_nonlearning_amplitude_rad=options['common_nonlearning_amplitude_rad'],
                       full_nonlearning_template_groups=sorted(full_template_groups), compared_B1_B2_templates=matched_templates,
                       paired_B3_B4_initializers=matched_initializers)
    if full_template_groups != {'B0','B1','B2'} or not matched_templates or not matched_initializers:
        failure = work.log_dir/'baseline_contract_failure.json'
        atomic_json(failure, measurement)
        raise ValueError(f'Nonlearning initialization evidence is incomplete: {failure}')
    _write_frozen(report, measurement)
    return done([report], '六组开发样例的实际三候选、初值配对、公开残差原点和路径差异通过核查')


def calibrate_physics(work):
    torch.set_num_threads(1)
    options, _ = _options(work)
    test = read_json(work.root/work.config['test96_config'])
    profile_file = work.root/'configs/ffgd/numerical_profile_v1.json'
    profile = read_json(profile_file)
    smoke = read_json(work.output/'datasets/task_family_smoke/manifest.json')
    file = Path(next(row['path'] for row in smoke['families'] if row['kept']))
    problem = file.parent/'public/problem.json'
    robot,snapshot,initial_task,_ = load_problem(problem)
    archive = file.parent/'offline/learning_views.npz'
    with np.load(archive,allow_pickle=False) as archived:
        control = archived['control'][0].copy()
    tree = DifferentiableTree(robot)
    tree.use_momentum_mass_rows = tree.use_batched_bodyframe_momentum = True
    prop = Propagator(tree,snapshot)
    scratch = robot.restore(snapshot)
    if np.max(abs(prop.H.numpy())) > 1e-12:
        raise ValueError('Reference duration comparison requires a zero-momentum initial snapshot')
    rows = []
    for duration in test['numerical_calibration_durations_s']:
        task = replace(initial_task,duration=duration,poses=tuple(replace(p,time=duration) for p in initial_task.poses))
        codec = task_codec(robot,snapshot,task,24,origin='initial_position',parameter_basis='interior_cosine')
        free = codec.encode(control)
        grid = np.linspace(0.,duration,65)
        with torch.no_grad():
            prediction = prop.rollout(codec,tensor(free),grid=grid)
            _, torque = tree.path_kinematics_actuation(prediction['qpos'],prediction['velocity'],prediction['qdd'])
        native_q,native_v = prop.native_rollout(codec,free,len(grid)-1,grid)
        pos_error = float(np.max(abs(prediction['qpos'].numpy()-native_q)))
        vel_error = float(np.max(abs(prediction['velocity'].numpy()-native_v)))
        momentum = np.zeros(6)
        native_torque = []
        b,a = robot.base_dofs,robot.dof_ids
        for state,velocity,qdd in zip(native_q,native_v,codec.evaluate(free,grid,2)):
            scratch.qpos[:],scratch.qvel[:]=state,velocity
            mujoco.mj_forward(robot.model,scratch)
            momentum=np.maximum(momentum,abs(native_subtree_momentum(robot,scratch,forward=False)))
            mass = robot.mass(scratch)
            bias = scratch.qfrc_bias-scratch.qfrc_passive
            driven_accel = robot.B @ qdd
            base_accel = -np.linalg.solve(mass[np.ix_(b,b)],mass[np.ix_(b,a)]@driven_accel+bias[b])
            native_torque.append(mass[np.ix_(a,b)]@base_accel+mass[np.ix_(a,a)]@driven_accel+bias[a])
        torque_error = float(np.max(abs(torque.numpy()-native_torque)))
        lin,ang = float(np.linalg.norm(momentum[:3])),float(np.linalg.norm(momentum[3:]))
        passed = (max(pos_error,vel_error)<=options['propagation_absolute_atol']
                  and lin<=profile['momentum_linear_kg_m_s'] and ang<=profile['momentum_angular_kg_m2_s']
                  and torque_error<=options['actuator_absolute_atol_nm'])
        rows.append(dict(duration_seconds=duration,qpos_difference=pos_error,qvel_difference=vel_error,
                         max_actuator_difference_nm=torque_error, linear_momentum=lin, angular_momentum=ang,
                         drive_channels=torque.shape[1], passed=passed))
    report = work.output/'ablations/physics_calibration.json'
    atomic_json(report,dict(reference_sha256=digest(archive),problem_sha256=digest(problem),records=rows,
                            threshold_profile=profile,numerical_profile_sha256=digest(profile_file),
                            absolute_tolerances=dict(propagation=options['propagation_absolute_atol'],actuator_nm=options['actuator_absolute_atol_nm']),
                            comparison='differentiable and native same-formula rollout along one normalized static-start path'))
    if not all(row['passed'] for row in rows):
        raise ValueError(f'Native/differentiable physics calibration differences exceed thresholds: {report}')
    return done([report], '4.5–16 秒的基座传播、初始动量和 67 路力矩一致性通过数值核对')


def audit_selection(work):
    from .ranking import SEPARATE_NAMES, SEPARATE_WEIGHTS

    args=[sys.executable,'-m','pytest','-q','ffgd/tests/test_v2_guidance.py','ffgd/tests/test_selection.py']
    result=subprocess.run(args,cwd=work.root,capture_output=True,encoding='utf-8',errors='replace')
    log=work.log_dir/'selection_tests.log'
    log.write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise ValueError(f'Selection software tests failed: {log}')
    robot=Robot()
    geometry=Geometry(robot)
    baseline=robot.new_data()
    values=geometry.native_distances(baseline.qpos)
    actual=geometry.native_scan(baseline,include_continuum=True,split_clearance=True)
    for key, mask in [('minimum_self',geometry.self_pairs),('minimum_external',geometry.external_pairs)]:
        if mask.any():
            np.testing.assert_allclose(actual[key],values[mask].min(),rtol=0.,atol=1e-10)
        elif actual[key] is not None:
            raise ValueError('Absent geometry category received a measured clearance')
    np.testing.assert_allclose(actual['minimum'],values.min(),rtol=0.,atol=1e-10)
    report=work.output/'ablations/selection_audit.json'
    atomic_json(report,dict(weights=dict(zip(SEPARATE_NAMES,SEPARATE_WEIGHTS)),actual_native_clearances=actual,
                            read_only=True,v1_score_preserved=True,test_log=str(log)))
    return done([report,log], '硬验收后 Pareto、分离净空、同分规则与 V1 选择兼容性通过')


def _committed_test96(work, freeze):
    state_file = work.output/'campaign_state.json'
    state = read_json(state_file) if state_file.is_file() else {}
    completed = state.get('work_units', {}).get('T52', {})
    if completed.get('status') != 'DONE':
        return None
    directory = work.output/'benchmarks/test96'
    comparison, audit = directory/'comparison.json', directory/'audit.json'
    committed = [row for row in completed.get('outputs', []) if Path(row['path']).resolve() == audit.resolve()]
    if len(committed) != 1:
        raise ValueError('T52 DONE must identify its committed formal audit')
    check_digest(audit, committed[0]['sha256'])
    checks = read_json(audit)
    check_digest(comparison, checks['comparison_sha256'])
    suite = read_json(comparison)
    check_digest(freeze, suite['freeze_sha256'])
    return comparison,audit,suite,checks


def _formal_no_b5_strict_pass(work, freeze, development_receipt):
    """Record an audited scientific negative without satisfying the T46 success gate."""
    from .spec_test96 import _planning_observation_coverage

    formal = _committed_test96(work,freeze)
    if formal is None:
        return None
    comparison,audit,suite,checks = formal
    configuration = work.root/work.config['test96_config']
    check_digest(configuration, read_json(freeze)['test96_config_sha256'])
    seeds = read_json(configuration)['candidate_seeds']
    cases = suite['cases']
    methods = tuple(f'B{index}' for index in range(6))
    if (len(cases) != 96 or len({case['id'] for case in cases}) != 96
            or len(seeds) != 3 or len(set(seeds)) != 3
            or suite['requested_candidates'] != 1728 or checks['requests'] != 1728
            or checks['optimized_requests'] != 1440):
        raise ValueError('Formal negative evidence requires the frozen 96 x 6 x 3 denominator')
    counts = {method: Counter() for method in methods}
    task_passes = Counter()
    for case in cases:
        if set(case['arms']) != set(methods):
            raise ValueError('Formal negative evidence is missing a registered method')
        for method in methods:
            group = case['arms'][method]
            records = group['records']
            if len(records) != 3 or {row['seed'] for row in records} != set(seeds):
                raise ValueError('Formal negative evidence requires every paired candidate seed')
            valid = [index for index, row in enumerate(records) if row['status'] == 'PLAN_VALID']
            selection = group['selection']
            if (selection is not None and selection not in valid) or bool(valid) != (selection is not None):
                raise ValueError('Formal candidate acceptance and selection disagree')
            counts[method].update(row['status'] for row in records)
            task_passes[method] += bool(valid)
    total = sum(counts.values(), Counter())
    if total != Counter(checks['statuses']):
        raise ValueError('Formal negative status counts differ from the committed T52 audit')
    if counts['B5']['PLAN_VALID']:
        raise ValueError('A formal no-B5-success receipt cannot contain a B5 PLAN_VALID candidate')
    coverage = _planning_observation_coverage(cases)
    if coverage != checks['observation_coverage']:
        raise ValueError('Formal negative verdict coverage differs from the committed T52 audit')
    common = dict(
        T52_status='DONE', T46_status='BLOCKED', core_PLAN_VALID_established=False,
        methods_with_strict_success=[method for method in methods if counts[method]['PLAN_VALID']],
        freeze_sha256=digest(freeze), comparison_path=str(comparison), comparison_sha256=digest(comparison),
        audit_path=str(audit), audit_sha256=digest(audit),
        development_receipt_path=str(development_receipt), development_receipt_sha256=digest(development_receipt),
        independent_tasks=96, methods_count=6, candidates_per_method_task=3, candidate_seeds=seeds,
        requested_candidates=1728, statuses=dict(total), observation_coverage=coverage,
        methods={method: dict(candidates=288, candidate_passes=counts[method]['PLAN_VALID'],
                              tasks=96, tasks_passed=task_passes[method], statuses=dict(counts[method]))
                 for method in methods})
    b5 = coverage['methods']['B5']['strict_verdict_candidates']
    if not b5:
        insufficient = development_receipt.with_name('formal_b5_observation_insufficient.json')
        _write_frozen(insufficient, dict(common,schema='ffgd_formal_b5_observation_insufficient_v1',
                                        scope='FROZEN_TEST96_INSUFFICIENT_PHYSICAL_EVIDENCE',
                                        classification='B5_NO_INDEPENDENT_HARD_VERDICTS'))
        return None
    receipt = development_receipt.with_name('formal_no_b5_strict_pass.json')
    _write_frozen(receipt, dict(common,schema='ffgd_formal_no_b5_strict_pass_v1', scope='FROZEN_TEST96_SCIENTIFIC_NEGATIVE_RESULT',
                               physical_coverage_scope='ALL_B5_REQUESTS' if b5 == 288 else 'OBSERVED_B5_SUBSET',
                               classification=('ALL_METHODS_ZERO_STRICT_SUCCESS' if not total['PLAN_VALID']
                                               else 'B5_ZERO_WITH_OTHER_METHOD_SUCCESS')))
    return receipt


def _verified_smoke_case(stage, problem_file, row, frozen):
    check_digest(problem_file,row['sha256'])
    _, snapshot, task, problem = load_problem(problem_file)
    check_digest(problem_file.parent/problem['initial']['snapshot_file'],row['initial_state_sha256'])
    index = stage['selection']
    if type(index) is not int or not 0 <= index < len(stage['records']) or stage['run'] is None:
        raise ValueError(f'End-to-end smoke lacks the selected planning candidate: {problem_file}')
    run = Path(stage['run'])
    unit = read_json(run/'manifest.json')
    manifest = read_json(run/'planning_manifest.json')
    outcome = read_json(run/'planning_result.json')
    sentinel = read_json(run/'architecture_sentinel.json')
    candidate_dir = run/f'candidate_{index:03d}'
    candidate_file, validation_file = candidate_dir/'candidate.npz', candidate_dir/'validation.json'
    raw = read_json(candidate_dir/'candidate.json')
    report = read_json(validation_file)
    sampled = frozen['configuration']['budget']['sampling']
    with np.load(candidate_file,allow_pickle=False) as arrays:
        candidate = Candidate(arrays['control'],float(arrays['duration']),int(arrays['seed']))
    summary = stage['records'][index]
    if (unit.get('end') is None or unit['source_hash'] != frozen['head_sha256']
            or manifest['checkpoint']['sha256'] != frozen['weights_sha256'] or manifest['method'] != GUIDED
            or manifest['profile'] != read_json(frozen['configuration']['profile'])
            or manifest['initial_state_hash'] != sha256(snapshot.state.tobytes()).hexdigest()
            or any(manifest['budget']['sampling'][key] != sampled[key] for key in ('steps','guide_steps','guidance_transport','guidance_placement'))
            or read_json(run/'submitted_problem.json') != problem or sentinel['forbidden_calls']
            or not sentinel['file_audit_enforced'] or sentinel['call_audit_backend'] != 'trace'
            or outcome['selected_index'] != index or outcome['status'] != 'PLAN_VALID'
            or outcome['records'][index] != raw or summary['candidate_index'] != index or summary['status'] != 'PLAN_VALID'
            or raw['index'] != index or raw['seed'] != summary['seed'] or candidate.seed != raw['seed']
            or candidate.duration != task.duration or candidate.control.shape != (24,17) or candidate.identity != raw['identity']
            or raw['status'] != 'PLAN_VALID' or not raw['sampled'] or not raw['validated']
            or raw['observed_network_calls'] != sampled['steps'] or raw['post_sampling_trajectory_repair_calls'] != 0
            or report != raw['validation'] or report['status'] != 'PLAN_VALID' or not report['input_unchanged']
            or not report['gates'] or not all(report['gates'].values())
            or report['input_hash'] != input_identity(candidate,snapshot,task) or report['output_candidate_hash'] != candidate.identity):
        raise ValueError(f'End-to-end smoke candidate fails the registered planning or independent verification contract: {candidate_dir}')
    return dict(task=row['id'],run=str(run),selected=index,public_problem_sha256=row['sha256'],
                candidate_sha256=digest(candidate_file),validation_sha256=digest(validation_file))


def freeze_formal_plan(work):
    from .ranking import SEPARATE_NAMES, SEPARATE_WEIGHTS

    options,config_path = _options(work)
    guidance = work.output/'ablations/guidance/comparison.json'
    comparison = read_json(guidance)
    selected = comparison['selected_inloop']
    plan = _shared_plan(work,options)
    methods = _methods(plan,options)
    method,scheme = methods[selected]
    baseline_contract = work.output/'ablations/baseline_audit.json'
    snapshot = work.output/'ablations/guidance/planner_identity.json'
    development = guidance.with_name('protocol.json')
    protocol = read_json(development)
    calibration = work.output/'ablations/physics_calibration.json'
    calibrated = read_json(calibration)
    freeze = work.output/'ablations/freeze_manifest.json'
    test = work.root/work.config['test96_config']
    profile_sha = digest(plan['profile'])
    source_sha = read_json(snapshot)['ffgd_sha256']
    weight_sha = digest(plan['checkpoint'])
    observed_tasks = [{key: value for key, value in case.items() if key not in ('stages', 'order')}
                      for case in comparison['cases']]
    if (method != GUIDED or protocol['methods'] != {name:list(config) for name,config in methods.items()}
            or protocol['numerical_profile_sha256'] != profile_sha or protocol['checkpoint_sha256'] != weight_sha
            or protocol['source_sha256'] != source_sha or comparison['source_sha256'] != source_sha
            or protocol['tasks'] != observed_tasks):
        raise ValueError('Formal configuration differs from the completed guidance development protocol')
    thresholds = dict(propagation=options['propagation_absolute_atol'],actuator_nm=options['actuator_absolute_atol_nm'])
    if (calibrated['threshold_profile'] != read_json(plan['profile']) or calibrated['numerical_profile_sha256'] != profile_sha
            or calibrated['absolute_tolerances'] != thresholds
            or [row['duration_seconds'] for row in calibrated['records']] != read_json(test)['numerical_calibration_durations_s']
            or not calibrated['records'] or any(row['passed'] is not True for row in calibrated['records'])):
        raise ValueError('Formal numerical profile or durations differ from the completed physics calibration')
    frozen = dict(schema='ffgd_registered_test96_planning_v2', guidance=selected, configuration=scheme,
                             optimizer='common_physical_update', policy=options['score_policy'],
                             weights=dict(zip(SEPARATE_NAMES,SEPARATE_WEIGHTS)), head_sha256=source_sha,
                             selection_tiebreak='lowest_candidate_index', config_sha256=digest(config_path),
                             hint_policy_sha256=digest(work.output/'diagnostics/endpoint_decision.json'),
                             weights_sha256=weight_sha,guidance_development_sha256=digest(guidance),
                             development_protocol_sha256=digest(development),physics_calibration_sha256=digest(calibration),
                             numerical_profile_sha256=profile_sha,
                             nonlearning_development_sha256=digest(baseline_contract), test96_config_sha256=digest(test),
                             study_deltas=['B4-B2','B5-B4','B5-B2'], primary_hypotheses=['B4-B2','B5-B4'],
                             inference=dict(bootstrap='stratified_task_cluster', p_values='task_sign_randomization',
                                            familywise_correction='Holm', practical_difference=.10),
                             budget_subset=dict(tasks_per_stratum=4, gradient_calls=[6,12,24], energy_caps=[18,36,72]))
    matches=[_verified_smoke_case(case['stages'][selected],Path(task['public_file']),task,frozen)
             for case,task in zip(comparison['cases'],observed_tasks,strict=True) if case['stages'][selected]['selection'] is not None]
    _write_frozen(freeze,frozen)
    demonstration_source = 'DEVELOPMENT'
    attempts=[dict(task=case['id'],run=case['stages'][selected]['run']) for case in comparison['cases']]
    smoke=work.output/'ablations/e2e_smoke/manifest.json'
    formal_audit_sha = None
    if not matches:
        formal=_committed_test96(work,freeze)
        if formal is not None:
            _,audit,suite,_=formal
            if any(row['arms']['B5']['selection'] is not None for row in suite['cases']):
                holdout = work.output/'benchmarks/test96/frozen/manifest.json'
                check_digest(holdout,suite['manifest_sha256'])
                tasks = read_json(holdout)['problems']
                if [task['id'] for task in tasks] != [row['id'] for row in suite['cases']]:
                    raise ValueError('Formal smoke task identities differ from the frozen Test96 manifest')
                formal_audit_sha=digest(audit)
                matches=[_verified_smoke_case(row['arms']['B5'],holdout.parent/task['path'],task,frozen)
                         for row,task in zip(suite['cases'],tasks) if row['arms']['B5']['selection'] is not None]
            demonstration_source = 'FROZEN_TEST96'
        if not matches:
            receipt=smoke.with_name('development_no_strict_pass.json')
            _write_frozen(receipt,dict(freeze_sha256=digest(freeze),attempts=attempts,selected_method=selected))
            formal_receipt = _formal_no_b5_strict_pass(work, freeze, receipt)
            if formal_receipt is not None:
                raise BlockedWork(f'正式 Test96 审计已完成，B5 严格通过为 0/288，核心 PLAN_VALID 尚未建立。'
                                  f'T46 保持 BLOCKED；各方法真实通过数和完整分母见 {formal_receipt}')
            raise BlockedWork(f'当前开发试验缺少通过严格验收的实例。冻结配置已保存，正式评测仍可继续。证据 {receipt}')
    _write_frozen(smoke,dict(freeze_sha256=digest(freeze),selected_method=selected,
                             demonstration_source=demonstration_source,accepted_examples=matches,attempts=attempts,
                             formal_audit_sha256=formal_audit_sha))
    scope = '开发集' if demonstration_source == 'DEVELOPMENT' else '冻结 Test96'
    return done([freeze,smoke], f'正式实验配置和统计已冻结，{scope}有 {len(matches)} 个通过独立验收的公开任务')
