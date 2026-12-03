"""Train matched condition models and evaluate their unguided physical priors."""
from collections import Counter
from functools import partial
import itertools
from pathlib import Path
import shutil

import numpy as np

from ffgd.api import task_codec
from ffgd.orchestration import ORCH, atomic_json, initialize
from ffgd.physics import DifferentiableTree
from ffgd.problem_io import load_problem
from ffgd.propagation import Propagator
from ffgd.trajectory import knots
from ffgd.training import train
from ffgd.v2.dataset import generate_dataset, generation_worker_count
from ffgd.v2.family_modes import motion_differences, motion_signature
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_analyze_joint_pair_test import paired_change
from ffgd_compare_joint_pairs import distribution, run_stage
from ffgd_v2_hint16 import _planner_snapshot, _replace_file
from ffgd_verify_multimodal import invoke_cli


VARIANTS = {'M0': None, 'M1': 'hint_only', 'M2': 'world_only', 'M3': 'world_and_hint'}


def _freeze_evaluation(dataset, config, target, excluded=()):
    manifest = target / 'holdout_manifest.json'
    groups = {}
    for family in dataset['family_receipts']:
        path = Path(family['path'])
        check_digest(path, family['sha256'])
        receipt = read_json(path)
        slot = receipt['slot']
        if slot['split'] == 'VAL' and slot['id'] not in excluded:
            groups.setdefault(slot['profile'], []).append((path.parent, receipt))
    if len(groups) != 4 or any(len(values) < config['tasks_per_stratum'] for values in groups.values()):
        raise ValueError('Prior comparison expected four represented independent validation strata')
    if manifest.is_file():
        heldout = read_json(manifest)
        if (heldout['dataset_sha256'] != dataset['data_hash'] or heldout['seeds'] != config['candidate_seeds']
                or heldout.get('excluded_tasks', []) != sorted(excluded)):
            raise ValueError('Prior comparison holdout inputs changed')
        return heldout
    rng = np.random.default_rng(config['seed'])
    cases = []
    for stratum in sorted(groups):
        pool = groups[stratum]
        selection = rng.choice(len(pool), size=config['tasks_per_stratum'], replace=False)
        for index in selection:
            family, receipt = pool[int(index)]
            source = family / 'public'
            task = read_json(source / 'problem.json')
            check_digest(source / 'problem.json', receipt['public_problem_sha256'])
            check_digest(source / 'hint.json', receipt['public_hint_sha256'])
            check_digest(source / 'initial_state.npz', receipt['public_initial_sha256'])
            task['split'] = 'DEV'
            task_id = task['id']
            frozen_case = target / 'cases' / task_id
            frozen_case.mkdir(parents=True, exist_ok=True)
            _replace_file(frozen_case / 'problem.json', task)
            v1 = read_json(source / 'hint.json')['fixed']['goal']
            task['task']['nominal_joint_goal'] = v1
            _replace_file(frozen_case / 'v1_problem.json', task)
            shutil.copyfile(source / 'initial_state.npz', frozen_case / 'initial_state.npz')
            cases.append(dict(id=task_id, profile=stratum, selected_from='VAL', public_folder=str(frozen_case),
                              task_hash=digest(frozen_case / 'problem.json'), v1_task_hash=digest(frozen_case / 'v1_problem.json'),
                              snapshot_hash=receipt['public_initial_sha256'], active_dynamics=receipt['slot']['active']))
    payload = dict(schema='ffgd_v2_prior_holdout_v1', dataset_sha256=dataset['data_hash'], seeds=config['candidate_seeds'],
                   excluded_tasks=sorted(excluded), tasks=cases)
    atomic_json(manifest, payload)
    return payload


def _train_variant(output, shared, name, mode, dropout, progress):
    output.mkdir(parents=True, exist_ok=True)
    config = dict(shared, v2_condition_mode=mode, v2_hint_dropout=dropout if name == 'M3' else 0.)
    _replace_file(output / 'locked_training.json', config)
    receipt = output / 'receipt.json'
    if receipt.is_file():
        result = read_json(receipt)
        check_digest(Path(result['checkpoint']), result['checkpoint_hash'])
        return result
    progress(dict(operation='TRAIN_RESIDUAL_DIFFUSION', variant=name, hint_mode=mode, updates=config['updates'], output=str(output)))
    restart = next((path for path in (output / 'interrupted.pt', output / 'last.pt') if path.is_file()), None)
    result = train(output, config, resume=restart)
    if not result['passed'] or result['updates'] != config['updates']:
        raise ValueError(f'Training budget was not completed for {name}')
    atomic_json(receipt, result)
    return result


def _near(record, config):
    return (record['terminal_position_mm'] is not None and record['terminal_rotation_deg'] is not None
            and record['terminal_position_mm'] <= config['near_position_mm']
            and record['terminal_rotation_deg'] <= config['near_rotation_deg'])


def _physically_admissible(record):
    return (record['observed_validator_status'] in ('PLAN_VALID', 'REJECTED')
            and set(record['failures']) <= {'task', 'task_intervals'})


def _path_signatures(stage, task_file):
    robot, snapshot, task, _ = load_problem(task_file)
    codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
    prop = Propagator(DifferentiableTree(robot), snapshot, target_force_pulses=task.target_force_pulses)
    grid = np.unique(np.r_[np.linspace(0., task.duration, 33), knots(24)*task.duration])
    samples = []
    for row in stage['records']:
        candidate = Path(stage['run']) / f"candidate_{row['candidate_index']:03d}" / 'candidate.npz'
        if not candidate.is_file():
            continue
        with np.load(candidate, allow_pickle=False) as arrays:
            control = arrays['control']
        signature = motion_signature(robot, codec, prop, grid, control)
        samples.append(signature)
    return [motion_differences(a, b) for a, b in itertools.combinations(samples, 2)]


def _measure_cases(cases, target, config, planning, weights, backend_root, source, progress):
    backend_invoke = partial(invoke_cli, cwd=backend_root)
    seeds = config['candidate_seeds']
    results = []
    for index, case in enumerate(cases):
        public = Path(case['public_folder'])
        check_digest(public / 'problem.json', case['task_hash'])
        check_digest(public / 'v1_problem.json', case['v1_task_hash'])
        check_digest(public / 'initial_state.npz', case['snapshot_hash'])
        variants = tuple(weights)
        order = variants[index % len(variants):] + variants[:index % len(variants)]
        arms = {}
        for variant in order:
            progress(dict(operation='EVALUATE_BARE_DIFFUSION', completed_tasks=len(results), requested_tasks=len(cases),
                          variant=variant, task=case['id']))
            trial = target / case['id'] / f'{variant}_{weights[variant]["checkpoint_hash"][:12]}'
            out = trial / 'runs' / case['id']
            out.mkdir(parents=True, exist_ok=True)
            checkpoint = Path(weights[variant]['checkpoint'])
            check_digest(checkpoint, weights[variant]['checkpoint_hash'])
            plan = dict(planning, checkpoint=str(checkpoint))
            plan['budget'] = dict(planning['budget'], seeds=seeds, boundary_origin='joint_endpoints' if variant == 'M0' else 'initial_position')
            plan['budget']['sampling'] = dict(planning['budget']['sampling'], guide_steps=0, task_metric=False, local_metric='none')
            _replace_file(trial / 'bare_plan.json', plan)
            task_file = public / ('v1_problem.json' if variant == 'M0' else 'problem.json')
            experiment = dict(call_audit_backend=planning['call_audit_backend'], physical_budget=dict(energy_evaluations=0,
                              gradient_evaluations=0, local_metric_refreshes=0))
            stage = run_stage(out, task_file, experiment, 'bare', seeds, source, invoke=backend_invoke)
            diversity_file = trial / 'diversity.json'
            diversity = (read_json(diversity_file) if diversity_file.is_file() else _path_signatures(stage, task_file))
            if not diversity_file.is_file():
                atomic_json(diversity_file, diversity)
            stage['path_diversity'] = diversity
            arms[variant] = stage
        for rows in zip(*(arms[variant]['records'] for variant in variants)):
            comparable = {row['initial_noise_hash'] for row in rows if row['initial_noise_hash'] is not None}
            if len(comparable) > 1:
                raise ValueError('Unguided conditions were compared with different sampled noise')
        results.append(dict(case, arms=arms))
    return results


def summarize(results, config):
    variants = list(results[0]['arms'])
    summary = {}
    for model in variants:
        stages = [row['arms'][model] for row in results]
        candidates = [candidate for stage in stages for candidate in stage['records']]
        pairs = [pair for stage in stages for pair in stage['path_diversity']]
        strata = {}
        for name in sorted({row['profile'] for row in results}):
            chosen = [r for case in results if case['profile'] == name for r in case['arms'][model]['records']]
            strata[name] = dict(candidates=len(chosen), near=sum(_near(row, config) for row in chosen),
                               strict=sum(row['status'] == 'PLAN_VALID' for row in chosen))
        near = sum(_near(row, config) for row in candidates)
        summary[model] = dict(requested_candidates=len(candidates), pose_measured=sum(row['terminal_position_mm'] is not None for row in candidates),
                              near=near, near_rate=near/len(candidates),
                              physically_admissible=sum(_physically_admissible(row) for row in candidates),
                              near_and_physically_admissible=sum(_near(row, config) and _physically_admissible(row) for row in candidates),
                              strict=sum(row['status'] == 'PLAN_VALID' for row in candidates),
                              tasks_with_any_near=sum(any(_near(row, config) for row in stage['records']) for stage in stages),
                              terminal_position_mm=distribution(row['terminal_position_mm'] for row in candidates),
                              terminal_rotation_deg=distribution(row['terminal_rotation_deg'] for row in candidates),
                              wall_seconds=distribution(stage['unit_wall_seconds'] for stage in stages),
                              diversity={name: distribution(row[name] for row in pairs) for name in pairs[0]} if pairs else {},
                              status_counts=dict(Counter(row['status'] for row in candidates)), strata=strata)
    return summary


def _pick_winner(summary):
    eligible = ('M2', 'M3')
    return max(eligible, key=lambda name: (
        summary[name]['near_rate'], summary[name]['strict'], summary[name]['near_and_physically_admissible'],
        -summary[name]['wall_seconds']['median']))


def _correction(summary, used, winner):
    model = summary[winner]
    short = [value for name, value in model['strata'].items() if name.startswith('short_')]
    standard = [value for name, value in model['strata'].items() if name.startswith('standard_')]
    short_rate = sum(row['near'] for row in short)/sum(row['candidates'] for row in short)
    standard_rate = sum(row['near'] for row in standard)/sum(row['candidates'] for row in standard)
    gap = standard_rate-short_rate
    if gap >= .10 and not used.get('v2_family_uniform'):
        return dict(change={'v2_family_uniform': True}, reason='Short-horizon pose hit rate trails the regular stratum',
                    observed_short_rate=short_rate, observed_standard_rate=standard_rate)
    if not used.get('v2_role_normalization'):
        return dict(change={'v2_role_normalization': True}, reason='Shared input scaling mixes positions, angles, flags and lengths across token roles',
                    measured_terminal_position_mm=model['terminal_position_mm'], measured_terminal_rotation_deg=model['terminal_rotation_deg'])
    return dict(change={'v2_terminal_loss_weight': 2.}, reason='Prior condition still misses the terminal pose envelope after role-specific scaling',
                measured_terminal_position_mm=model['terminal_position_mm'], measured_terminal_rotation_deg=model['terminal_rotation_deg'])


def _condition_effects(cases, config, model, rng):
    other = [name for name in ('M0', 'M1') if name in cases[0]['arms']]
    if not other:
        return {}
    selection = rng.integers(0, len(cases), (20000, len(cases)))
    counts = lambda arm: np.array([sum(_near(row, config) for row in case['arms'][arm]['records']) for case in cases])
    return {name: paired_change(counts(model), counts(name), selection, len(config['candidate_seeds'])) for name in other}


def _expansion_capacity(root, pilot, throughput, sizing, target_modes):
    workers = generation_worker_count(sizing['proposed_worker_count'])
    current = pilot['train']['families'] + pilot['val']['families']
    target = sizing['conditional_scale']
    target_families = target['train'] + target['val']
    pending = target_families-current
    measurements = throughput['fresh_pool_measurements']
    if measurements:
        work = sum(row['wall_seconds']*row['workers'] for row in measurements)
        slots = sum(row['slots'] for row in measurements)
        projected_hours = work/slots*pending/workers/3600.
        timing_basis = 'OBSERVED_FRESH_S2_POOL_CHUNKS'
    else:
        projection = next(row for row in sizing['estimates'] if (row['train'],row['val'],row['modes'],row['attempts_per_accepted_mode'])
                          == (target['train'],target['val'],target_modes,1.5))
        projected_hours = projection['single_worker_wall_hours']*pending/target_families/workers
        timing_basis = 'HINT16_THROUGHPUT_PROJECTION'
    free_disk = shutil.disk_usage(root).free
    estimated_write = (throughput['estimated_new_storage_bytes']*pending + current-1)//current
    reserve = 10*1024**3
    return dict(workers=workers, reused_families=current, additional_families=pending,
                projected_wall_hours=projected_hours, timing_basis=timing_basis, free_disk_bytes=free_disk,
                estimated_additional_bytes=estimated_write, resource_disk_reserve_bytes=reserve,
                available=free_disk >= estimated_write+reserve)


def run_ablation(root, output, campaign, progress):
    config_file = root / 'configs/ffgd/v2/prior_ablation.json'
    config = read_json(config_file)
    state = read_json(output.parent.parent / 'campaign_state.json')
    artifacts = {Path(item['path']).name: Path(item['path']) for item in state['stages']['S2']['outputs']}
    dataset = read_json(artifacts['dataset_manifest.json'])
    work = output.parent / 'work'
    work.mkdir(parents=True, exist_ok=True)
    identity = dict(config_sha256=digest(config_file), data_hash=dataset['data_hash'],
                    training_sha256=digest(root / 'ffgd/training.py'), analysis_sha256=digest(Path(__file__)))
    _replace_file(work / 'inputs.json', identity)
    backend, source = _planner_snapshot(root, work)
    holdout = _freeze_evaluation(dataset, config, work / 'holdout')
    training_preset = read_json(root / config['training_preset'])
    shared = dict(training_preset, dataset=str(artifacts['dataset_manifest.json'].parent),
                  minimum_dataset_size=dataset['train']['families']+dataset['val']['families'])
    planning = read_json(root / config['planning_preset'])
    planning.update(profile=str(root / planning['profile']), call_audit_backend='trace')
    if not (ORCH / 'state.json').is_file():
        initialize()
    history = campaign['history']
    v1 = (root / history['workspace'] / history['checkpoint']).resolve()
    check_digest(v1, history['checkpoint_sha256'])
    frozen_v1 = dict(checkpoint=str(v1), checkpoint_hash=history['checkpoint_sha256'], reused=True)
    reports = []
    corrections = {}
    rng = np.random.default_rng(config['seed']+61)
    for iteration in range(1+config['maximum_corrections']):
        round_root = work / f'round_{iteration:02d}'
        evaluated = dict(M0=frozen_v1)
        previous_candidates = ('M1', 'M2', 'M3') if iteration == 0 else ('M2', 'M3')
        for name in previous_candidates:
            evaluated[name] = _train_variant(round_root / 'training' / name, dict(shared, **corrections), name,
                                             VARIANTS[name], config['hint_dropout'], progress)
        if iteration > 0:
            evaluated['M1'] = reports[0]['weights']['M1']
        results = _measure_cases(holdout['tasks'], work / 'evaluation', config, planning, evaluated, backend, source, progress)
        round_root.mkdir(parents=True, exist_ok=True)
        atomic_json(round_root / 'comparison.json', results)
        summary = summarize(results, config)
        winner = _pick_winner(summary)
        effects = _condition_effects(results, config, winner, rng)
        record = dict(iteration=iteration, weights=evaluated, settings=corrections.copy(), selected=winner,
                      methods=summary, paired_near_rate_effects=effects,
                      comparison_sha256=digest(round_root / 'comparison.json'))
        reports.append(record)
        gate_passed = summary[winner]['near_rate'] >= config['gate_candidate_near_rate']
        if gate_passed or iteration == config['maximum_corrections']:
            atomic_json(round_root / 'analysis.json', record)
            break
        corrective = _correction(summary, corrections, winner)
        record['diagnosed_change'] = corrective
        corrections.update(corrective['change'])
        atomic_json(round_root / 'analysis.json', record)
    final = output / 'analysis.json'
    atomic_json(final, dict(schema='ffgd_v2_prior_analysis_v1', near_rate_gate=config['gate_candidate_near_rate'],
                            gate_passed=gate_passed, rounds=reports, selected=winner, inputs=identity))
    selected = evaluated[winner]
    included_dataset = artifacts['prior.npz']
    scale_record = dict(status='FUSE_STOPPED' if not gate_passed else 'PILOT_PRIOR_RETAINED',
                        evidence_for_world_conditioning=reports[-1]['paired_near_rate_effects'].get('M1'))
    scaling_evidence = scale_record['evidence_for_world_conditioning']
    scale_artifacts = []
    capacity = None
    if gate_passed and scaling_evidence is not None and scaling_evidence['ci95'][0] > 0.:
        sizing = next(Path(item['path']) for item in state['stages']['S1']['outputs']
                      if Path(item['path']).name == 's2_pilot_sizing.json')
        generator = read_json(root/'configs/ffgd/v2/families.json')
        capacity = _expansion_capacity(root, dataset, read_json(artifacts['generation_throughput.json']),
                                        read_json(sizing), generator['target_modes'])
        scale_record['resource_projection'] = capacity
    if capacity is not None and not capacity['available']:
        scale_record['status'] = 'PILOT_PRIOR_RETAINED_INSUFFICIENT_EXPANSION_STORAGE'
    if capacity is not None and capacity['available']:
        scaling = work/'expanded_generation'/'dataset_production'
        expansion_receipt = scaling/'quality_audit.json'
        expanded_manifest = scaling/'dataset/dataset_manifest.json'
        if not expanded_manifest.is_file():
            scaling.mkdir(parents=True,exist_ok=True)
            generated = generate_dataset(root, scaling, campaign, progress, expand_from=artifacts['dataset_manifest.json'],
                                         state_file=output.parent.parent/'campaign_state.json')
            if generated['status'] != 'PASSED':
                raise ValueError('Expanded training set does not have a complete family audit')
        expanded = read_json(expanded_manifest)
        included_dataset = expanded_manifest.parent/'prior.npz'
        check_digest(included_dataset,expanded['data_hash'])
        scale_artifacts = [expansion_receipt,expanded_manifest,included_dataset]
        full = dict(shared, **reports[-1]['settings'])
        full.update(dataset=str(expanded_manifest.parent),
                    minimum_dataset_size=expanded['train']['families']+expanded['val']['families'])
        selected = _train_variant(work/'expanded_training',full,winner,VARIANTS[winner],config['hint_dropout'],progress)
        scale_record.update(status='EXPANDED_PRIOR_FROZEN', families=[expanded['train']['families'],expanded['val']['families']])
    selection_file = output / 'selected_prior.json'
    atomic_json(selection_file, dict(selected=winner, condition_mode=VARIANTS[winner],
                                     checkpoint=selected['checkpoint'], checkpoint_sha256=selected['checkpoint_hash'],
                                     final_dataset_path=str(included_dataset), plan_ready=gate_passed,
                                     pilot_data_sha256=dataset['data_hash'], scaling=scale_record))
    return dict(status='PASSED' if gate_passed else 'FUSE_STOPPED',
                outputs=[final, selection_file, work / 'holdout' / 'holdout_manifest.json', *scale_artifacts],
                budget=dict(training_updates_per_model=shared['updates'], paired_seeds=config['candidate_seeds'],
                            independent_development_tasks=len(holdout['tasks']), correction_rounds=len(reports)-1),
                summary=(f'{winner} 裸生成近似命中率 {summary[winner]["near_rate"]:.1%}，通过先验质量门'
                         if gate_passed else f'{winner} 裸生成近似命中率 {summary[winner]["near_rate"]:.1%}，两轮修正后仍未通过质量门'))
