"""Run the budgeted DDIM intervention and scheduling comparisons."""
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ffgd.orchestration import atomic_json
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_analyze_joint_pair_test import method_stats, paired_change
from ffgd_compare_joint_pairs import distribution
from ffgd_v2_hint16 import _planner_snapshot, _replace_file
from ffgd_v2_prior_ablation import _freeze_evaluation
from ffgd_verify_multimodal import invoke_cli, metrics


NONLEARNED = ('V2_FIXED_QUINTIC', 'V2_RANDOM_SPLINE', 'V2_FLOATING_MULTIMODE')
POST = 'D_POST_OPTIMIZATION'


def stage_outputs(state, key):
    return {Path(item['path']).name: Path(item['path']) for item in state['stages'][key]['outputs']}


def planning_preset(root, config, selected):
    plan = read_json(root / config['planning_preset'])
    plan.update(checkpoint=selected['checkpoint'], profile=str(root / plan['profile']), call_audit_backend='trace',
                total_physical_budget=config['total_physical_budget'], physical_coordinate_scale=config['physical_coordinate_scale'],
                selection_policy='pareto_v2')
    plan['budget']['seeds'] = config['candidate_seeds']
    plan['budget']['boundary_origin'] = 'initial_position'
    plan['budget']['sampling'].update(feasibility_first=True, balance_terms=False, trust_region='control',
                                     correct_late_constraint_conflicts=False)
    return plan


def baseline_plan(plan, bare):
    trial = deepcopy(plan)
    sampling = trial['budget']['sampling']
    if bare:
        sampling.update(guide_steps=0, local_metric='none', task_metric=False)
    return trial


def run_budgeted_case(folder, task, method, plan, source_root, source, *, runtime_root=None):
    folder.mkdir(parents=True, exist_ok=True)
    plan_file, receipt_file = folder / 'plan.json', folder / 'run_receipt.json'
    _replace_file(plan_file, plan)
    method_is_baseline = method in (*NONLEARNED, POST)
    if method_is_baseline:
        benchmark = folder / 'benchmark.json'
        _replace_file(benchmark, dict(method=method, planning_config=str(plan_file), task=str(task),
                                      physical_budget=plan['total_physical_budget'], parameter_basis='interior_cosine'))
        args = ('benchmark', '--config', benchmark)
    else:
        args = ('plan', '--config', plan_file, '--task', task)
    if receipt_file.is_file():
        receipt = read_json(receipt_file)
    else:
        receipt = None
        for index in (1, 2):
            attempt = folder / f'attempt_{index}.json'
            if attempt.is_file():
                receipt = read_json(attempt)
            else:
                isolation=dict(runtime=runtime_root/f'attempt_{index}') if runtime_root is not None else {}
                receipt = invoke_cli(folder, f'attempt_{index}', *args, cwd=source_root,
                                     timeout=plan['budget']['max_wall_seconds']+75,
                                     record_elapsed=plan.get('frontend_separate',False),**isolation)
                atomic_json(attempt, receipt)
            if receipt['run'] is not None or receipt['exit_code'] & 0xffffffff != 0xc0000005:
                break
        if receipt['run'] is None:
            attempts=[read_json(path) for path in sorted(folder.glob('attempt_*.json'))]
            timeout=receipt['status']=='PROCESS_TIMEOUT'
            twice_aborted=len(attempts)==2 and all(row['exit_code']&0xffffffff==0xc0000005 for row in attempts)
            if plan.get('frontend_separate') and (timeout or twice_aborted):
                reason='PROCESS_TIMEOUT' if timeout else 'NATIVE_PROCESS_FAILED'
                duration=read_json(task)['task']['duration']
                rows=[]
                for index,seed in enumerate(plan['budget']['seeds']):
                    row=metrics(dict(seed=seed,index=index,status=reason),duration)
                    rows.append(dict(row,failures=[reason],accounting=dict.fromkeys(plan['total_physical_budget'],0),
                                     accounting_incomplete=True,noise_levels=None,pullback=[],validation_elapsed_seconds=None))
                elapsed=sum(row['elapsed_seconds'] for row in attempts)
                timing = dict(unit_wall_seconds=elapsed)
                settings = plan.get('public_hint_receipt')
                if settings is not None:
                    from ffgd.v2.task_condition import cached_public_reference

                    reference = cached_public_reference(settings, task)
                    strategy = 'H0' if method in NONLEARNED[:2] else 'PRIMARY'
                    frontend = reference['equivalent_wall_seconds']
                    if reference['strategy'] != strategy or not np.isfinite(frontend) or frontend < 0:
                        raise ValueError('Failed planning request has an invalid public frontend time or strategy')
                    timing.update(process_attempt_seconds=elapsed, equivalent_frontend_seconds=frontend,
                                  public_hint_receipt_sha256=settings['sha256'], unit_wall_seconds=elapsed+frontend)
                return dict(run=None,records=rows,selection=None,v1_selection=None,**timing,
                            runtime_attempts=attempts,public_reference_origin_sha256=None)
            raise RuntimeError(f'Budgeted planner never produced a unit receipt: {folder}')
        atomic_json(receipt_file, receipt)
    run = Path(receipt['run'])
    try:
        unit, manifest, outcome, sentinel = [read_json(run / file) for file in (
            'manifest.json', 'planning_manifest.json', 'planning_result.json', 'architecture_sentinel.json')]
    except FileNotFoundError as error:
        if (run/'error.txt').is_file():
            raise RuntimeError(f'The CLI failed before producing a complete planning unit. See {run / "error.txt"}') from error
        raise
    ledger = manifest['total_physical_budget']
    seeds = plan['budget']['seeds']
    if (unit['source_hash'] != source or read_json(run/'submitted_problem.json') != read_json(task)
            or sentinel['forbidden_calls'] or not sentinel['file_audit_enforced'] or sentinel['call_audit_backend'] != 'trace'
            or ledger['total'] != plan['total_physical_budget'] or outcome['requested_candidates'] != len(seeds)
            or [row['seed'] for row in outcome['records']] != seeds or manifest['method'] != method):
        raise ValueError(f'V2 planning identity, guard, pairing or budget mismatch: {run}')
    if plan.get('frontend_separate') and ledger.get('scope') != 'BACKEND_ONLY':
        raise ValueError(f'Frontend work was folded into the backend update cap: {run}')
    if runtime_root is not None and unit['resources']['reserved_cpus']!=plan['budget'].get('cpu_threads',1):
        raise ValueError(f'CLI CPU reservation differs from the frozen method budget: {run}')
    if method not in NONLEARNED:
        check_digest(plan['checkpoint'], manifest['checkpoint']['sha256'])
    duration = read_json(task)['task']['duration']
    expected_calls = 0 if method in NONLEARNED else plan['budget']['sampling']['steps']
    quality_scores = {item['index']:item['score'] for item in outcome.get('quality_ranking', [])}
    rows = []
    for row in outcome['records']:
        counts = row.get('total_physical_counts', ledger['frontend'])
        if any(counts[key] > cap for key, cap in ledger['total'].items()):
            raise ValueError(f'Total physical caps were exceeded: {run}')
        if row.get('validated'):
            if not row['validation']['input_unchanged'] or row['observed_network_calls'] != expected_calls:
                raise ValueError(f'Input mutation or network call mismatch: {run}')
            backend = 0 if method == 'LEARNED_PRIOR_WITHOUT_GUIDANCE' else manifest['budget']['sampling']['guide_steps']
            if any(counts[key] != ledger['frontend'][key]+backend for key in ('gradient_evaluations', 'local_metric_refreshes')):
                raise ValueError(f'Completed candidate did not consume paired guidance budget: {run}')
        if row.get('sampled') and method == 'GUIDED_DIFFUSION' and row.get('post_sampling_trajectory_repair_calls') != 0:
            raise ValueError(f'Guided candidate contains undeclared post-sampling updates: {run}')
        report = row.get('validation', {})
        rows.append(dict(metrics(row, duration), accounting=counts, energy_query_counters=row.get('query_counters', {}),
                         noise_levels=row.get('ddim_noise_levels'), status_detail=row.get('error'),
                         validation_elapsed_seconds=row.get('validation_elapsed_seconds'),
                         candidate_wall_seconds=row.get('candidate_wall_seconds'), initial_time_seconds=manifest.get('setup_wall_seconds'),
                         terminal_errors=report.get('task_errors', []), motion_quality=report.get('motion_quality'),
                         motion_quality_score=quality_scores.get(row['index']),
                         selected=row['index'] == outcome.get('selected_index'),
                         pullback=row.get('prior_pullback_fraction_by_step', [])))
    return dict(run=str(run), records=rows, selection=outcome['selected_index'],
                unit_wall_seconds=outcome['wall_seconds'], setup_and_process_wall_seconds=unit['wall_seconds'],
                declared_guidance_steps=manifest['budget']['sampling']['guide_steps'],
                initial_state_hash=manifest['initial_state_hash'], scene_hash=manifest['scene_hash'], profile=manifest['profile'],
                v1_selection=outcome.get('v1_selected_index'),
                public_reference_origin_sha256=manifest.get('public_reference_origin_sha256'),
                public_hint_receipt_sha256=manifest.get('public_prior',{}).get('reference_receipt_sha256'),
                equivalent_frontend_seconds=manifest.get('public_prior',{}).get('equivalent_frontend_seconds'),
                independent_frontend_counts=ledger.get('independent_frontend_counts'))


def paired_initializers(arms, bare, post):
    stages = [stage for stage in arms.values() if stage['run'] is not None and any(
        row.get('network_calls') or row.get('initial_noise_hash') is not None for row in stage['records']
    )]
    for rows in zip(*(stage['records'] for stage in stages)):
        for field in ('initial_noise_hash', 'noise_levels'):
            values = [item[field] for item in rows if item[field] is not None]
            if values and any(value != values[0] for value in values):
                raise ValueError(f'V2 learned methods do not share paired {field}')
    if arms[bare]['run'] is None or arms[post]['run'] is None:
        return 0
    bare_dir, post_dir = Path(arms[bare]['run']), Path(arms[post]['run'])
    matches = 0
    for row in arms[bare]['records']:
        name = f"candidate_{row['candidate_index']:03d}"
        starting = post_dir / name / 'initial_free.npy'
        sampled = bare_dir / name / 'candidate.npz'
        if starting.exists() and sampled.exists():
            with np.load(sampled, allow_pickle=False) as record:
                if not np.array_equal(np.load(starting, allow_pickle=False), record['free']):
                    raise ValueError('V2 post-optimization did not start from the paired bare diffusion trajectory')
            matches += 1
    return matches


def run_guidance_ablation(root, output, campaign, progress):
    config_file = root / 'configs/ffgd/v2/guidance_ablation.json'
    config = read_json(config_file)
    state = read_json(output.parent.parent / 'campaign_state.json')
    dataset = read_json(stage_outputs(state, 'S2')['dataset_manifest.json'])
    results_prior = stage_outputs(state, 'S3')
    selected = read_json(results_prior['selected_prior.json'])
    if not selected['plan_ready']:
        raise ValueError('Cannot compare guide timing before the prior-quality gate')
    check_digest(selected['checkpoint'], selected['checkpoint_sha256'])
    previous = read_json(results_prior['holdout_manifest.json'])
    excluded = tuple(row['id'] for row in previous['tasks'])
    work = output.parent / 'work'
    work.mkdir(parents=True, exist_ok=True)
    _replace_file(work / 'inputs.json', dict(config_sha256=digest(config_file), dataset_sha256=dataset['data_hash'],
                                           weights_sha256=selected['checkpoint_sha256'], runner_sha256=digest(Path(__file__))))
    heldout = _freeze_evaluation(dataset, config, work / 'holdout', excluded)
    planner_root, source = _planner_snapshot(root, work)
    plan = planning_preset(root, config, selected)
    methods = dict(bare=('LEARNED_PRIOR_WITHOUT_GUIDANCE', baseline_plan(plan, True)), post=(POST, baseline_plan(plan, False)))
    guided_keys = []
    for transport, placement in product(config['transports'], config['placements']):
        key = f'{transport}__{placement}'
        trial = deepcopy(plan)
        trial['budget']['sampling'].update(guidance_transport=transport, guidance_placement=placement)
        methods[key] = ('GUIDED_DIFFUSION', trial)
        guided_keys.append(key)
    cases = []
    for index, task in enumerate(heldout['tasks']):
        public = Path(task['public_folder'])
        check_digest(public / 'problem.json', task['task_hash'])
        check_digest(public / 'initial_state.npz', task['snapshot_hash'])
        keys = tuple(methods)
        order = keys[index % len(keys):]+keys[:index % len(keys)]
        arms = {}
        for name in order:
            progress(dict(operation='GUIDANCE_TIMING_ABLATION', completed_tasks=index, tasks=len(heldout['tasks']),
                          task=task['id'], condition=name))
            method, configured = methods[name]
            arms[name] = run_budgeted_case(work / 'runs' / task['id'] / name, public / 'problem.json', method,
                                           configured, planner_root, source)
        paired_initializers(arms, 'bare', 'post')
        if len({(stage['initial_state_hash'], stage['scene_hash']) for stage in arms.values()}) != 1:
            raise ValueError('Guidance ablation methods changed the task or physical problem')
        cases.append(dict(task, arms=arms, order=order))
    comparison = output / 'comparison.json'
    atomic_json(comparison, dict(cases=cases, source_sha256=source))
    summary = {}
    for name in methods:
        summary[name] = method_stats([dict(stages=row['arms']) for row in cases], name, config['wall_checkpoints_seconds'])
        summary[name]['observed_directional_pullback'] = distribution(value for case in cases for row in case['arms'][name]['records']
                                                                      for value in row['pullback'] if value is not None)
    winner = max(guided_keys, key=lambda name: (summary[name]['candidate_passes'], summary[name]['tasks_passed'],
                                               -summary[name]['task_wall_seconds']['median']))
    rng = np.random.default_rng(config['seed']+117)
    draws = rng.integers(0, len(cases), (20000, len(cases)))
    rates = lambda name: np.array([sum(row['status']=='PLAN_VALID' for row in case['arms'][name]['records']) for case in cases])
    effects = {key: paired_change(rates(key), rates('post'), draws, len(config['candidate_seeds'])) for key in guided_keys}
    analysis, selected_plan = output / 'analysis.json', output / 'selected_plan.json'
    atomic_json(analysis, dict(schema='ffgd_v2_guidance_analysis_v1', selected=winner, methods=summary, versus_post=effects,
                               comparison_sha256=digest(comparison), pullback_definition='Within the observed denoising chain, projection of the next predicted clean estimate back along the previous transported control-point update; no counterfactual network call.'))
    atomic_json(selected_plan, methods[winner][1])
    return dict(status='PASSED', outputs=[analysis, comparison, selected_plan, work/'holdout/holdout_manifest.json'],
                budget=dict(total_physical_budget=config['total_physical_budget'], methods=len(methods), tasks=len(cases),
                            paired_seeds=config['candidate_seeds']), summary='独立开发集引导输运与时机消融完成，采样配置已冻结')
