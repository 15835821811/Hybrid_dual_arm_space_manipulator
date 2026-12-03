"""Train matched condition ablations on the committed V2 task-family data."""
from collections import Counter
from hashlib import sha256
from importlib import reload
import json
from pathlib import Path
import time

import numpy as np

from ..data import _prior_npz
from ..model_io import load_model
from ..orchestration import atomic_json
from ..problem_io import load_problem
from .. import training as training_backend
from ..trajectory import basis
from .campaign import done
from .dataset import _load_arrays
from .history import check_digest, digest, read_json
from .spec_dataset import _dataset_files, _write_frozen
from .task_condition import COORDINATE_PARTITION, TASK_CONDITION_HYBRID, bind_public_prior, cached_public_reference


MODES = {'M1':'hint_only', 'M2':'world_only', 'M3':'world_and_hint'}

# A campaign already generating data may have imported the training-view helper
# before this publication fix. S3 is imported only after the S2 tasks finish.
if getattr(training_backend, 'CHECKPOINT_PUBLICATION_VERSION', 0) < 2:
    reload(training_backend)
train = training_backend.train


def _training_restart(directory, updates, data_hash):
    restarts = []
    for file in (directory/'last.pt', directory/'interrupted.pt', directory/'best.pt'):
        training_backend.recover_checkpoint(file)
        identity_file = file.with_suffix('.identity.json')
        if file.is_file() and identity_file.is_file():
            identity = read_json(identity_file)
            if (identity['update'] <= updates and identity['dataset_hash'] == data_hash
                    and digest(file) == identity['sha256']):
                restarts.append((identity['update'], file))
    return max(restarts, key=lambda item:item[0])[1] if restarts else None


def verify_residual_space(work):
    import torch

    datasets = work.output/'datasets'
    manifest, _ = _dataset_files(datasets)
    loader_file, quality_file = datasets/'loader_test.json', datasets/'quality_report.json'
    info, quality = read_json(loader_file), read_json(quality_file)
    normalizer = datasets/'normalization.npz'
    if (quality['normalization_fit_split'] != 'TRAIN'
            or quality['dataset_sha256'] != manifest['data_hash']
            or info['dataset_sha256'] != manifest['data_hash']):
        raise ValueError('Representation audit requires the matched TRAIN-only normalization audit')
    check_digest(normalizer, quality['normalizer_sha256'])
    with np.load(normalizer, allow_pickle=False) as saved:
        mean, scale, train_rows = saved['mean'].copy(), saved['scale'].copy(), saved['train_rows'].copy()
    dimension = sum(COORDINATE_PARTITION)
    if (mean.shape != (dimension,) or scale.shape != (dimension,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0.)
            or train_rows.ndim != 1 or not np.issubdtype(train_rows.dtype, np.integer)
            or len(train_rows) != quality['normalization_fit_rows'] or not len(train_rows)
            or len(np.unique(train_rows)) != len(train_rows) or np.any(train_rows < 0)):
        raise ValueError('Invalid TRAIN normalization dimensions, scales or row identity')
    path = Path(info['batches']['TRAIN']['problem'])
    initial = read_json(path).get('initial', {}).get('snapshot_file')
    robot, snapshot, task, _ = load_problem(path)
    weights = dict(dataset_manifest=manifest, v2_condition_mode='world_and_hint', mean=mean, scale=scale)
    reference_file = work.output/'checkpoints/representation_public_reference.json'
    if not reference_file.is_file():
        started = time.perf_counter()
        _, _, _, estimated = bind_public_prior(robot, snapshot, task, weights)
        atomic_json(reference_file, dict(schema='ffgd_shared_public_reference_v2',
                    public_problem_sha256=digest(path),
                    public_initial_sha256=digest(path.parent/initial) if initial else None,
                    policy=manifest['hint_parameters'],
                    PRIMARY=dict(estimate=estimated['endpoint_estimate'], equivalent_wall_seconds=time.perf_counter()-started)))
    reference = cached_public_reference(dict(path=str(reference_file), sha256=digest(reference_file), strategy='PRIMARY'), path)
    codec, bound, visible_hint, context = bind_public_prior(robot, snapshot, task, weights, reference_receipt=reference)
    mean, scale = np.asarray(bound['mean']), np.asarray(bound['scale'])
    internal, terminal = COORDINATE_PARTITION
    null = codec.N.reshape(24, 17, internal+terminal)
    terminal_map = np.einsum('i,ijk->jk', basis(codec.n, task.duration, task.duration), null)
    if not np.array_equal(terminal_map[:, :internal], np.zeros((17, internal))) or np.linalg.matrix_rank(terminal_map[:, internal:]) != terminal:
        raise ValueError('Residual basis does not separate the full 306+17-dimensional subspaces')
    rng = np.random.default_rng(667297)
    z = rng.normal(0., .07, size=(8, internal+terminal))
    controls = codec.decode(z)
    error = float(np.max(abs(codec.encode(controls)-z)))
    if error > 1e-10:
        raise ValueError('Residual affine round-trip failed')
    boundary = max(float(np.max(abs(codec.evaluate(z, [0, task.duration], derivative)))) for derivative in (1, 2))
    if boundary > 1e-10:
        raise ValueError('Decoded residuals exceed the static derivative boundary contract')
    normalized = rng.normal(0., .07, size=(8, dimension))
    physical = mean + normalized*scale
    normalized_controls = codec.decode(physical)
    recovered = (codec.encode(normalized_controls)-mean)/scale
    normalized_error = float(np.max(abs(recovered-normalized)))
    # Very small fitted scales amplify cancellation in the physical affine map.
    roundtrip_tolerance = float(128*np.finfo(float).eps*(1.+np.max(abs(codec.offset))+np.max(abs(mean)))/np.min(scale))
    np.testing.assert_allclose(recovered, normalized, atol=roundtrip_tolerance, rtol=1e-10)
    mean_tensor, scale_tensor = torch.tensor(mean, dtype=torch.float64), torch.tensor(scale, dtype=torch.float64)
    def decode_normalized(value):
        return codec.decode(mean_tensor+value*scale_tensor).reshape(-1)
    point = torch.tensor(normalized[0], dtype=torch.float64, requires_grad=True)
    jacobian = torch.autograd.functional.jacobian(decode_normalized, point, vectorize=True).detach().numpy()
    expected = codec.N*scale[None, :]
    np.testing.assert_allclose(jacobian, expected, atol=1e-13, rtol=1e-12)
    finite_differences = {}
    for name, indices in (('full', slice(None)), ('interior', slice(0, internal)), ('terminal', slice(internal, None))):
        direction = np.zeros(dimension)
        direction[indices] = rng.normal(size=direction[indices].shape)
        direction /= np.linalg.norm(direction)
        step = 1e-3
        plus = codec.decode(mean+(normalized[0]+step*direction)*scale).reshape(-1)
        minus = codec.decode(mean+(normalized[0]-step*direction)*scale).reshape(-1)
        numerical, analytical = (plus-minus)/(2*step), expected@direction
        np.testing.assert_allclose(numerical, analytical, atol=1e-10, rtol=1e-7)
        finite_differences[name] = dict(step=step, maximum_absolute_error=float(np.max(abs(numerical-analytical))))
    for mode in ('hint_only', 'world_only'):
        alternative, _, _, state = bind_public_prior(robot, snapshot, task, dict(weights, v2_condition_mode=mode), reference_receipt=reference)
        np.testing.assert_array_equal(alternative.offset, codec.offset)
        np.testing.assert_array_equal(alternative.N, codec.N)
        assert state['shared_residual_reference'] and context['shared_residual_reference']
    masked, _, masked_hint, masked_state = bind_public_prior(robot, snapshot, task, weights, use_hint=False, reference_receipt=reference)
    np.testing.assert_array_equal(masked.offset, codec.offset)
    np.testing.assert_array_equal(masked.N, codec.N)
    if masked_hint is not None or masked_state['hint_mask']:
        raise ValueError('HYBRID hint masking did not hide the explicit token')
    missing_cache = dict(reference, estimate=None)
    missing_cache['receipt_sha256'] = sha256(json.dumps(dict(scope='SOFTWARE_BRANCH_ESTIMATE_NONE',
                                policy=reference['policy'], estimate=None), sort_keys=True).encode()).hexdigest()
    absent, _, absent_hint, absent_state = bind_public_prior(robot, snapshot, task, weights, reference_receipt=missing_cache)
    constant = np.broadcast_to(codec.reference_start[0], (codec.n, codec.dof))
    missing_error = float(np.max(abs(absent.decode(np.zeros(dimension))-constant)))
    np.testing.assert_allclose(absent.decode(np.zeros(dimension)), constant, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(absent.N, codec.N)
    if absent_hint is not None or absent_state['status'] != 'NO_PUBLIC_REFERENCE_HINT':
        raise ValueError('HYBRID unavailable hint did not select the public initial-state origin')
    input_files = [loader_file, quality_file, normalizer, reference_file, path]
    if initial:
        input_files.append(path.parent/initial)
    report = work.output/'checkpoints/representation_audit.json'
    atomic_json(report, dict(schema='ffgd_representation_audit_v2',
                             scope='MATHEMATICAL_PARAMETERIZATION_AND_PUBLIC_HINT_BINDING',
                             physical_validation='NOT_RUN', training='NOT_RUN',
                             public_problem=str(path), public_sha256=digest(path), dimension=dimension,
                             dataset_sha256=manifest['data_hash'],
                             inputs={str(file):digest(file) for file in input_files},
                             normalization=dict(path=str(normalizer), sha256=quality['normalizer_sha256'], fit_split='TRAIN',
                                 fit_rows=len(train_rows), scope='FULL_DATASET_T25_SCALER_PARAMETERIZATION_CHECK',
                                 minimum_scale=float(np.min(scale)), maximum_scale=float(np.max(scale)),
                                 largest_normalized_roundtrip_error=normalized_error, numerical_roundtrip_tolerance=roundtrip_tolerance),
                             normalized_jacobian=dict(shape=list(jacobian.shape), formula='N @ diag(scale)',
                                 maximum_absolute_error=float(np.max(abs(jacobian-expected))), finite_differences=finite_differences),
                             interior=internal, terminal=terminal, terminal_rank=int(np.linalg.matrix_rank(terminal_map[:,internal:])),
                             largest_affine_roundtrip_error=error, largest_endpoint_derivative_error=boundary,
                             hint_binding=dict(public_reference_status=context['status'], public_hint_available=visible_hint is not None,
                                 masked_token_absent=True, masked_reference_unchanged=True,
                                 missing_estimate_scope='SOFTWARE_BRANCH_ESTIMATE_NONE', missing_estimate_constant_q0=True,
                                 missing_estimate_maximum_origin_error=missing_error,
                                 world_only_uses_public_reference=bool(context['reference_hint_used'])),
                             shared_reference=True, choices=['M1','M2','M3']))
    return done([report, reference_file], '323 维归一化映射及全 Jacobian、306+17 分解、静止边界和提示入口数学核对通过')


def _dataset_subset(source, full, loader, destination):
    desired = np.asarray(loader['fixed_ablation_group_ids'])
    arrays = _load_arrays(source)
    mask = ~arrays['is_train'] | np.isin(arrays['group'], desired)
    subset = {key: value[mask] for key, value in arrays.items()}
    groups = set(subset['group'][subset['is_train']])
    if groups != set(desired) or len(groups) != 1024:
        raise ValueError('Ablation membership drifted from the registered 1,024 task families')
    destination.mkdir(parents=True, exist_ok=True)
    labels = destination/'prior.npz'
    if not labels.is_file():
        _prior_npz(labels, **subset)
    else:
        cached = _load_arrays(labels)
        for key, values in subset.items():
            np.testing.assert_array_equal(cached[key], values)
    manifest = {key:value for key,value in full.items() if key not in ('family_receipts','failed_family_receipts','chunks')}
    manifest.update(data_hash=digest(labels), accepted=int(mask.sum()), dataset_path=str(destination),
                    parent_full_dataset_sha256=full['data_hash'],
                    train=dict(samples=int(subset['is_train'].sum()), families=1024),
                    fixed_ablation_families=loader['fixed_ablation_families'])
    _write_frozen(destination/'dataset_manifest.json', manifest)
    return manifest


def register_training(work):
    output = work.output/'checkpoints'
    data = work.output/'datasets'
    protocol_path = work.root/'configs/ffgd/v2/training.json'
    protocol = read_json(protocol_path)
    if protocol['schema'] != 'ffgd_training_protocol_v2':
        raise ValueError('Unregistered matched-training configuration')
    manifest, paths = _dataset_files(data)
    representation_file = output/'representation_audit.json'
    representation = read_json(representation_file)
    if (representation.get('schema') != 'ffgd_representation_audit_v2'
            or representation['dataset_sha256'] != manifest['data_hash']
            or not representation['hint_binding']['masked_reference_unchanged']
            or not representation['hint_binding']['missing_estimate_constant_q0']):
        raise ValueError('Training registration requires the matched representation and hint-entry audit')
    for file, expected in representation['inputs'].items():
        check_digest(file, expected)
    ablation_data = output/'ablation_data'
    subset = _dataset_subset(paths, manifest, read_json(data/'loader_test.json'), ablation_data)
    preset = read_json(work.root/protocol['preset'])
    shared = dict(preset, seed=protocol['initialization_seed'], campaign_managed=True,
                  v2_role_normalization=protocol['role_normalization'], v2_family_uniform=protocol['family_uniform'])
    configs = {}
    for name, mode in MODES.items():
        configs[name] = dict(shared, dataset=str(ablation_data), minimum_dataset_size=subset['accepted'],
                             updates=protocol['ablation_updates'], max_wall_seconds=protocol['ablation_wall_seconds'],
                             v2_condition_mode=mode, v2_hint_dropout=protocol['hint_dropout'] if name == 'M3' else 0.)
    contract = output/'model_contract.json'
    _write_frozen(contract, dict(schema=TASK_CONDITION_HYBRID, variants=configs, shared_reference=True,
                                 explicit_token_changes={'M1':['hint'], 'M2':['exact_dual_tip_task'],
                                                         'M3':['exact_dual_tip_task','hint']},
                                 full_training=dict(shared, dataset=str(paths.parent), minimum_dataset_size=manifest['accepted'],
                                                    updates=protocol['full_updates'], max_wall_seconds=protocol['full_wall_seconds']),
                                 full_hint_dropout=protocol['hint_dropout'], full_data_sha256=manifest['data_hash'],
                                 subset_sha256=subset['data_hash'], training_config_sha256=digest(protocol_path),
                                 representation_audit=dict(path=str(representation_file), sha256=digest(representation_file)),
                                 hint_contract=dict(masking='TOKEN_ONLY_SHARED_REFERENCE_UNCHANGED',
                                                    missing_estimate='PUBLIC_INITIAL_STATE_REFERENCE',
                                                    M2_may_implicitly_use_reference_hint=True),
                                 prediction='v', free_loss_weights='uniform', normalizer_fit_split='TRAIN'))
    return done([contract, ablation_data/'dataset_manifest.json', ablation_data/'prior.npz'],
                '锁定 M1–M3 共享样本、权重初始化、训练预算和共同原点')


def _verify_cached_training(directory, config, data_hash, result):
    if (result.get('passed') is not True or result['dataset_hash'] != data_hash
            or result['updates'] != config['updates'] or result.get('model_config') != config['model']):
        raise ValueError('Cached training result differs from its requested data, model or updates')
    check_digest(directory/'locked_training.json', result['training_config_sha256'])
    logs = result.get('log_hashes', {})
    expected_logs = {(directory/name).resolve() for name in ('loss.jsonl', 'validation.jsonl')}
    if len(logs) != 2 or {Path(path).resolve() for path in logs} != expected_logs:
        raise ValueError('Cached training receipt does not identify both original training logs')
    for path, expected in logs.items():
        check_digest(path, expected)
    for field, filename in (('checkpoint', 'best.pt'), ('latest_checkpoint', 'last.pt')):
        checkpoint = Path(result[field])
        if checkpoint.resolve() != (directory/filename).resolve():
            raise ValueError(f'Cached training checkpoint belongs to another run: {checkpoint}')
        check_digest(checkpoint, result[field+'_hash'])
        _, weights, identity = load_model(checkpoint, device='cpu')
        if (identity['sha256'] != result[field+'_hash'] or identity['dataset_hash'] != data_hash
                or identity['update'] != weights['update'] or not 0 < weights['update'] <= config['updates']
                or (field == 'latest_checkpoint' and weights['update'] != config['updates'])
                or weights['dataset_hash'] != data_hash or weights['training_config'] != config
                or weights['model_config'] != config['model'] or weights['normalizer_split'] != 'TRAIN'
                or weights['dataset_manifest']['condition_schema'] != TASK_CONDITION_HYBRID
                or weights['dataset_manifest']['data_hash'] != data_hash
                or weights['best_val'] != result['best_val_v_mse']):
            raise ValueError(f'Cached training checkpoint identity differs from its receipt: {checkpoint}')
    # The saved source hash describes the original training, including a dirty
    # worktree. Recovery verifies those immutable artifacts, not today's source.


def _validated_training(directory, config, data_hash):
    directory.mkdir(parents=True, exist_ok=True)
    _write_frozen(directory/'locked_training.json', config)
    dataset = Path(config['dataset'])
    if read_json(dataset/'dataset_manifest.json')['data_hash'] != data_hash:
        raise ValueError('Training dataset differs from the registered experiment')
    check_digest(dataset/'prior.npz', data_hash)
    receipt = directory/'receipt.json'
    if receipt.is_file():
        result = read_json(receipt)
        _verify_cached_training(directory, config, data_hash, result)
        return result
    restart = _training_restart(directory, config['updates'], data_hash)
    result = train(directory, config, resume=restart)
    best = Path(result['checkpoint'])
    last = directory/'last.pt'
    _, weights, identity = load_model(last, device='cpu')
    _, selected, selected_identity = load_model(best, device='cpu')
    if (not result['passed'] or result['updates'] != config['updates'] or identity['update'] != config['updates']
            or weights['dataset_hash'] != data_hash or weights['dataset_manifest']['condition_schema'] != TASK_CONDITION_HYBRID
            or weights['training_config'] != config or weights['normalizer_split'] != 'TRAIN'):
        raise ValueError(f'Actual training did not meet the declared EMA/normalization evidence: {directory}')
    if (selected['dataset_hash'] != data_hash or selected['training_config'] != config
            or selected['best_val'] != result['best_val_v_mse']
            or selected_identity['update'] > config['updates']):
        raise ValueError(f'The selected EMA differs from the recorded best validation outcome: {directory}')
    logs = [directory/'loss.jsonl',directory/'validation.jsonl']
    for log in logs:
        rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        if not rows or any('interior_v_mse' not in row or 'terminal_v_mse' not in row for row in rows):
            raise ValueError(f'Training omitted block-level v-prediction evidence: {log}')
    result.update(latest_checkpoint=str(last), latest_checkpoint_hash=digest(last), model_config=config['model'],
                  training_config_sha256=digest(directory/'locked_training.json'),
                  log_hashes={str(log):digest(log) for log in logs}, checkpoint_hash=digest(best))
    atomic_json(receipt, result)
    return result


def train_ablations(work):
    output = work.output/'checkpoints'
    contract = read_json(output/'model_contract.json')
    history = work.config['history']
    m0 = (work.root/history['workspace']/history['checkpoint']).resolve()
    models = {'M0':dict(checkpoint=str(m0), checkpoint_hash=check_digest(m0,history['checkpoint_sha256']), historical=True)}
    for name in MODES:
        before = time.perf_counter()
        work.progress(dict(operation='TRAIN_FIXED_CONDITION_ABLATIONS', active_model=name,
                           completed_training_runs=len(models)-1, requested_updates=contract['variants'][name]['updates']))
        models[name] = _validated_training(output/name, contract['variants'][name], contract['subset_sha256'])
        print(f'{name} EMA checked ({time.perf_counter()-before:.1f}s)', flush=True)
    report = output/'ablation_manifest.json'
    _write_frozen(report, dict(models=models, data_sha256=contract['subset_sha256'], train_family_count=1024))
    return done([report, *[output/name/'receipt.json' for name in MODES]], 'M1–M3 的匹配训练预算、EMA 及验证日志均已核验',
                completed_training_runs=len(MODES))


def _evaluate_condition(work, folder, source_root, source, task_file, checkpoint, seeds, method):
    from ffgd_compare_joint_pairs import run_stage
    from ffgd_v2_hint16 import _replace_file
    from ffgd_verify_multimodal import invoke_cli
    from .spec_hint16 import _failed_process_group

    output = folder/'runs'/task_file.parent.name
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(work.root/'configs/ffgd/unified/plan_joint_pair_alignment.json')
    config.update(checkpoint=str(checkpoint), profile=str(work.root/config['profile']), call_audit_backend='trace')
    config['budget'].update(seeds=seeds, boundary_origin='initial_position')
    if method == 'bare':
        config['budget']['sampling'].update(guide_steps=0, task_metric=False, local_metric='none')
    _replace_file(folder/f'{method}_plan.json', config)
    experiment = dict(call_audit_backend=config['call_audit_backend'],
                      physical_budget=work.config['initial_budgets']['physical_optimization'])

    def runtime_path(name):
        identity = sha256((output/name).relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
        return work.output/'cli_runtime'/identity

    def invoke(group, name, *args):
        return invoke_cli(group, name, *args, cwd=source_root,
                          timeout=config['budget']['max_wall_seconds']+75, runtime=runtime_path(name))

    try:
        stage = run_stage(output, task_file, experiment, method, seeds, source, invoke=invoke,
                          require_full_updates=False)
    except RuntimeError:
        duration = read_json(task_file)['task']['duration']
        stage = _failed_process_group(output, method, seeds, duration)
        if stage is None:
            raise
    evidence = sorted(output.glob(f'{method}_attempt_*.*'))
    for attempt in sorted(output.glob(f'{method}_attempt_*.json')):
        terminal = runtime_path(attempt.stem)/'terminal_failure.json'
        if terminal.is_file():
            evidence.append(terminal)
    if stage['run'] is not None:
        run = Path(stage['run'])
        manifest = run/'planning_manifest.json'
        check_digest(checkpoint, read_json(manifest)['checkpoint']['sha256'])
        evidence.extend(run/name for name in ('manifest.json', 'planning_manifest.json', 'planning_result.json',
                                               'architecture_sentinel.json', 'submitted_problem.json'))
    stage['run_files'] = {str(path):digest(path) for path in evidence}
    return stage


def compare_conditions(work):
    from itertools import combinations
    from ffgd_compare_joint_pairs import distribution
    from ffgd_v2_hint16 import _check_public_case, _planner_snapshot
    from ffgd_v2_prior_ablation import _near, _path_signatures

    output = work.output/'ablations/conditions'
    frozen = work.output/'diagnostics/hint16'
    old = read_json(frozen/'comparison.json')
    manifest = read_json(frozen/'manifest.json')
    seeds = manifest['candidate_seeds']
    strategy = read_json(work.output/'diagnostics/endpoint_decision.json')['strategy']
    models = read_json(work.output/'checkpoints/ablation_manifest.json')['models']
    declared_tasks=[row['id'] for row in manifest['problems']]
    if (not seeds or len(set(seeds))!=len(seeds) or not declared_tasks
            or len(set(declared_tasks))!=len(declared_tasks)
            or [row['id'] for row in old['cases']]!=declared_tasks
            or any(row['sha256']!=expected['sha256'] for row,expected in zip(old['cases'],manifest['problems']))
            or set(models)!={'M0',*MODES}):
        raise ValueError('Condition comparison differs from its declared task, seed or model matrix')
    near = dict(near_position_mm=20., near_rotation_deg=3.5)
    backend, source = _planner_snapshot(work.root, output)
    variants = tuple(MODES)
    results = []
    for index, case in enumerate(old['cases']):
        task_file = _check_public_case(frozen/'public', case)
        arms = {'M0':{method:case['arms'][strategy][method] for method in ('bare','guided')}}
        order = variants[index % len(variants):] + variants[:index % len(variants)]
        for name in order:
            weights = models[name]
            check_digest(weights['checkpoint'], weights['checkpoint_hash'])
            folder = output/'tasks'/case['id']/name
            stages = {}
            for method in ('bare','guided'):
                work.progress(dict(operation='DEVELOPMENT_CONDITION_COMPARISON', completed_tasks=index,
                                   requested_tasks=len(old['cases']), task=case['id'], model=name, method=method))
                stages[method] = _evaluate_condition(work, folder, backend, source, task_file, weights['checkpoint'], seeds, method)
            arms[name] = stages
        for method in ('bare','guided'):
            for name,arm in arms.items():
                records=arm[method]['records']
                if ([row['seed'] for row in records]!=seeds
                        or [row['candidate_index'] for row in records]!=list(range(len(seeds)))):
                    raise ValueError(f'Condition task/seed order is incomplete or unpaired: {case["id"]}/{name}/{method}')
            for rows in zip(*(arm[method]['records'] for arm in arms.values())):
                hashes = {row['initial_noise_hash'] for row in rows if row['initial_noise_hash'] is not None}
                if len(hashes) > 1:
                    raise ValueError(f'Condition methods used different diffusion noise on {case["id"]}/{method}')
        for name, arm in arms.items():
            stage = arm['bare']
            diversity_file = output/'tasks'/case['id']/name/'path_diversity.json'
            if diversity_file.is_file():
                diversity = read_json(diversity_file)
            else:
                diversity = [] if stage['run'] is None else _path_signatures(stage, task_file)
                _write_frozen(diversity_file, diversity)
            stage['path_diversity'] = diversity
            available=[] if stage['run'] is None else [row['seed'] for row in stage['records']
                if (Path(stage['run'])/f'candidate_{row["candidate_index"]:03d}/candidate.npz').is_file()]
            paired_seeds=list(combinations(available,2))
            if len(paired_seeds)!=len(diversity):
                raise ValueError(f'Saved path diversity differs from available candidate pairs: {case["id"]}/{name}')
            stage['path_diversity_seeds']=[list(pair) for pair in paired_seeds]
        results.append(dict(task=case['id'], inputs_sha256=case['sha256'], arms=arms))

    def measured_pose(row):
        return all(row.get(key) is not None and np.isfinite(row[key])
                   for key in ('terminal_position_mm','terminal_rotation_deg'))

    def measured_physics(row):
        return row['status'] in ('PLAN_VALID','REJECTED') and row.get('observed_validator_status')==row['status']

    summary = {}
    for name in models:
        bare = [row['arms'][name]['bare'] for row in results]
        guided = [row['arms'][name]['guided'] for row in results]
        pairs = [pair for stage in bare for pair in stage['path_diversity']]
        failing = [row for stage in guided for row in stage['records'] if row['status'] != 'PLAN_VALID']
        summary[name] = dict(bare_near=sum(_near(row, near) for stage in bare for row in stage['records']),
                             bare_requested=sum(len(stage['records']) for stage in bare),
                             strict_guided_tasks=sum(any(row['status']=='PLAN_VALID' for row in stage['records']) for stage in guided),
                             strict_guided_candidates=sum(row['status']=='PLAN_VALID' for stage in guided for row in stage['records']),
                             guided_requested=sum(len(stage['records']) for stage in guided),
                             bare_wall_seconds=distribution(stage.get('augmented_unit_wall_seconds', stage['unit_wall_seconds'])
                                                            for stage in bare),
                             guided_wall_seconds=distribution(stage.get('augmented_unit_wall_seconds', stage['unit_wall_seconds'])
                                                              for stage in guided),
                             guided_failure_statuses=dict(Counter(row['status'] for row in failing)),
                             guided_failed_gates=dict(Counter(gate for row in failing for gate in row['failures'])),
                             bare_pose_measured=sum(measured_pose(row) for stage in bare for row in stage['records']),
                             bare_pose_unmeasured_statuses=dict(Counter(row['status'] for stage in bare for row in stage['records']
                                                                       if not measured_pose(row))),
                             bare_statuses=dict(Counter(row['status'] for stage in bare for row in stage['records'])),
                             guided_physics_measured=sum(measured_physics(row) for stage in guided for row in stage['records']),
                             diversity={key:distribution(pair[key] for pair in pairs) for key in pairs[0]} if pairs else {})
        summary[name]['bare_measured_outside_near']=summary[name]['bare_pose_measured']-summary[name]['bare_near']

    # All secondary dimensions retain their physical units; no scalar weights.
    metrics={}
    physical_pairs=[]
    costs={method:[] for method in ('bare','guided')}
    diversity_pairs=[]
    noise_pairing={method:dict(paired=len(results)*len(seeds),both_observed=0) for method in ('bare','guided')}
    for case in results:
        left,right=case['arms']['M2'],case['arms']['M3']
        for method in ('bare','guided'):
            for a,b in zip(left[method]['records'],right[method]['records']):
                noise_pairing[method]['both_observed']+=int(a['initial_noise_hash'] is not None and b['initial_noise_hash'] is not None)
            stages=[left[method],right[method]]
            values=[stage.get('augmented_unit_wall_seconds',stage['unit_wall_seconds']) for stage in stages]
            if all(all(measured_physics(row) for row in stage['records']) for stage in stages) and all(
                    value is not None and np.isfinite(value) and value>=0 for value in values):
                costs[method].append(dict(task=case['task'],M2=values[0],M3=values[1]))
        for a,b in zip(left['guided']['records'],right['guided']['records']):
            if measured_physics(a) and measured_physics(b):
                physical_pairs.append(dict(task=case['task'],seed=a['seed'],M2=a['failures'],M3=b['failures']))
        lookup=[dict(zip(map(tuple,arm['bare']['path_diversity_seeds']),arm['bare']['path_diversity']))
                for arm in (left,right)]
        for pair in sorted(lookup[0].keys() & lookup[1].keys()):
            diversity_pairs.append(dict(task=case['task'],seeds=list(pair),M2=lookup[0][pair],M3=lookup[1][pair]))

    def metric(name, direction, rows):
        if not rows:
            metrics[name]=dict(status='UNMEASURED',direction=direction,paired_samples=0,M2=None,M3=None)
            return
        # Match tasks before reducing, so an incomplete task does not acquire a
        # different weight merely because more candidate-pair files survived.
        tasks=sorted({row['task'] for row in rows})
        by_task=[dict(task=task,paired_samples=sum(row['task']==task for row in rows),
                      **{key:float(np.mean([row[key] for row in rows if row['task']==task])) for key in ('M2','M3')})
                 for task in tasks]
        values={key:float(np.mean([row[key] for row in by_task])) for key in ('M2','M3')}
        metrics[name]=dict(status='MEASURED',direction=direction,paired_samples=len(rows),paired_tasks=len(tasks),
                           paired_values=rows,task_means=by_task,**values)

    gates=sorted({gate for row in physical_pairs for key in ('M2','M3') for gate in row[key]})
    for gate in gates:
        metric('failed_gate/'+gate,'min',[dict(task=row['task'],seed=row['seed'],
                                              **{key:int(gate in row[key]) for key in ('M2','M3')}) for row in physical_pairs])
    for method,rows in costs.items():
        metric(method+'_wall_seconds','min',rows)
    diversity_fields=('joint_path_max_rad','terminal_joint_max_rad','tip_path_max_m','base_path_max_translation_m',
                      'base_path_max_rotation_rad','terminal_base_rotation_rad','terminal_base_translation_m')
    for field in diversity_fields:
        rows=[dict(task=row['task'],seeds=row['seeds'],**{key:row[key][field] for key in ('M2','M3')})
              for row in diversity_pairs if all(row[key].get(field) is not None and np.isfinite(row[key][field]) for key in ('M2','M3'))]
        metric('diversity/'+field,'max',rows)
    physical_status='MEASURED' if physical_pairs else 'UNMEASURED'
    complete=bool(physical_pairs) and all(row['status']=='MEASURED' for row in metrics.values())
    preference=[]
    for row in metrics.values():
        if row['status']=='MEASURED':
            difference=row['M3']-row['M2']
            preference.append(np.sign(difference)*(1 if row['direction']=='max' else -1))
    dominance=('UNMEASURED' if not complete else 'M3_DOMINATES' if all(value>=0 for value in preference) and any(value>0 for value in preference)
               else 'M2_DOMINATES' if all(value<=0 for value in preference) and any(value<0 for value in preference)
               else 'EXACT_TIE' if all(value==0 for value in preference) else 'INCOMPARABLE_TRADEOFF')
    primary={name:[summary[name]['strict_guided_tasks'],summary[name]['bare_near']] for name in ('M2','M3')}
    if primary['M2']!=primary['M3']:
        winner=max(primary,key=primary.get)
        reason=('STRICT_GUIDED_TASKS' if primary['M2'][0]!=primary['M3'][0] else 'BARE_NEAR')
    else:
        winner='M3' if dominance=='M3_DOMINATES' else 'M2'
        reason='PAIRED_SECONDARY_'+dominance
    choice=dict(primary_values=primary,secondary_applied=primary['M2']==primary['M3'],secondary_status=dominance,
                reason=reason,secondary_metrics=metrics,paired_physics_status=physical_status,
                paired_physics_candidates=len(physical_pairs),paired_physics_values=physical_pairs,
                paired_diversity_seed_pairs=len(diversity_pairs),noise_pairing=noise_pairing,
                reducer='Mean over paired observations within task, then equal mean over paired tasks.',
                missing_policy='Resource-unmeasured physics is excluded, never assigned a physical score; incomplete secondary comparison defaults to M2.',
                fallback='M2 for exact ties, missing measurements or opposing secondary advantages')
    comparison = output/'comparison.json'
    decision = output/'decision.json'
    _write_frozen(comparison, dict(tasks=len(results), seeds=seeds, frozen_hint16_sha256=digest(frozen/'manifest.json'),
                                  m0_strategy=strategy, local_physics_budget=work.config['initial_budgets']['physical_optimization'],
                                  all_results=results, summary=summary))
    _write_frozen(decision, dict(winner=winner, mode=MODES[winner], comparison_sha256=digest(comparison),
                                ranking=['strict_guided_tasks','bare_near','paired_failure_cost_diversity_dominance','M2_if_tied_or_incomparable'],
                                selection_evidence=choice,test96_used=False,
                                m0_is_historical_reference=True))
    return done([comparison,decision], f'四组在同一 Hint16 开发任务和配对种子完成对照，选定 {winner}')


def _main_inference_verdict(work, folder, path, stage):
    """Retry only a recorded process/resource exit before any candidate artifact."""
    for file, expected in stage['run_files'].items():
        check_digest(file, expected)
    artifacts = []
    # run_stage can recover a native crash via its second CLI attempt. A final
    # zero-sample run does not erase a candidate left by the first attempt.
    for index in (1, 2):
        output = folder/'evaluation/runs'/path.parent.name/f'bare_attempt_{index}'
        identity = sha256(output.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
        artifacts.extend((work.output/'cli_runtime'/identity).glob('runs/*/candidate_*/candidate.npz'))
    if stage['run'] is None:
        attempts = stage.get('runtime_attempts', [])
        observed = []
        for index, attempt in enumerate(attempts, 1):
            output = folder/'evaluation/runs'/path.parent.name/f'bare_attempt_{index}'
            identity = sha256(output.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
            runtime = work.output/'cli_runtime'/identity
            terminal = runtime/'terminal_failure.json'
            if str(terminal) not in stage['run_files']:
                return 'TERMINAL_INFERENCE_FAILURE', 'Process exit lacks its immutable terminal receipt', None
            receipt = read_json(terminal)
            command = ['-m', 'ffgd.cli', 'plan', '--config', str(folder/'evaluation/bare_plan.json'), '--task', str(path)]
            if receipt['outcome'] != attempt or receipt['command'][1:] != command:
                raise ValueError(f'Main inference process receipt differs from its request: {terminal}')
            observed.append(attempt)
        timeout = bool(observed) and observed[-1]['status'] == 'PROCESS_TIMEOUT' and observed[-1]['exit_code'] == 124
        native = len(observed) == 2 and all(row['exit_code'] & 0xFFFFFFFF == 0xC0000005 for row in observed)
        if not artifacts and (timeout or native) and all(row['run'] is None for row in observed):
            return 'RESOURCE_BLOCK_BEFORE_CANDIDATE', 'Recorded timeout or native process exit without a candidate', None
        return 'TERMINAL_INFERENCE_FAILURE', 'Process exit has candidate evidence or lacks a retryable terminal status', None

    run = Path(stage['run'])
    candidate = run/'candidate_000/candidate.npz'
    if not candidate.is_file():
        outcome = read_json(run/'planning_result.json')
        rows = outcome['records']
        resource_errors = {'PLANNING_WALL_BUDGET_EXHAUSTED', 'RESOURCE_WALL_BUDGET_EXHAUSTED',
                           'RESOURCE_MEMORY_BUDGET_EXHAUSTED'}
        resource = bool(rows) and outcome.get('sampled') == 0 and all(
            row.get('sampled') is False and (row['status'] == 'NOT_RUN_BUDGET_EXHAUSTED'
                or (row['status'] == 'INCOMPLETE_BUDGET' and row.get('error') in resource_errors)) for row in rows)
        if resource and not artifacts and not any(run.glob('candidate_*/candidate.npz')):
            return 'RESOURCE_BLOCK_BEFORE_CANDIDATE', 'Committed CLI exhausted resources before sampling a candidate', None
        return 'TERMINAL_INFERENCE_FAILURE', 'Committed inference has no candidate; physical/numerical evidence is retained', None
    try:
        arrays = _load_arrays(candidate)
        valid = (arrays['free'].shape == (323,) and np.isfinite(arrays['free']).all()
                 and np.isfinite(arrays['control']).all() and stage['records'][0]['network_calls'] == 32)
    except (OSError, EOFError, KeyError, ValueError):
        valid = False
    return ('FINITE_PUBLIC_CANDIDATE' if valid else 'TERMINAL_INFERENCE_FAILURE',
            'Finite 323-dimensional candidate with 32 network calls' if valid else 'Candidate failed the finite 323-dimensional/32-call contract',
            dict(path=str(candidate), sha256=digest(candidate)))


def _main_inference(work, smoke, backend, source, path, weights, selection_path):
    from .campaign import BlockedWork

    preset = work.root/'configs/ffgd/unified/plan_joint_pair_alignment.json'
    profile = work.root/read_json(preset)['profile']
    public = read_json(path)
    inputs = [path, preset, profile, Path(weights['checkpoint']), selection_path]
    if 'snapshot_file' in public['initial']:
        inputs.append(path.parent/public['initial']['snapshot_file'])
    protocol = smoke/'protocol.json'
    _write_frozen(protocol, dict(schema='ffgd_main_inference_recovery_v1',
                                inputs={str(file):digest(file) for file in inputs}, source_sha256=source,
                                seeds=[667343], method='bare', max_process_retries=work.config['max_process_retries']))
    previous = None
    for revision in range(work.config['max_process_retries']+1):
        folder = smoke if revision == 0 else smoke/'retries'/f'retry_{revision:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder/'inference_receipt.json'
        identity = dict(revision=revision, protocol_sha256=digest(protocol), previous=previous)
        if receipt.is_file():
            result = read_json(receipt)
            if any(result[key] != value for key, value in identity.items()):
                raise ValueError(f'Main inference recovery identity changed: {receipt}')
            stage = result['stage']
            for file, expected in stage['run_files'].items():
                check_digest(file, expected)
            if result['candidate'] is not None:
                check_digest(result['candidate']['path'], result['candidate']['sha256'])
        else:
            stage = _evaluate_condition(work, folder/'evaluation', backend, source, path,
                                        weights['checkpoint'], [667343], 'bare')
            status, reason, candidate = _main_inference_verdict(work, folder, path, stage)
            result = dict(identity, status=status, reason=reason, candidate=candidate, stage=stage)
            _write_frozen(receipt, result)
        if result['status'] == 'FINITE_PUBLIC_CANDIDATE':
            return stage, result['candidate'], receipt
        if result['status'] != 'RESOURCE_BLOCK_BEFORE_CANDIDATE':
            raise ValueError(f'The trained EMA inference has a terminal non-resource failure: {receipt}')
        previous = dict(path=str(receipt), sha256=digest(receipt))
    raise BlockedWork(f'Main EMA training is preserved; inference exhausted the registered '
                      f'{work.config["max_process_retries"]} process/resource retries before sampling: {receipt}')


def train_main_model(work):
    from ffgd_v2_hint16 import _planner_snapshot

    output = work.output/'checkpoints'
    contract = read_json(output/'model_contract.json')
    selection_path = work.output/'ablations/conditions/decision.json'
    selected = read_json(selection_path)
    config = dict(contract['full_training'], v2_condition_mode=selected['mode'],
                  v2_hint_dropout=contract['full_hint_dropout'] if selected['winner']=='M3' else 0.)
    weights = _validated_training(output/'main',config,contract['full_data_sha256'])
    smoke_manifest = read_json(work.output/'datasets/task_family_smoke/manifest.json')
    source_family = next(row for row in smoke_manifest['families'] if row['kept'])
    path = Path(source_family['path']).parent/'public/problem.json'
    smoke = output/'main_inference'
    backend, source = _planner_snapshot(work.root, smoke)
    stage, candidate, inference_receipt = _main_inference(work, smoke, backend, source, path, weights, selection_path)
    report = output/'main_manifest.json'
    result = dict(weights, model=selected['winner'], selection_sha256=digest(selection_path),
                  inference_smoke=dict(stage=stage, public_task_sha256=digest(path), free_dim=323,
                                       candidate_sha256=candidate['sha256']))
    if not report.is_file() or 'recovery_receipt' in read_json(report).get('inference_smoke', {}):
        result['inference_smoke']['recovery_receipt'] = dict(path=str(inference_receipt), sha256=digest(inference_receipt))
    # A legacy success published just before interruption is already immutable.
    _write_frozen(report, result)
    return done([report,output/'main/receipt.json',inference_receipt], '完整数据主模型完成训练，并通过 32 步、323 维公开任务推理检查',
                completed_training_runs=1)
