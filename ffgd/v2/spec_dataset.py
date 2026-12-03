"""Build and audit the fixed task-family splits for the V2 campaign."""
from collections import Counter
from concurrent.futures.process import BrokenProcessPool
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import psutil
import torch

from ..architecture_guard import LegacySentinel
from ..api import task_codec
from ..contracts import Candidate
from ..data import _joint_pair_control, _prior_npz
from ..geometry import Geometry
from ..orchestration import atomic_json
from ..physics import DifferentiableTree
from ..problem_io import load_problem
from ..propagation import Propagator
from ..training import _v2_training_views
from ..validation import input_identity, validate
from .campaign import ProcessFailure, done
from .dataset import (_exclude_holdout, _family_chunk, _finalize, _load_arrays, generation_worker_count,
                      run_family_shards)
from .family_modes import PUBLIC_MODE_TYPES, slot_spec
from .history import check_digest, digest, read_json
from .task_condition import EndpointHint, TASK_CONDITION_HYBRID, bind_public_prior


def _inputs(work):
    output = work.output / 'datasets'
    dataset_config = work.root / 'configs/ffgd/v2/dataset.json'
    options = read_json(dataset_config)
    if options['schema'] != 'ffgd_task_consistent_families_v2':
        raise ValueError('Unregistered V2 dataset schema')
    definition = work.root / options['definition']
    config = dict(read_json(definition), **options)
    endpoint = work.output / 'diagnostics/endpoint_decision.json'
    policy = read_json(endpoint)
    profile = work.root / config['profile']
    test24 = work.root / work.config['history']['test24'] / 'frozen_v1/holdout_manifest.json'
    check_digest(test24, work.config['history']['holdout_sha256'])
    hint16 = work.output / 'diagnostics/hint16/manifest.json'
    source_paths = ('dataset.py', 'family_modes.py', 'family_geometry.py', 'task_condition.py',
                    'hints.py', '../validation.py', '../data.py')
    contract = dict(schema=config['schema'], config_sha256=digest(dataset_config), definition_sha256=digest(definition),
                    profile_sha256=digest(profile), endpoint_decision_sha256=digest(endpoint),
                    hint16_sha256=digest(hint16), test24_sha256=digest(test24), hint_parameters=policy,
                    source_sha256={path: digest(Path(__file__).parent / path) for path in source_paths})
    return output, config, read_json(profile), policy, contract, (test24, hint16)


def _write_frozen(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f'Existing input receipt differs: {path}')
    else:
        atomic_json(path, value)


def verify_condition_schema(work):
    task_tests = ('test_v2_task_condition.py', 'test_problem_contract.py', 'test_boundary_origin.py')
    command = [sys.executable, '-m', 'pytest', '-q', *[f'ffgd/tests/{name}' for name in task_tests]]
    process = subprocess.run(command, cwd=work.root, capture_output=True, encoding='utf-8', errors='replace')
    log = work.log_dir / 'condition_tests.log'
    log.write_text(process.stdout + process.stderr, encoding='utf-8')
    if process.returncode:
        raise ValueError(f'Task-condition schema checks failed: {log}')
    report = work.output / 'datasets/condition_contract.json'
    atomic_json(report, dict(schema=TASK_CONDITION_HYBRID, token_width=32,
                             task_frame='INITIAL_BASE', initial_momentum_reference='INITIAL_BASE_ORIGIN',
                             rotation='FIRST_TWO_ROTATION_COLUMNS', supports_mask=True,
                             supports_variable_length_padding=True, shared_residual_coordinates=True,
                             tests=dict(command=command, exit_code=process.returncode,
                                        summary=process.stdout.strip().splitlines()[-1])))
    return done([report, log], '任务条件的初始基座系、姿态、动量、mask、padding 和旧接口回归通过')


def generate_smoke_families(work):
    torch.set_num_threads(1)
    output, config, profile, policy, contract, holdouts = _inputs(work)
    smoke = output/'task_family_smoke'
    spec = config['smoke']
    config = dict(config, seed=spec['seed'])
    tasks = [slot_spec(index, split, config) for split, indices in [('TRAIN', spec['train_indices']), ('VAL', spec['val_indices'])]
             for index in indices]
    contract = dict(contract, smoke=spec)
    _write_frozen(smoke/'inputs.json', contract)
    excluded = np.asarray([q for path in holdouts for q in _exclude_holdout(path)])
    files, _ = run_family_shards(config, profile, excluded, policy, smoke, contract, tasks,
                                 generation_worker_count(min(4, len(tasks))), work.progress)
    rows = [(Path(file), read_json(file)) for file in files]
    valid = [(file, row) for file, row in rows if row['kept'] >= 2]
    if not valid:
        raise ValueError(f'The smoke tasks produced no public task with distinct feasible trajectories: {smoke}')
    first, row = next(((file, row) for file, row in valid if row['slot']['split'] == 'TRAIN'), valid[0])
    public = first.parent/'public/problem.json'
    snapshot_file = public.parent/'initial_state.npz'
    hint_file = public.parent/'hint.json'
    cached_hint = read_json(hint_file)
    weights = dict(dataset_manifest=dict(condition_schema=TASK_CONDITION_HYBRID, hint_parameters=policy),
                   v2_condition_mode='world_and_hint')
    guard = LegacySentinel(allowed_data_reads=[public, snapshot_file], call_backend='trace')
    with guard:
        robot, initial, task, problem = load_problem(public)
        codec, _, _, online = bind_public_prior(robot, initial, task, weights)
    if 'nominal_joint_goal' in problem['task'] or np.count_nonzero(robot.restore(initial).qvel):
        raise ValueError('Published family leaks a terminal construction pose or starts in motion')
    if guard.report()['forbidden_calls'] or cached_hint['data_read_audit']['blocked']:
        raise ValueError('Private witness access was detected')
    np.testing.assert_allclose(cached_hint['chosen']['goal'], online['endpoint_estimate']['chosen']['goal'], rtol=0., atol=1e-12)
    arrays = _load_arrays(first.parent/'offline/learning_views.npz')
    np.testing.assert_allclose(codec.decode(arrays['z']), arrays['control'], rtol=0., atol=1e-10)
    np.testing.assert_array_equal(arrays['z'], arrays['z_nohint'])
    report = smoke/'manifest.json'
    atomic_json(report, dict(families=[dict(path=str(file), sha256=digest(file), kept=row['kept']) for file,row in rows],
                             verified_public=str(public), verified_public_sha256=digest(public),
                             estimator_read_audit=guard.report(), label_estimator_audit=cached_hint['data_read_audit'],
                             shared_task_modes=row['kept'], distinct_training_families=len(valid), reproduction_seed=spec['seed']))
    return done([report, *[file for file, _ in rows]],
                f'{len(valid)} 个试制任务含多条有效轨迹，已核对同一公开提示入口及残差解码')


def audit_modes(work):
    output = work.output/'datasets'
    manifest = output/'task_family_smoke/manifest.json'
    families = []
    for row in read_json(manifest)['families']:
        check_digest(row['path'], row['sha256'])
        families.append(read_json(row['path']))
    attempted = [row for family in families for row in family['mode_attempts']]
    mode_attempts = Counter(row['path_type'] for row in attempted)
    required = {'synchronous', 'continuum_first', 'rigid_first', 'low_frequency', 'coordinated_reaction'}
    if required - set(mode_attempts):
        raise ValueError('The smoke samples did not actually exercise each public motion-template family')
    differences = [d for row in attempted for d in row.get('differences_to_retained_modes', [])]
    if not differences or not all(set(d) >= {'joint_path_max_rad', 'terminal_joint_max_rad', 'tip_path_max_m',
                                            'base_path_max_translation_m', 'terminal_base_rotation_rad'} for d in differences):
        raise ValueError('Mode audit requires joint, terminal, tip, and base diversity evidence')
    report = output/'mode_audit.json'
    atomic_json(report, dict(smoke_manifest_sha256=digest(manifest), attempted=dict(mode_attempts),
                             kept=dict(Counter(row['mode'] for family in families for row in family.get('modes', []))),
                             rejections=dict(Counter(row['reason'] for row in attempted if row['reason'])),
                             retained_difficult_families=sum(row.get('retained_difficult', False) for row in families),
                             families_with_no_certified_witness=sum(not row['kept'] for row in families),
                             path_difference_records=len(differences)))
    return done([report], f'{len(attempted)} 次轨迹模态提案保留了成败和关节、基座、双末端差异')


def freeze_dataset(work):
    output, config, _, _, contract, holdouts = _inputs(work)
    budgets = work.config['initial_budgets']
    counts = (config['train_families'], config['val_families'], config['ablation_train_families'], config['target_modes'])
    if counts != tuple(budgets[key] for key in ('train_families', 'val_families', 'ablation_train_families', 'goal_modes_per_family')):
        raise ValueError('The full task-family matrix differs from the registered counts')
    bands = config['duration_bands']
    category = np.asarray(list(config['duration_mix'].values()))
    if (bands[0][0] != 4.5 or bands[-1][-1] != 16. or not config['stationary_start']
            or category.sum(axis=0).tolist() != [30, 25, 25, 20]
            or category.sum(axis=1).tolist() != [25, 25, 30, 20]
            or config['uncertified_task_reserves'] != 0):
        raise ValueError('Invalid registered task duration, initial-momentum, or allocation protocol')
    report = output/'protocol.json'
    subset = [slot_spec(index, 'TRAIN', config)['id'] for index in range(config['ablation_train_families'])]
    _write_frozen(report, dict(schema='ffgd_dataset_generation_protocol_v2', immutable_inputs=contract,
                               train=config['train_families'], val=config['val_families'], fixed_ablation_families=subset,
                               ablation_missing_slot_rule='first other eligible TRAIN slot by registered slot index',
                               slots_use_split_seed_components=True, profile_category_weights=category.sum(axis=1).tolist(),
                               duration_bands=bands, band_percentages=category.sum(axis=0).tolist(),
                               counts_per_category_and_band=config['duration_mix'], mode_templates=list(PUBLIC_MODE_TYPES),
                               full_native_certification_for=['reference_witness', 'VAL', 'held_out_test'],
                               train_screen=config['training_screen'], native_audit=config['native_audit'],
                               max_task_attempts=config['max_task_attempts'], attempts_per_mode=config['attempts_per_mode'],
                               shard_policy=dict(families_per_shard=config['chunk_families'],prefetch_chunks=2,
                                                 commit_in_registered_slot_order=True),
                               excluded_before_generation={str(path): digest(path) for path in holdouts},
                               conserves_zero_initial_robot_momentum=True, physically_active_ratio=config['active_dynamics_ratio']))
    return done([report], '冻结 4,096/512 工作单元、固定 1,024 子集、筛查和独立原生抽查规则')


def generate_registered_dataset(work):
    output, config, profile, policy, contract, holdouts = _inputs(work)
    frozen = output/'protocol.json'
    if read_json(frozen)['immutable_inputs'] != contract:
        raise ValueError('Inputs changed after dataset protocol freeze')
    counts = [(split,config[key]) for split,key in (('TRAIN','train_families'),('VAL','val_families'))]
    tasks = [slot_spec(index, split, config) for split,count in counts for index in range(count)]
    excluded = np.asarray([q for path in holdouts for q in _exclude_holdout(path)])
    contract = dict(contract, protocol_sha256=digest(frozen))
    _write_frozen(output/'inputs.json', contract)
    workers = generation_worker_count(config['worker_upper_bound'])
    try:
        files, shards = run_family_shards(config, profile, excluded, policy, output, contract, tasks, workers,
                                          work.progress, shard_name='shards', prefetch_chunks=2)
    except BrokenProcessPool as error:
        raise ProcessFailure('A dataset worker exited before its family receipt was committed') from error
    quality, training_manifest, labels = _finalize(output, output, files, shards, config, profile, excluded, contract,
                                                   shard_name='shards')
    manifest = output/'manifest.json'
    _write_frozen(manifest, dict(read_json(training_manifest), training_manifest=str(training_manifest),
                                 training_manifest_sha256=digest(training_manifest), completed_family_slots=dict(counts)))
    return done([manifest, training_manifest, labels, quality],
                f'{len(tasks):,} 个家族工作单元有真实记录，保留 {read_json(manifest)["accepted"]:,} 条轨迹',
                completed_train_families=dict(counts)['TRAIN'], completed_val_families=dict(counts)['VAL'])


def _dataset_files(output):
    manifest_path = output/'manifest.json'
    manifest = read_json(manifest_path)
    training_manifest = Path(manifest['training_manifest'])
    check_digest(training_manifest, manifest['training_manifest_sha256'])
    labels = training_manifest.parent/'prior.npz'
    check_digest(labels, manifest['data_hash'])
    return manifest, labels


def _native_sample(families, config):
    strata = {}
    for file, family in families:
        if family['slot']['split'] != 'TRAIN':
            continue
        for index, mode in enumerate(family['modes']):
            if mode['validation']['status'] == 'SCREEN_VALID':
                key = family['slot']['profile'], mode['mode']
                strata.setdefault(key, []).append((file, family['slot']['id'], index, mode['seed']))
    eligible = sum(len(group) for group in strata.values())
    policy = config['native_audit']
    count = min(eligible, policy['maximum'], max(policy['minimum'], int(np.ceil(eligible*policy['fraction']))))
    rng = np.random.default_rng(policy['seed'])
    for group in strata.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < count:
        for group in strata.values():
            if group:
                selected.append(group.pop())
                if len(selected) == count:
                    break
    return eligible, selected


def _audit_residual_labels(arrays, families):
    labels = arrays['z']
    controls = arrays['control']
    if (labels.shape != (len(controls), 323) or controls.shape != (len(labels), 24, 17)
            or not np.isfinite(labels).all() or not np.isfinite(controls).all()
            or not np.array_equal(labels, arrays['z_nohint'])):
        raise ValueError('Dataset residuals must be finite shared 323-dimensional labels')
    train = np.flatnonzero(arrays['is_train'])
    if len(train) == 0 or len(train) == len(labels):
        raise ValueError('The dataset requires independent TRAIN and VAL labels')
    if not np.isfinite(arrays['initial_q']).all():
        raise ValueError('Dataset initial joint states must be finite')
    first, _ = families[0]
    robot, snapshot, task, _ = load_problem(first.parent/'public/problem.json')
    codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
    maximum_reconstruction = 0.
    maximum_boundary = 0.
    for file, family in families:
        group = family['slot']['index'] + (1_000_000 if family['slot']['split'] == 'VAL' else 0)
        rows = np.flatnonzero(arrays['group'] == group)
        if len(rows) != family['kept']:
            raise ValueError(f'Dataset rows differ from the family receipt: {file}')
        hint_file = file.parent/'public/hint.json'
        check_digest(hint_file, family['public_hint_sha256'])
        hint = EndpointHint.from_estimate(read_json(hint_file))
        initial = arrays['initial_q'][rows[0]]
        reference = (np.broadcast_to(initial, (24, 17)) if hint is None
                     else _joint_pair_control(initial, hint.goal, 24))
        reconstructed = reference + (labels[rows] @ codec.N.T).reshape(-1, 24, 17)
        maximum_reconstruction = max(maximum_reconstruction, float(np.max(abs(reconstructed-controls[rows]))))
        maximum_boundary = max(maximum_boundary,
                               float(np.max(abs(controls[rows, :3]-arrays['initial_q'][rows, None]))),
                               float(np.max(abs(controls[rows, -3:]-controls[rows, -1:]))))
    if max(maximum_reconstruction, maximum_boundary) > 1e-10:
        raise ValueError('Dataset labels violate the shared reference or stationary spline boundaries')
    values = labels[train]
    std = values.std(axis=0)
    return dict(free_dimension=323, train_residual_rank=int(np.linalg.matrix_rank(values-values.mean(axis=0))),
                train_coordinate_std=std.tolist(), scaler_floor=1e-8,
                maximum_reconstruction_rad=maximum_reconstruction, maximum_boundary_control_error_rad=maximum_boundary)


def _anchor_load_coverage(families, threshold):
    certificates = [family['modes'][0]['validation'] for _, family in families]
    ratios = np.array([[row['max_reference_velocity_ratio'], row['max_reference_acceleration_ratio'],
                        row['max_nominal_torque_ratio'] / .8] for row in certificates])
    recorded = np.array([family['dynamic_ratio'] for _, family in families])
    np.testing.assert_allclose(ratios.max(axis=1), recorded, atol=1e-12, rtol=0.)
    requested = np.array([family['slot']['active'] for _, family in families], dtype=bool)
    coverage = {}
    for index, channel in enumerate(('velocity', 'acceleration', 'torque')):
        values = ratios[:, index]
        coverage[channel] = dict(p05_median_p95_max=np.percentile(values, [5, 50, 95, 100]).tolist(),
                                 anchors_reaching_threshold=int(np.count_nonzero(values >= threshold)),
                                 scheduled_active_anchors_reaching_threshold=int(np.count_nonzero(requested & (values >= threshold))))
    return dict(anchors=len(families), scheduled_active_anchors=int(requested.sum()), threshold=threshold,
                torque_reference_nominal_fraction=.8, channels=coverage)


def _verify_dataset_audit_inputs(output, manifest, contract):
    frozen = output/'protocol.json'
    if read_json(frozen)['immutable_inputs'] != contract:
        raise ValueError('Dataset audit inputs changed after protocol freeze')
    expected = dict(contract, protocol_sha256=digest(frozen))
    if manifest['contract'] != expected:
        raise ValueError('Dataset audit differs from the sealed generation contract')
    check_digest(output/'quality_audit.json', manifest['quality_audit_sha256'])
    for record in manifest['failed_family_receipts']:
        check_digest(record['path'], record['sha256'])
        family = read_json(record['path'])
        if family['kept'] != 0 or family['contract'] != expected:
            raise ValueError('Failed family receipt differs from the sealed generation contract')
    return expected


def _native_audit_record(output, file, family_id, index, seed, profile, contract):
    receipt = output/'native_audit_records'/f'{family_id}_{index:02d}.json'
    family = read_json(file)
    if family['slot']['id'] != family_id or family['contract'] != contract:
        raise ValueError('Native audit family differs from the frozen generation contract')
    problem = file.parent/'public/problem.json'
    robot, snapshot, task, _ = load_problem(problem)
    control = _load_arrays(file.parent/'offline/learning_views.npz')['control'][index]
    candidate = Candidate(control, task.duration, seed)
    legacy = dict(family=family_id, family_sha256=digest(file), index=index, seed=seed)
    identity = dict(legacy, profile_sha256=contract['profile_sha256'],
                    validator_sha256=contract['source_sha256']['../validation.py'],
                    public_problem_sha256=family['public_problem_sha256'],
                    public_initial_sha256=family['public_initial_sha256'],
                    learning_views_sha256=family['dataset_sha256'],
                    input_hash=input_identity(candidate, snapshot, task), candidate_hash=candidate.identity)
    if receipt.is_file():
        audited = read_json(receipt)
        # Older receipts bind the original frozen contract through family_sha256.
        # Keep their bytes intact; recompute the candidate/state/task identity.
        if audited['identity'] not in (identity, legacy):
            raise ValueError(f'Native audit request differs after restart: {receipt}')
        certificate = audited['certificate']
    else:
        codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
        prop = Propagator(DifferentiableTree(robot), snapshot)
        certificate = validate(candidate, snapshot, task, prop, codec, Geometry(robot), profile)
        audited = dict(identity=identity, certificate=certificate)
    if (certificate.get('input_unchanged') is not True or certificate.get('input_hash') != identity['input_hash']
            or (certificate.get('status') in ('PLAN_VALID', 'REJECTED')
                and certificate.get('output_candidate_hash') != candidate.identity)):
        raise ValueError(f'Native audit certificate differs from its public candidate inputs: {receipt}')
    if not receipt.is_file():
        _write_frozen(receipt, audited)
    return receipt, audited


def audit_dataset(work):
    torch.set_num_threads(1)
    output, config, profile, _, contract, _ = _inputs(work)
    manifest, labels = _dataset_files(output)
    contract = _verify_dataset_audit_inputs(output, manifest, contract)
    for shard in manifest['chunks']:
        if shard['dataset_sha256'] is not None:
            check_digest(Path(manifest['shard_root'])/shard['path'], shard['dataset_sha256'])
    families = []
    for record in manifest['family_receipts']:
        file = Path(record['path'])
        check_digest(file, record['sha256'])
        family = read_json(file)
        if family['contract'] != contract:
            raise ValueError('Admitted family differs from the frozen generation contract')
        check_digest(file.parent/'public/problem.json', family['public_problem_sha256'])
        check_digest(file.parent/'public/initial_state.npz', family['public_initial_sha256'])
        check_digest(file.parent/'offline/learning_views.npz', family['dataset_sha256'])
        families.append((file, family))
    arrays = _load_arrays(labels)
    train = np.flatnonzero(arrays['is_train'])
    val = np.flatnonzero(~arrays['is_train'])
    if set(arrays['group'][train]) & set(arrays['group'][val]):
        raise ValueError('Independent normalization audit detected a train/val task collision')
    for split, rows in [('TRAIN', train), ('VAL', val)]:
        expected_samples = sum(family['kept'] for _, family in families if family['slot']['split'] == split)
        if expected_samples != len(rows):
            raise ValueError(f'Missing labels or split identity for {split}')
    z = arrays['z'][train]
    residuals = _audit_residual_labels(arrays, families)
    _, _, _, used, center, scale = _v2_training_views(arrays, train, 'world_and_hint', .30, True, shared_reference=True)
    np.testing.assert_array_equal(used, train)
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('TRAIN-only condition statistics must be finite with positive scales')
    normalizer = output/'normalization.npz'
    _prior_npz(normalizer, train_rows=train, mean=z.mean(axis=0), scale=np.maximum(z.std(axis=0), 1e-8),
               example_condition_mean=center, example_condition_scale=scale)

    eligible, selected = _native_sample(families, config)
    audit_rows = []
    for file, family_id, index, seed in selected:
        receipt, audited = _native_audit_record(output, file, family_id, index, seed, profile, contract)
        audit_rows.append(dict(path=str(receipt), sha256=digest(receipt), status=audited['certificate']['status']))
        work.progress(dict(native_checked=len(audit_rows), native_requested=len(selected)))
    native = output/'native_audit.json'
    statuses = Counter(row['status'] for row in audit_rows)
    atomic_json(native, dict(eligible=eligible, sample_size=len(audit_rows), outcomes=dict(statuses),
                             sampling='deterministic_round_robin_by_task_category_and_motion_mode', records=audit_rows))
    quality = output/'quality_report.json'
    raw = read_json(output/'quality_audit.json')
    duration_counts, edges = np.histogram(arrays['duration'], bins=[4.5, 6., 9., 12., 16.])
    clearances = [family['modes'][0]['validation']['minimum_clearance'] for _,family in families]
    load_ratios = [family['dynamic_ratio'] for _,family in families]
    raw.update(normalization_fit_split='TRAIN', normalization_fit_rows=len(train), normalizer_sha256=digest(normalizer),
               val_rows=len(val), dataset_sha256=digest(labels), native_audit_sha256=digest(native),
               residual_representation=residuals,
               duration_histogram=dict(edges=edges.tolist(), counts=duration_counts.tolist()),
               certified_anchor_clearance_m=np.percentile(clearances, [0,50,100]).tolist(),
               measured_anchor_dynamic_ratio=np.percentile(load_ratios, [0,50,100]).tolist(),
               certified_anchor_load_coverage=_anchor_load_coverage(families, config['active_dynamics_ratio']))
    atomic_json(quality, raw)
    if statuses.get('PLAN_VALID', 0) != len(selected):
        raise ValueError(f'Native audits found screen-vs-strict differences: {dict(statuses)}. Evidence: {native}')
    return done([quality, native, normalizer], f'TRAIN-only 归一化和 {len(selected)} 条原生复核通过，任务族无跨分区泄漏')


def fixed_train_families(manifest, protocol):
    admitted = {}
    for item in manifest['family_receipts']:
        family = read_json(item['path'])
        slot = family['slot']
        if slot['split'] == 'TRAIN':
            admitted[slot['id']] = slot['index']
    planned = protocol['fixed_ablation_families']
    planned_set = set(planned)
    selected = [name for name in planned if name in admitted]
    selected.extend(name for name in sorted(admitted, key=admitted.get) if name not in planned_set)
    if len(selected) < len(planned):
        raise ValueError(f'Only {len(selected)} eligible TRAIN families for a fixed {len(planned)}-family ablation')
    return selected[:len(planned)]


def _probe_shard(folder):
    paths = read_json(folder/'inputs.json')['paths']
    if not (folder/'interruption_checkpoint.json').is_file():
        _family_chunk(paths[:1], folder, 0)
        artifact = folder/'chunk_000.npz'
        owner = psutil.Process()
        _write_frozen(folder/'interruption_checkpoint.json',
                      dict(shard_sha256=digest(artifact), shard_mtime_ns=artifact.stat().st_mtime_ns,
                           requested_exit=91, pid=owner.pid, create_time=owner.create_time(),
                           command=owner.cmdline(), state='COMMITTED_BEFORE_FORCED_EXIT'))
        os._exit(91)
    _family_chunk(paths[:1], folder, 0)
    _family_chunk(paths[1:], folder, 1)
    return 0


def _verify_shard_resume(root, folder, examples):
    _write_frozen(folder/'inputs.json', dict(paths=examples))
    args = [sys.executable, '-m', 'ffgd.v2.spec_dataset', str(folder)]
    checkpoint_file = folder/'interruption_checkpoint.json'
    initial_receipt = folder/'interrupted_process.json'
    if not checkpoint_file.is_file():
        first = subprocess.run(args, cwd=root, capture_output=True)
        _write_frozen(initial_receipt, dict(exit_code=first.returncode, stderr=first.stderr.decode('utf-8', errors='replace')))
    checkpoint = read_json(checkpoint_file)
    initial = read_json(initial_receipt) if initial_receipt.is_file() else dict(exit_code=None)
    if initial['exit_code'] not in (None, 91) or checkpoint['requested_exit'] != 91:
        raise ValueError(f'Unexpected interruption probe exit: {initial_receipt}')
    try:
        owner = psutil.Process(checkpoint['pid'])
        if abs(owner.create_time()-checkpoint['create_time']) < .01 and owner.cmdline() == checkpoint['command']:
            raise ProcessFailure(f'Interrupted shard probe is still running: {checkpoint_file}')
    except psutil.NoSuchProcess:
        pass
    artifact = folder/'chunk_000.npz'
    before = digest(artifact), artifact.stat().st_mtime_ns
    if before != (checkpoint['shard_sha256'], checkpoint['shard_mtime_ns']):
        raise ValueError('The interrupted shard changed before its recovery check')
    resumed = folder/'resumed_process.json'
    if not resumed.is_file():
        second = subprocess.run(args, cwd=root, capture_output=True)
        _write_frozen(resumed, dict(exit_code=second.returncode, stderr=second.stderr.decode('utf-8', errors='replace')))
    if (read_json(resumed)['exit_code'] or before != (digest(artifact), artifact.stat().st_mtime_ns)
            or not (folder/'chunk_001.json').is_file() or not (folder/'chunk_001.npz').is_file()):
        raise ValueError(f'Dataset did not resume with the same committed shard: {resumed}')
    _family_chunk(examples[:1], folder, 0)
    _family_chunk(examples[1:], folder, 1)
    return dict(interrupted_exit=initial['exit_code'], resumed_exit=read_json(resumed)['exit_code'],
                interruption_checkpoint_sha256=digest(checkpoint_file),
                interrupted_exit_observed=initial['exit_code'] is not None,
                unchanged_shard_sha256=before[0], unchanged_shard_mtime_ns=before[1], restored_fixture=str(folder))


def verify_dataset_loader(work):
    output = work.output/'datasets'
    manifest, labels = _dataset_files(output)
    policy = read_json(output/'protocol.json')
    arrays = _load_arrays(labels)
    selected = fixed_train_families(manifest, policy)
    indices = [int(name.rsplit('_', 1)[-1]) for name in selected]
    expected_groups = {int(group) for group in arrays['group'][arrays['is_train']]}
    if len(indices) != 1024 or not set(indices).issubset(expected_groups):
        raise ValueError('The fixed ablation group request is not reproducible from the training dataset')
    chosen = {}
    for record in manifest['family_receipts']:
        file = Path(record['path'])
        family = read_json(file)
        split = family['slot']['split']
        if split in chosen:
            continue
        problem = file.parent/'public/problem.json'
        robot, snapshot, task, _ = load_problem(problem)
        checkpoint = dict(dataset_manifest=manifest, v2_condition_mode='world_and_hint')
        codec, _, _, context = bind_public_prior(robot, snapshot, task, checkpoint)
        group = family['slot']['index'] + (1_000_000 if split == 'VAL' else 0)
        positions = np.flatnonzero(arrays['group'] == group)
        labels_in_batch = arrays['z'][positions]
        controls = codec.decode(labels_in_batch)
        error = float(np.max(abs(controls-arrays['control'][positions])))
        if error > 1e-10 or not context['shared_residual_reference']:
            raise ValueError(f'Training loader does not decode its {split} data through the online reference')
        chosen[split] = dict(problem=str(problem), batch_rows=len(positions), maximum_control_roundtrip_rad=error)
        if len(chosen) == 2:
            break
    folder = output/'loader_checks/shard_resume'
    smoke = read_json(output/'task_family_smoke/manifest.json')
    examples = [row['path'] for row in smoke['families'] if row['kept']][:2]
    if len(examples) != 2:
        raise ValueError('Shard restart test requires two committed physical task families')
    if set(chosen) != {'TRAIN', 'VAL'}:
        raise ValueError('Loader audit requires both TRAIN and VAL batches')
    recovery = _verify_shard_resume(work.root, folder, examples)
    report = output/'loader_test.json'
    _write_frozen(report, dict(dataset_sha256=digest(labels), batches=chosen, fixed_ablation_families=selected,
                               fixed_ablation_group_ids=indices, missing_planned_slots=sorted(set(policy['fixed_ablation_families'])-set(selected)),
                               **recovery))
    return done([report, folder/'chunk_000.json', folder/'chunk_001.json'],
                '加载真实 TRAIN/VAL 批次和固定 1,024 家族，原样恢复已提交 shard')


if __name__ == '__main__':
    raise SystemExit(_probe_shard(Path(sys.argv[1])))
