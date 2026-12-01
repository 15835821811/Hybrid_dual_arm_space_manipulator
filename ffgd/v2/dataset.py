"""Build immutable, partitioned world-task families for residual diffusion."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from ..api import task_codec
from ..architecture_guard import LegacySentinel
from ..data import _prior_npz
from ..geometry import Geometry
from ..orchestration import atomic_json
from ..physics import DifferentiableTree
from ..problem_io import load_problem
from ..propagation import Propagator
from ..robot import Robot
from .family_modes import FamilyFactory, MODE_TYPES, ModeGenerator, motion_differences, slot_spec
from .hints import estimate_endpoint
from .history import check_digest, digest, read_json
from .task_condition import EndpointHint, TASK_CONDITION_V2, encode_task, residual_codec


_FACTORY = None
_POOL = None


def _worker_init(config, profile, excluded, hint, folder, contract):
    global _FACTORY, _POOL
    torch.set_num_threads(1)
    _FACTORY = FamilyFactory(config, profile, excluded)
    _POOL = dict(config=config, profile=profile, hint=hint, folder=Path(folder), contract=contract)


def _pose_json(poses):
    return [dict(asdict(pose), position=pose.position.tolist(), rotation=pose.rotation.tolist()) for pose in poses]


def public_problem(slot, anchor):
    task, scene = anchor['task'], anchor['robot'].scene
    return dict(schema='ffgd_public_problem_v1', id=slot['id'], split=slot['split'],
                initial=dict(snapshot_file='initial_state.npz'),
                task=dict(duration=task.duration, terminal_policy=task.terminal_policy, poses=_pose_json(task.poses)),
                scene=dict(boxes=[dict(center=b.center.tolist(), half_size=b.half_size.tolist(), rotation=b.rotation.tolist())
                                  for b in scene.boxes], spheres=[dict(center=s.center.tolist(), radius=s.radius) for s in scene.spheres]))


def _serialize_anchor(output, slot, anchor, attempt_details):
    public, offline = output / 'public', output / 'offline'
    offline.mkdir(parents=True, exist_ok=True)
    problem = public_problem(slot, anchor)
    atomic_json(public / 'problem.json', problem)
    initial = anchor['snapshot']
    _prior_npz(public / 'initial_state.npz', state=initial.state, model_hash=initial.model_hash, mask=initial.mask)
    _prior_npz(offline / 'anchor.npz', control=anchor['control'], start=anchor['start'])
    scene = dict(anchor['scene'], center=anchor['scene']['center'].tolist())
    meta = dict(attempt=attempt_details, validation=anchor['report'], scene=scene, dynamic_ratio=anchor['dynamic_ratio'],
                public_sha256=digest(public / 'problem.json'), state_sha256=digest(public / 'initial_state.npz'),
                anchor_sha256=digest(offline / 'anchor.npz'))
    atomic_json(offline / 'anchor.json', meta)
    return meta


def _restore_anchor(output, receipt):
    public, offline = output / 'public', output / 'offline'
    check_digest(public / 'problem.json', receipt['public_sha256'])
    check_digest(public / 'initial_state.npz', receipt['state_sha256'])
    filename = offline / 'anchor.npz'
    check_digest(filename, receipt['anchor_sha256'])
    robot, snapshot, task, _ = load_problem(public / 'problem.json')
    codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
    with np.load(filename, allow_pickle=False) as arrays:
        controls, start = arrays['control'], arrays['start']
    return dict(robot=robot, snapshot=snapshot, task=task, codec=codec, control=controls, start=start,
                geometry=Geometry(robot), prop=Propagator(DifferentiableTree(robot), snapshot),
                report=receipt['validation'])


def _anchor_for_slot(output, slot, config):
    ledger_file = output / 'offline' / 'task_attempts.json'
    ledger = read_json(ledger_file) if ledger_file.is_file() else []
    anchor_file = output / 'offline' / 'anchor.json'
    if anchor_file.is_file():
        saved = read_json(anchor_file)
        if len(ledger) == saved['attempt']['attempt']:
            ledger.append(saved['attempt'])
            atomic_json(ledger_file, ledger)
        return _restore_anchor(output, saved), saved, ledger
    split_code = 0 if slot['split'] == 'TRAIN' else 1
    for attempt in range(len(ledger), config['max_task_attempts']):
        seed = [config['seed'], split_code, slot['index'], attempt]
        begin = time.perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        anchor, reason = _FACTORY.propose(slot, rng)
        row = dict(attempt=attempt, seed=seed, reason=reason, wall_seconds=time.perf_counter()-begin)
        ledger.append(row)
        if reason is None:
            meta = _serialize_anchor(output, slot, anchor, row)
        atomic_json(ledger_file, ledger)
        if reason is None:
            return anchor, meta, ledger
    return None, None, ledger


def _measure_public_hint(public, parameters):
    receipt = public / 'hint.json'
    task_file, state = public / 'problem.json', public / 'initial_state.npz'
    if receipt.is_file():
        record = read_json(receipt)
        check_digest(task_file, record['problem_sha256'])
        check_digest(state, record['snapshot_sha256'])
    else:
        allowed = (task_file, state)
        guard = LegacySentinel(allowed_data_reads=allowed, call_backend='trace')
        with guard:
            robot, snapshot, task, _ = load_problem(task_file)
            measured = estimate_endpoint(robot, snapshot, task, **parameters)
        report = guard.report()
        record = dict(measured, problem_sha256=digest(task_file), snapshot_sha256=digest(state),
                      data_read_audit=dict(blocked=report['forbidden_calls'], allowed=report['allowed_data_reads'],
                                           reads=report['files_read']))
        atomic_json(receipt, record)
    return EndpointHint.from_estimate(record)


def _same_task_modes(output, slot, anchor, config, profile):
    generator = ModeGenerator(anchor, config, profile)
    controls = [anchor['control']]
    paths = [generator.describe_motion(anchor['control'])]
    rows = [dict(seed=0, mode='world_task_witness', terminal_q17=paths[0]['joints'][-1].tolist(),
                 terminal_base=paths[0]['base'][-1].tolist(), validation=anchor['report'])]
    ledger = []
    for mode_index in range(1, config['maximum_modes']):
        if len(controls) >= config['target_modes'] or (mode_index >= config['target_modes'] and len(controls) >= config['minimum_goal_modes']):
            break
        mode = MODE_TYPES[(mode_index-1) % len(MODE_TYPES)]
        for attempt in range(config['attempts_per_mode']):
            seed = np.random.SeedSequence([config['seed'], int(slot['split'] == 'VAL'), slot['index'], mode_index, attempt])
            serial = int(seed.generate_state(1)[0])
            prefix = output / 'offline' / 'attempts' / f'm{mode_index:02d}_{attempt:02d}'
            receipt, arrays_file = prefix.with_suffix('.json'), prefix.with_suffix('.npz')
            if receipt.is_file():
                record = read_json(receipt)
                if record['reason'] is None:
                    check_digest(arrays_file, record['trajectory_sha256'])
                    with np.load(arrays_file, allow_pickle=False) as data:
                        control, state_path = data['control'], data['qpos']
                    path = generator.describe_motion(control, state_path)
            else:
                control, state_path, record = generator.propose(mode, attempt, serial, np.random.default_rng(seed))
                record['mode_index'] = mode_index
                if record['reason'] is None:
                    path = generator.describe_motion(control, state_path)
                    pairwise = [motion_differences(path, old) for old in paths]
                    record['differences_to_retained_modes'] = pairwise
                    if any(pair['joint_path_max_rad'] < config['minimum_path_difference_rad'] or
                           pair['terminal_joint_max_rad'] < config['minimum_terminal_difference_rad'] for pair in pairwise):
                        record['reason'] = 'NOT_DISTINCT_FROM_RETAINED_MODES'
                    else:
                        arrays_file.parent.mkdir(parents=True, exist_ok=True)
                        _prior_npz(arrays_file, control=control, qpos=state_path)
                        record['trajectory_sha256'] = digest(arrays_file)
                atomic_json(receipt, record)
            ledger.append(dict(record, validation_status=None if record['validation'] is None else record['validation']['status'],
                               receipt=receipt.relative_to(output).as_posix()))
            if record['reason'] is None:
                controls.append(control)
                paths.append(path)
                rows.append(dict(seed=serial, mode=mode, index=mode_index, terminal_q17=path['joints'][-1].tolist(),
                                 terminal_base=path['base'][-1].tolist(), validation=record['validation'],
                                 differences_to_retained_modes=record['differences_to_retained_modes']))
                break
    return np.asarray(controls), rows, ledger


def _views(anchor, controls, hint, slot, config):
    robot, snapshot, task = (anchor[k] for k in ('robot', 'snapshot', 'task'))
    H = anchor['prop'].H.numpy()
    start = anchor['start']
    with_hint = residual_codec(robot, snapshot, task, hint)
    without_hint = residual_codec(robot, snapshot, task, None)
    n = len(controls)
    group = slot['index'] + (1_000_000 if slot['split'] == 'VAL' else 0)
    return dict(z=with_hint.encode(controls), z_nohint=without_hint.encode(controls), control=controls,
                duration=np.full(n, task.duration), group=np.full(n, group, dtype=np.int64),
                initial_state=np.broadcast_to(snapshot.state, (n, len(snapshot.state))),
                initial_q=np.broadcast_to(start, (n, len(start))), is_train=np.full(n, slot['split'] == 'TRAIN'),
                hint_available=np.full(n, hint is not None),
                tokens=encode_task(robot, snapshot, task, H, hint),
                tokens_nohint=encode_task(robot, snapshot, task, H, None),
                tokens_hint_only=encode_task(robot, snapshot, task, H, hint, 'hint_only'))


def generate_family(slot):
    config, profile, hint_config, base, contract = (_POOL[key] for key in ('config', 'profile', 'hint', 'folder', 'contract'))
    output = base / slot['id']
    family_file = output / 'family.json'
    data_file = output / 'offline/learning_views.npz'
    if family_file.is_file():
        receipt = read_json(family_file)
        if receipt['contract'] != contract or receipt['slot'] != slot:
            raise ValueError(f'Family receipt changed: {slot["id"]}')
        if receipt['dataset_sha256'] is not None:
            check_digest(data_file, receipt['dataset_sha256'])
        return str(family_file)
    started = time.perf_counter()
    anchor, meta, task_ledger = _anchor_for_slot(output, slot, config)
    if anchor is None:
        atomic_json(family_file, dict(slot=slot, contract=contract, kept=0, dataset_sha256=None,
                                     task_attempts=task_ledger, mode_attempts=[], reason='NO_CERTIFIED_WITNESS'))
        return str(family_file)
    hint = _measure_public_hint(output / 'public', hint_config)
    controls, modes, ledger = _same_task_modes(output, slot, anchor, config, profile)
    _prior_npz(data_file, **_views(anchor, controls, hint, slot, config))
    public = output / 'public'
    problem = read_json(public / 'problem.json')
    problem.pop('id')
    problem.pop('split')
    uniqueness = hashlib.sha256(json.dumps(problem, sort_keys=True).encode() + anchor['snapshot'].state.tobytes()).hexdigest()
    atomic_json(family_file, dict(slot=slot, contract=contract, kept=len(controls),
                                  retained_difficult=len(controls) < config['minimum_goal_modes'],
                                  world_task_identity=uniqueness, dataset_sha256=digest(data_file),
                                  public_problem_sha256=meta['public_sha256'], public_initial_sha256=meta['state_sha256'],
                                  public_hint_sha256=digest(public / 'hint.json'), public_hint_available=hint is not None,
                                  task_attempts=task_ledger, mode_attempts=ledger, modes=modes,
                                  duration_seconds=anchor['task'].duration, obstacle_metrics=meta['scene'],
                                  dynamic_ratio=meta['dynamic_ratio'], wall_seconds=time.perf_counter()-started))
    return str(family_file)


def _initial_joints(path):
    robot, snapshot, _, _ = load_problem(path)
    data = robot.restore(snapshot)
    return robot.Bplus @ data.qpos[robot.qpos_ids]


def _exclude_holdout(path):
    rows = read_json(path)['problems']
    result = []
    for row in rows:
        task_file = path.parent / row['path']
        check_digest(task_file, row['sha256'])
        snapshot = task_file.parent / read_json(task_file)['initial']['snapshot_file']
        check_digest(snapshot, row['initial_state_sha256'])
        result.append(_initial_joints(task_file))
    return result


def _load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _join(parts):
    if not parts:
        raise ValueError('World-task dataset has no certified families')
    return {key: np.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}


def _family_chunk(files, folder, number):
    receipt = folder / f'chunk_{number:03d}.json'
    arrays_file = receipt.with_suffix('.npz')
    names = [Path(file) for file in files]
    hashes = [digest(file) for file in names]
    if receipt.is_file():
        row = read_json(receipt)
        if row['family_receipts_sha256'] != hashes:
            raise ValueError('Immutable chunk family map changed')
        if row['dataset_sha256'] is not None:
            check_digest(arrays_file, row['dataset_sha256'])
        return row
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    ids = []
    for name in names:
        family = read_json(name)
        ids.append(family['slot']['id'])
        if not family['kept']:
            continue
        path = name.parent / 'offline/learning_views.npz'
        arrays = _load_arrays(path)
        tokens = {key: arrays.pop(key) for key in ('tokens', 'tokens_nohint', 'tokens_hint_only')}
        for key, sequence in tokens.items():
            arrays[key] = np.broadcast_to(sequence, (family['kept'], *sequence.shape))
        parts.append(arrays)
    if parts:
        arrays = _join(parts)
        _prior_npz(arrays_file, **arrays)
        data_hash = digest(arrays_file)
    else:
        data_hash = None
    row = dict(families=ids, family_receipts_sha256=hashes, dataset_sha256=data_hash, path=arrays_file.name,
               retained_modes=sum(len(data['z']) for data in parts))
    atomic_json(receipt, row)
    return row


def _finalize(attempt, work, families, chunks, config, profile, excluded_start, contract):
    rows = [read_json(path) for path in families]
    family_totals = Counter(row['slot']['split'] for row in rows if row['kept'])
    requested = dict(TRAIN=config['train_families'], VAL=config['val_families'])
    mode_stats = Counter(row['kept'] for row in rows)
    stats = dict(schema='ffgd_family_quality_v1', split_certified=dict(family_totals), split_requested=requested,
                 modes_per_family=dict(sorted(mode_stats.items())),
                 task_rejection_counts=dict(Counter(r['reason'] for row in rows for r in row['task_attempts'] if r['reason'])),
                 mode_rejection_counts=dict(Counter(r['reason'] for row in rows for r in row['mode_attempts'] if r['reason'])),
                 profile_coverage=dict(Counter(row['slot']['profile'] for row in rows if row['kept'])),
                 active_dynamics_families=sum(row['kept'] > 0 and row['slot']['active'] for row in rows),
                 nonstraight_families=sum(row['kept'] > 0 and row['slot']['detour'] for row in rows),
                 scene_types=dict(Counter(row['slot']['obstacle'] for row in rows if row['kept'])),
                 public_hints_available=sum(row.get('public_hint_available', False) for row in rows),
                 physical_hint_spec=contract, attempted_task_families=len(rows), retained_difficult=sum(row.get('retained_difficult', False) for row in rows))
    quality = attempt / 'quality_audit.json'
    atomic_json(quality, stats)
    if dict(family_totals) != requested:
        raise ValueError(f'World-task family counts differ from the protocol: {dict(family_totals)}')
    world_ids = [row['world_task_identity'] for row in rows]
    if len(set(world_ids)) != len(rows):
        raise ValueError('Repeated public task physics across family splits')
    arrays = _join([_load_arrays(work / 'chunks' / chunk['path']) for chunk in chunks if chunk['dataset_sha256'] is not None])
    train = arrays['is_train']
    groups = arrays['group']
    if set(groups[train]) & set(groups[~train]):
        raise ValueError('World-task family split leak')
    _, representative = np.unique(groups, return_index=True)
    q = arrays['initial_q'][representative]
    is_train = train[representative]
    nearest_val = cKDTree(q[is_train]).query(q[~is_train], p=np.inf)[0]
    nearest_holdout = cKDTree(excluded_start).query(q, p=np.inf)[0]
    minimum = config['minimum_initial_separation_rad']
    if min(nearest_val.min(), nearest_holdout.min()) < minimum:
        raise ValueError('Initial-state audit found a cross-partition near-duplicate')
    pairs = [pair for row in rows for mode in row['modes'] for pair in mode.get('differences_to_retained_modes', [])]
    diversity = {key: dict(minimum=float(np.min(numbers)), median=float(np.median(numbers)),
                           maximum=float(np.max(numbers)))
                 for key in pairs[0] for numbers in [[item[key] for item in pairs]]} if pairs else {}
    stats.update(minimum_train_val_initial_separation_rad=float(nearest_val.min()),
                 minimum_heldout_initial_separation_rad=float(nearest_holdout.min()),
                 duration_seconds=[float(arrays['duration'].min()), float(arrays['duration'].max())],
                 measured_pairwise_modes=len(pairs), diversity=diversity,
                 all_modes_independently_valid=all(mode['validation']['status'] == 'PLAN_VALID' and mode['validation']['input_unchanged']
                                                   for row in rows for mode in row['modes']))
    if not stats['all_modes_independently_valid']:
        raise ValueError('One or more training trajectory modes lack a strict native certificate')
    atomic_json(quality, stats)
    dataset = attempt / 'dataset'
    dataset.mkdir(parents=True, exist_ok=True)
    for key in ('tokens', 'tokens_nohint', 'tokens_hint_only'):
        arrays['padding' + key[len('tokens'):]] = np.zeros(arrays[key].shape[:2], dtype=bool)
    data_file = dataset / 'prior.npz'
    _prior_npz(data_file, **arrays)
    model = Robot()
    manifest = dataset / 'dataset_manifest.json'
    atomic_json(manifest, dict(schema='ffgd_v2_family_dataset_v1', source_kind='FF_MODEL_PRIOR', passed=True,
                               accepted=len(train), model_hash=model.model_hash, robot_physical_hash=model.physical_hash,
                               profile=profile, contract=contract, dataset_path=str(dataset), data_hash=digest(data_file),
                               train=dict(samples=int(train.sum()), families=family_totals['TRAIN']),
                               val=dict(samples=int((~train).sum()), families=family_totals['VAL']),
                               boundary_origin='initial_position', terminal_policy='zero_derivatives', parameter_basis='interior_cosine',
                               free_coordinate_schema='physical_position_v1', condition_schema=TASK_CONDITION_V2,
                               hint_policy='public_endpoints_v1', hint_parameters=contract['hint_parameters'],
                               control_points=24, free_dim=323, partition=[306, 17],
                               chunks=chunks, family_receipts=[dict(path=str(Path(p)), sha256=digest(p)) for p in families],
                               quality_audit_sha256=digest(quality), validation_scope='INDEPENDENT_NATIVE_REFINED',
                               execution_verified=False))
    return quality, manifest, data_file


def generate_dataset(root, output, campaign, progress, *, expand_from=None, state_file=None):
    config_file = root / 'configs/ffgd/v2/families.json'
    config = read_json(config_file)
    if config['schema'] != 'ffgd_v2_world_families_v1':
        raise ValueError('Unsupported world-task family schema')
    campaign_state = read_json(state_file or output.parent.parent / 'campaign_state.json')
    s1 = campaign_state['stages']['S1']
    evidence = {Path(asset['path']).name: Path(asset['path']) for asset in s1['outputs']}
    sizing, hint16 = evidence['s2_pilot_sizing.json'], evidence['holdout_manifest.json']
    locked = read_json(sizing)
    expected = locked['conditional_scale'] if expand_from is not None else locked['locked_initial']
    if expand_from is not None:
        config = dict(config, train_families=expected['train'], val_families=expected['val'])
    elif expected['train'] != config['train_families'] or expected['val'] != config['val_families']:
        raise ValueError('Stage S2 differs from the measured pilot size')
    test24 = root / campaign['history']['test24'] / 'frozen_v1/holdout_manifest.json'
    excluded = np.asarray(_exclude_holdout(test24) + _exclude_holdout(hint16))
    profile_file = root / config['profile']
    hint_file = root / config['hint_protocol']
    profile, hint = read_json(profile_file), read_json(hint_file)['hint']
    source_files = ('dataset.py', 'family_modes.py', 'family_geometry.py', 'hints.py', 'task_condition.py')
    contract = dict(schema=config['schema'], config_sha256=digest(config_file), sizing_sha256=digest(sizing),
                    target_family_counts={'TRAIN':config['train_families'], 'VAL':config['val_families']},
                    hint16_sha256=digest(hint16), test24_sha256=digest(test24), profile_sha256=digest(profile_file),
                    hint_parameters_sha256=digest(hint_file), hint_parameters=hint,
                    source_sha256={name: digest(Path(__file__).parent/name) for name in source_files})
    reused = {}
    if expand_from is not None:
        pilot = read_json(expand_from)
        for name in ('family_modes.py','family_geometry.py','hints.py','task_condition.py'):
            if pilot['contract']['source_sha256'][name] != contract['source_sha256'][name]:
                raise ValueError(f'Expanded generation changed the task or physics contract: {name}')
        contract['parent_pilot_manifest_sha256'] = digest(expand_from)
        for family in pilot['family_receipts']:
            file = Path(family['path'])
            check_digest(file, family['sha256'])
            record = read_json(file)
            check_digest(file.parent/'offline/learning_views.npz',record['dataset_sha256'])
            reused[record['slot']['id']] = family['path']
    work = output.parent / 'work'
    identity = work / 'inputs.json'
    if identity.is_file() and read_json(identity) != contract:
        raise ValueError('Dataset configuration changed. Keep the existing immutable family receipts.')
    atomic_json(identity, contract)
    chunk_size = config['chunk_families']
    tasks = [slot_spec(index, split, config) for split, count in [('TRAIN', config['train_families']), ('VAL', config['val_families'])]
             for index in range(count)]
    workers = locked['proposed_worker_count']
    arguments = (config, profile, excluded, hint, str(work / 'families'), contract)
    chunks = []
    all_files = []
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=_worker_init,
                             initargs=arguments) as pool:
        for start in range(0, len(tasks), chunk_size):
            incoming = tasks[start:start+chunk_size]
            new_tasks = [task for task in incoming if task['id'] not in reused]
            generated = iter(pool.map(generate_family,new_tasks,chunksize=1))
            chunk = [reused[task['id']] if task['id'] in reused else next(generated) for task in incoming]
            all_files.extend(chunk)
            chunks.append(_family_chunk(chunk, work / 'chunks', len(chunks)))
            progress(dict(operation='EXPAND_WORLD_TASK_FAMILIES' if reused else 'GENERATE_WORLD_TASK_FAMILIES',
                          processed=len(all_files), requested=len(tasks), reused_families=len(reused),
                          chunk_count=len(chunks), workers=workers, retained_modes=sum(row['retained_modes'] for row in chunks),
                          elapsed_seconds=time.perf_counter()-begin))
    quality, manifest, dataset = _finalize(output, work, all_files, chunks, config, profile, excluded, contract)
    receipt = output/'generation_throughput.json'
    atomic_json(receipt, dict(observed_wall_seconds=time.perf_counter()-begin, workers=workers,
                              retained_families=len(tasks), reused_families=len(reused), retained_modes=sum(row['retained_modes'] for row in chunks)))
    return dict(status='PASSED', outputs=[quality, manifest, dataset, receipt], budget=dict(families=len(tasks), workers=workers),
                summary='独立世界系任务族、训练与验证分离、公开提示和有效多模态轨迹通过质量审计')
