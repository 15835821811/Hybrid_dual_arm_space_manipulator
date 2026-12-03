"""Real v-prediction training with TRAIN-only scalers and atomic resumable state."""
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from .model import ConditionalDenoiser
from .model_io import duration_scale_factor,file_hash,load_model,normalize_condition
from .orchestration import atomic_json,check_budget,source_hash,ORCH,read_state


CHECKPOINT_PUBLICATION_VERSION = 2


def recover_checkpoint(path):
    """Finish only a prepared checkpoint publication whose bytes match its hash."""
    path = Path(path)
    pending = path.with_suffix('.pending.json')
    if not pending.is_file():
        return
    identity = json.loads(pending.read_text(encoding='utf-8'))
    temporary = path.with_suffix('.tmp')
    if not path.is_file() or file_hash(path) != identity['sha256']:
        if not temporary.is_file() or file_hash(temporary) != identity['sha256']:
            raise ValueError(f'PREPARED_CHECKPOINT_BYTES_MISSING_OR_CHANGED: {path}')
        os.replace(temporary, path)
    identity_file = path.with_suffix('.identity.json')
    if not identity_file.is_file() or json.loads(identity_file.read_text(encoding='utf-8')) != identity:
        atomic_json(identity_file, identity)
    pending.unlink()


def save_checkpoint(path,payload):
    path = Path(path)
    recover_checkpoint(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    identity = dict(sha256=file_hash(temporary), update=payload['update'], dataset_hash=payload['dataset_hash'])
    # This receipt survives a hard exit between either atomic rename. An
    # unfinished temporary file without the receipt never replaces a checkpoint.
    atomic_json(path.with_suffix('.pending.json'), identity)
    recover_checkpoint(path)


def fit_duration_scaling(duration, labels):
    """Fit a bounded power law of motion amplitude from TRAIN labels."""
    duration=np.asarray(duration,dtype=float)
    if not np.isfinite(duration).all() or np.any(duration<=0):raise ValueError('INVALID_TRAINING_DURATION')
    log_time=np.log(duration)
    centered=log_time-log_time.mean()
    log_amplitude=np.log(np.maximum(np.sqrt(np.mean(labels**2,axis=1)),1e-12))
    exponent=float(np.clip((centered@log_amplitude)/max(float(centered@centered),1e-12),0.,2.))
    return dict(exponent=exponent,reference_seconds=float(np.exp(log_time.mean())),maximum_seconds=float(duration.max()))


def _v2_training_views(arrays, train, mode, dropout, role_normalization, *, shared_reference=False):
    from .v2.task_condition import CONDITION_MODES, HINT_MASK_COLUMN
    if (mode not in CONDITION_MODES or not 0. <= dropout < 1.
            or (mode != 'world_and_hint' and dropout != 0.)):
        raise ValueError('Invalid V2 training condition or hint dropout')
    available = arrays['hint_available'] & (mode != 'world_only')
    primary = dict(z=arrays['z'] if mode != 'world_only' else arrays['z_nohint'])
    if mode == 'hint_only':
        primary.update(tokens=arrays['tokens_hint_only'], padding=arrays['padding_hint_only'])
        alternate = primary['tokens'].copy()
        alternate[..., 9:HINT_MASK_COLUMN+1] *= (alternate[..., 6:7] != 1.)
        alternate_padding = primary['padding']
    else:
        suffix = '_nohint' if mode == 'world_only' else ''
        primary.update(tokens=arrays['tokens'+suffix], padding=arrays['padding'+suffix])
        alternate, alternate_padding = arrays['tokens_nohint'], arrays['padding_nohint']
    secondary = dict(z=arrays['z_nohint'], tokens=alternate, padding=alternate_padding)
    on_train = train[available[train]]
    fit_on = train if shared_reference or not len(on_train) else on_train
    primary_rows = primary['tokens'][train][~primary['padding'][train]]
    alternate_rows = alternate[train][~alternate_padding[train]]
    weights = np.r_[np.full(len(primary_rows), 1-dropout), np.full(len(alternate_rows), dropout)]
    rows = np.vstack((primary_rows, alternate_rows))
    center = np.average(rows, axis=0, weights=weights)
    scale = np.maximum(np.average((rows-center)**2, axis=0, weights=weights)**.5, .1)
    if role_normalization:
        kinds = rows[:, :9].argmax(axis=1)
        centers, scales = np.repeat(center[None], 9, axis=0), np.repeat(scale[None], 9, axis=0)
        for role in range(9):
            chosen = (kinds == role) & (weights > 0.)
            if chosen.any():
                centers[role] = np.average(rows[chosen], axis=0, weights=weights[chosen])
                variance = np.average((rows[chosen]-centers[role])**2, axis=0, weights=weights[chosen])
                scales[role] = np.maximum(variance**.5, .01)
        centers[:, :9], scales[:, :9] = 0., 1.
        centers[6, HINT_MASK_COLUMN], scales[6, HINT_MASK_COLUMN] = 0., 1.
        center, scale = centers, scales
    return primary, secondary, available, fit_on, center, scale


def train(path,config,resume=None):
    path = Path(path)
    for checkpoint_file in (path/'best.pt', path/'last.pt', path/'interrupted.pt'):
        recover_checkpoint(checkpoint_file)
    if resume:
        recover_checkpoint(resume)
    cpu_threads=config.get('cpu_threads',1)
    if type(cpu_threads) is not int or not 1<=cpu_threads<=min(8,os.cpu_count() or 1):
        raise ValueError('INVALID_TRAINING_CPU_THREADS')
    torch.set_num_threads(cpu_threads)
    if not torch.cuda.is_available() and config['device']=='cuda':raise RuntimeError('CUDA_REQUIRED_BY_TRAINING_CONFIG')
    device=torch.device(config['device']);seed=config['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(seed)
        free,total=torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(.75,.8*free/total))
    directory=Path(config['dataset']);manifest=json.loads((directory/'dataset_manifest.json').read_text(encoding='utf-8'))
    if manifest['data_hash']!=file_hash(directory/'prior.npz'):raise ValueError('DATASET_HASH_MISMATCH')
    if manifest['accepted']<config['minimum_dataset_size']:raise ValueError('INSUFFICIENT_DECLARED_DATASET')
    if manifest['source_kind']!='FF_MODEL_PRIOR' and config.get('scope')!='SOFTWARE_TEST':raise ValueError('UNSUPPORTED_TRAINING_DATA_CLASS')
    from .robot import Robot
    robot=Robot()
    if robot.model_hash!=manifest['model_hash']:raise ValueError('TRAINING_ROBOT_MODEL_MISMATCH')
    with np.load(directory/'prior.npz') as data:arrays={k:data[k] for k in data.files}
    trainids=np.flatnonzero(arrays['is_train']);valids=np.flatnonzero(~arrays['is_train'])
    if config.get('debug_train_subset'):trainids=trainids[:config['debug_train_subset']]
    if len(trainids)==0 or len(valids)==0:raise ValueError('MISSING_TRAIN_OR_VAL')
    if set(arrays['group'][trainids]) & set(arrays['group'][valids]):raise ValueError('FAMILY_SPLIT_LEAK')
    from .v2.task_condition import TASK_CONDITION_HYBRID, TASK_CONDITION_SCHEMAS
    v2_mode = config.get('v2_condition_mode')
    schema = manifest.get('condition_schema')
    v2 = schema in TASK_CONDITION_SCHEMAS
    track_blocks = schema == TASK_CONDITION_HYBRID
    if v2 != (v2_mode is not None):
        raise ValueError('World-task residual data requires an explicit V2 training view')
    z=arrays['z'];duration_scaling=None
    fit_train = trainids
    v2_dropout = config.get('v2_hint_dropout', 0.)
    if v2:
        primary, secondary, hint_available, fit_train, cm, cs = _v2_training_views(
            arrays, trainids, v2_mode, v2_dropout, config.get('v2_role_normalization', False),
            shared_reference=schema == TASK_CONDITION_HYBRID)
        z = primary['z']
        none = secondary['z']
        if schema == TASK_CONDITION_HYBRID and not np.array_equal(z, none):
            raise ValueError('Task condition ablations must share residual labels')
    if config.get('scale_free_coordinates_by_duration',False):
        if manifest.get('free_coordinate_schema','physical_position_v1')!='physical_position_v1':
            raise ValueError('DURATION_SCALING_REQUIRES_PHYSICAL_LABELS')
        durations=arrays['duration']
        duration_scaling=fit_duration_scaling(durations[trainids],z[trainids])
        factor=duration_scale_factor(durations,duration_scaling)[:,None]
        z=z/factor
        if v2:
            none = none/factor
    mean=z[fit_train].mean(0);scale=np.maximum(z[fit_train].std(0),1e-8)
    if not v2:
        train_tokens=arrays['tokens'][trainids][~arrays['padding'][trainids]]
        cm=train_tokens.mean(0);cs=np.maximum(train_tokens.std(0),.1)
    checkpoint_manifest = ({key: value for key, value in manifest.items()
                            if key not in ('family_receipts','failed_family_receipts','chunks','dataset_path')}
                           if v2 else manifest)
    provenance=dict(mean=mean,scale=scale,condition_mean=cm,condition_scale=cs,
                    dataset_hash=manifest['data_hash'],dataset_manifest=checkpoint_manifest,normalizer_split='TRAIN',
                    model_config=config['model'],training_config=config,source_hash=source_hash(),robot_physical_hash=robot.physical_hash)
    if duration_scaling is not None:provenance['duration_scaling']=duration_scaling
    hint_rng = None
    if v2:
        mean_without_hint = none[trainids].mean(0)
        scale_without_hint = np.maximum(none[trainids].std(0), 1e-8)
        provenance.update(v2_condition_mode=v2_mode, v2_hint_dropout=v2_dropout,
                          mean_without_hint=mean_without_hint, scale_without_hint=scale_without_hint)
        hint_rng = torch.Generator(device=device).manual_seed(seed+31001)
    model=ConditionalDenoiser(**config['model']).to(device);ema=copy.deepcopy(model).eval()
    for parameter in ema.parameters():parameter.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    start_update=0;best=float('inf');saved_best=None
    if resume:
        _,saved,identity=load_model(resume,device)
        if saved['dataset_hash']!=manifest['data_hash'] or saved['training_config']!=config:raise ValueError('RESUME_IDENTITY_MISMATCH')
        model.load_state_dict(saved['model']);ema.load_state_dict(saved['ema']);optimizer.load_state_dict(saved['optimizer'])
        start_update=saved['update'];best=saved['best_val'];torch.set_rng_state(saved['torch_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        for key in ('mean','scale','condition_mean','condition_scale'):np.testing.assert_array_equal(provenance[key],saved[key])
        if v2:
            hint_rng.set_state(saved['hint_rng'].cpu())
            for key in ('mean_without_hint', 'scale_without_hint'):
                np.testing.assert_array_equal(provenance[key], saved[key])
        best_file=path/'best.pt'
        best_identity=best_file.with_suffix('.identity.json')
        if best_file.is_file() and best_identity.is_file():
            recorded=json.loads(best_identity.read_text(encoding='utf-8'))
            if file_hash(best_file)==recorded['sha256']:
                candidate_best=torch.load(best_file,map_location='cpu',weights_only=False)
                if candidate_best['dataset_hash']!=manifest['data_hash'] or candidate_best['training_config']!=config:
                    raise ValueError('BEST_CHECKPOINT_IDENTITY_MISMATCH')
                saved_best=candidate_best['best_val']
                best=min(best,saved_best)
    x=torch.tensor((z-mean)/scale,device=device,dtype=torch.float32)
    view = primary if v2 else arrays
    condition=normalize_condition(view['tokens'],view['padding'],provenance,device)
    if v2:
        x_without_hint = torch.tensor((none-mean_without_hint)/scale_without_hint, device=device, dtype=torch.float32)
        condition_without_hint = normalize_condition(secondary['tokens'], secondary['padding'], provenance, device)
        hint_available = torch.as_tensor(hint_available, device=device)
    alpha=torch.cumprod(1-torch.linspace(.0001,.02,1000,device=device),0)
    train_index=torch.tensor(trainids,device=device)
    family_weights = None
    if v2 and config.get('v2_family_uniform', False):
        _, inverse, counts = np.unique(arrays['group'][trainids], return_inverse=True, return_counts=True)
        family_weights = torch.as_tensor(1. / counts[inverse], device=device, dtype=torch.float32)
    terminal_weight = config.get('v2_terminal_loss_weight', 1.)
    if track_blocks and terminal_weight != 1.:
        raise ValueError('Task-consistent ablations require uniform v-prediction loss weights')
    coordinate_weights = None
    if v2 and terminal_weight != 1.:
        coordinate_weights = torch.ones(x.shape[1], dtype=torch.float32, device=device)
        coordinate_weights[-17:] = terminal_weight
        coordinate_weights /= coordinate_weights.mean()
    valgen=torch.Generator(device=device).manual_seed(seed+9000)
    valnoise=torch.randn((len(valids),x.shape[1]),generator=valgen,device=device)
    valt=torch.randint(0,1000,(len(valids),),generator=valgen,device=device)
    val_visibility = torch.rand(len(valids), generator=valgen, device=device) >= v2_dropout if v2 else None
    def objective(net,ids,t,noise,visibility=None):
        clean=x[ids]
        tokens, padding = condition['tokens'][ids], condition['padding_mask'][ids]
        if v2:
            visible = hint_available[ids] & visibility
            clean = torch.where(visible[:, None], clean, x_without_hint[ids])
            tokens = torch.where(visible[:, None, None], tokens, condition_without_hint['tokens'][ids])
            padding = torch.where(visible[:, None], padding, condition_without_hint['padding_mask'][ids])
        a=alpha[t,None].sqrt();s=(1-alpha[t,None]).sqrt()
        noisy=a*clean+s*noise;target=a*noise-s*clean
        prediction=net(noisy,t,dict(tokens=tokens,padding_mask=padding))
        squares = (prediction-target).square()
        if coordinate_weights is not None:
            squares = squares * coordinate_weights
        return squares.mean(), squares if track_blocks else None
    def validation():
        ema.eval();loss=0.
        block_totals = np.zeros(2)
        with torch.no_grad():
            for i in range(0,len(valids),config['batch_size']):
                ids=torch.tensor(valids[i:i+config['batch_size']],device=device)
                visible = val_visibility[i:i+len(ids)] if v2 else None
                value, blocks = objective(ema,ids,valt[i:i+len(ids)],valnoise[i:i+len(ids)],visible)
                loss+=float(value)*len(ids)
                if track_blocks:
                    block_totals += np.array([float(blocks[:, :-17].mean()), float(blocks[:, -17:].mean())])*len(ids)
        return loss/len(valids), block_totals/len(valids)
    initial_val, _=validation();start=time.perf_counter();last_loss=None;updates=start_update
    atomic_json(path/'training_config.json',config)
    atomic_json(path/'coverage.json',dict(train=len(trainids),val=len(valids),free_dim=x.shape[1],minimum_coordinate_std=float(scale.min()),
                covariance_rank=int(np.linalg.matrix_rank(z[trainids]-mean)),normalizer_split='TRAIN',
                family_disjoint=True,debug_only=bool(config.get('debug_train_subset')),initial_val_v_mse=initial_val,duration_scaling=duration_scaling))
    def checkpoint(update):
        payload = dict(**provenance,model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),update=update,
                    best_val=best,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                    numpy_rng=np.random.get_state(),python_rng=random.getstate(),iterator='random_with_replacement_rng_state',
                    robot_model_hash=manifest['model_hash'])
        if hint_rng is not None:
            payload['hint_rng'] = hint_rng.get_state()
        return payload
    if resume and np.isfinite(best) and (saved_best is None or saved_best>best):
        # A legacy save could commit last.pt before its new best.pt. The
        # restored EMA must reproduce that exact fixed-validation loss.
        if not np.isclose(initial_val,best,rtol=1e-12,atol=1e-12):
            raise ValueError('BEST_CHECKPOINT_MISSING_AND_RESUME_IS_NOT_THE_BEST_EMA')
        save_checkpoint(path/'best.pt',checkpoint(start_update))
    try:
        for update in range(start_update+1,config['updates']+1):
            check_budget();model.train()
            if time.perf_counter()-start > config.get('max_wall_seconds', float('inf')):
                raise RuntimeError('TRAINING_WALL_BUDGET_EXHAUSTED')
            if family_weights is None:
                positions = torch.randint(len(train_index), (config['batch_size'],), device=device)
            else:
                positions = torch.multinomial(family_weights, config['batch_size'], replacement=True)
            ids=train_index[positions]
            t=torch.randint(0,1000,(len(ids),),device=device);noise=torch.randn_like(x[ids])
            visible = torch.rand(len(ids), generator=hint_rng, device=device) >= v2_dropout if v2 else None
            optimizer.zero_grad(set_to_none=True);loss, blocks=objective(model,ids,t,noise,visible)
            if not torch.isfinite(loss):raise RuntimeError('NONFINITE_TRAINING_LOSS')
            loss.backward();gradient_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            if not np.isfinite(gradient_norm):raise RuntimeError('NONFINITE_TRAINING_GRADIENT')
            optimizer.step();updates=update;last_loss=float(loss.detach())
            with torch.no_grad():
                for e,p in zip(ema.parameters(),model.parameters()):e.lerp_(p,1-config['ema_decay'])
            if update%config['log_every']==0 or update==1:
                record=dict(update=update,train_v_mse=last_loss,gradient_norm=gradient_norm,wall_seconds=time.perf_counter()-start)
                if track_blocks:
                    record.update(interior_v_mse=float(blocks[:, :-17].detach().mean()),
                                  terminal_v_mse=float(blocks[:, -17:].detach().mean()))
                with (path/'loss.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                print(json.dumps(record),flush=True)
            if update%config['validate_every']==0 or update==config['updates']:
                value, val_blocks=validation();improved=value<best
                if improved:best=value
                record=dict(update=update,val_v_mse=value,best_val_v_mse=best,selection='minimum fixed VAL v-MSE, EMA weights')
                if track_blocks:
                    record.update(interior_v_mse=float(val_blocks[0]), terminal_v_mse=float(val_blocks[1]))
                with (path/'validation.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                payload=checkpoint(update)
                if improved:save_checkpoint(path/'best.pt',payload)
                save_checkpoint(path/'last.pt',payload)
                if config.get('scope')!='SOFTWARE_TEST' and not config.get('campaign_managed'):
                    s=read_state();s['latest_verified_checkpoint']=dict(path=str(path/'last.pt'),sha256=file_hash(path/'last.pt'),update=update)
                    atomic_json(ORCH/'state.json',s)
                print(json.dumps(record),flush=True)
    except Exception:
        save_checkpoint(path/'interrupted.pt',checkpoint(updates));raise
    if resume and start_update==config['updates'] and Path(resume).resolve()!=(path/'last.pt').resolve():
        save_checkpoint(path/'last.pt',checkpoint(start_update))
    return dict(passed=updates==config['updates'],updates=updates,initial_val_v_mse=initial_val,best_val_v_mse=best,
                last_train_v_mse=last_loss,train=len(trainids),val=len(valids),free_dim=x.shape[1],
                checkpoint=str(path/'best.pt'),checkpoint_hash=file_hash(path/'best.pt'),dataset_hash=manifest['data_hash'],
                seconds=time.perf_counter()-start,architecture_status='NOT_RUN',learning_benefit_status='NOT_RUN')
