"""Checkpoint/scaler-only inference IO. Never reads training trajectories."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .model import ConditionalDenoiser


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def duration_scale_factor(duration, scaling):
    time=np.asarray(duration,dtype=float)
    if not np.isfinite(time).all() or np.any(time<=0):raise ValueError('INVALID_FREE_COORDINATE_DURATION')
    factor=(np.minimum(time,scaling['maximum_seconds'])/scaling['reference_seconds'])**scaling['exponent']
    if not np.isfinite(factor).all() or np.any(factor<=0):raise ValueError('INVALID_FREE_COORDINATE_FACTOR')
    return factor


def bind_free_coordinates(checkpoint,duration):
    """Convert learned free-coordinate units to physical spline coordinates.

    Checkpoints can carry a TRAIN-fitted power factor or the legacy
    T_seconds**2 factor. Both operate inside the same codec nullspace.
    Checkpoint arrays are never mutated; repeated binding at the same T is safe.
    """
    if not np.isfinite(duration) or duration<=0:raise ValueError('INVALID_FREE_COORDINATE_DURATION')
    schema=checkpoint['dataset_manifest'].get('free_coordinate_schema','physical_position_v1')
    scaling=checkpoint.get('duration_scaling')
    if schema=='physical_position_v1' and scaling is None:return checkpoint
    if '_bound_free_duration' in checkpoint:
        if checkpoint['_bound_free_duration']!=duration:raise ValueError('FREE_COORDINATES_ALREADY_BOUND_TO_OTHER_DURATION')
        return checkpoint
    if schema=='physical_position_v1':factor=float(duration_scale_factor(duration,scaling))
    elif schema=='duration_squared_v1' and scaling is None:factor=float(duration)*float(duration)
    else:raise ValueError('UNSUPPORTED_FREE_COORDINATE_SCHEMA')
    if not np.isfinite(factor) or factor<=0:raise ValueError('INVALID_FREE_COORDINATE_FACTOR')
    return dict(checkpoint,mean=np.asarray(checkpoint['mean'])*factor,
                scale=np.asarray(checkpoint['scale'])*factor,_bound_free_duration=float(duration),_free_coordinate_factor=factor)


def load_model(path,device='cpu'):
    path=Path(path);identity=json.loads(path.with_suffix('.identity.json').read_text())
    if file_hash(path)!=identity['sha256']:raise ValueError('CHECKPOINT_HASH_MISMATCH')
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    model=ConditionalDenoiser(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['ema']);model.eval()
    return model,checkpoint,identity


def normalize_condition(tokens,padding,checkpoint,device):
    tokens=np.asarray(tokens)
    mean,scale=checkpoint['condition_mean'],checkpoint['condition_scale']
    if np.ndim(mean)==2:
        kinds=tokens[...,:len(mean)].argmax(axis=-1)
        mean,scale=mean[kinds],scale[kinds]
    x=(tokens-mean)/scale
    x=np.where(np.asarray(padding)[...,None],0.,x)
    return dict(tokens=torch.tensor(x,device=device,dtype=torch.float32),padding_mask=torch.tensor(padding,device=device,dtype=torch.bool))
