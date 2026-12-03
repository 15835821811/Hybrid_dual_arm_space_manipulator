"""Pareto filtering and dimensionless ranking after independent plan validation."""
import numpy as np

from ..validation import selection_score


NAMES = ('peak_torque', 'rms_torque', 'acceleration', 'clearance_reserve', 'base_excursion', 'pose_error')
WEIGHTS = (.22, .18, .25, .14, .16, .05)
SEPARATE_NAMES = (*NAMES[:3], 'self_clearance_reserve', 'external_clearance_reserve', *NAMES[4:])
SEPARATE_WEIGHTS = (*WEIGHTS[:3], .07, .07, *WEIGHTS[4:])


def dimensions(report, task, *, split_clearance=False):
    if report['status'] != 'PLAN_VALID':
        raise ValueError('Motion quality ranks only independently valid candidates')
    quality = report['motion_quality']
    pose = selection_score(report, task) - report['max_nominal_torque_ratio']
    if split_clearance:
        gaps = (quality['minimum_self_clearance_m'], quality['minimum_external_clearance_m'])
    else:
        gaps = (quality['minimum_clearance_m'],)
    clearance = [0. if gap is None else 1.-np.clip(gap/.015, 0., 1.) for gap in gaps]
    return np.array([
        quality['peak_torque_ratio']/.8,
        quality['rms_torque_ratio']/.8,
        quality['normalized_acceleration_integral'],
        *clearance,
        .5*(quality['maximum_base_translation_m']/.10+quality['maximum_base_rotation_rad']/np.deg2rad(12.)),
        pose,
    ])


def rank(records, task, *, split_clearance=False):
    accepted = [row for row in records if row['status'] == 'PLAN_VALID']
    if not accepted:
        return dict(selected_index=None, v1_selected_index=None, pareto_indices=[], quality_ranking=[])
    names, weights = (SEPARATE_NAMES, SEPARATE_WEIGHTS) if split_clearance else (NAMES, WEIGHTS)
    values = np.vstack([dimensions(row['validation'], task, split_clearance=split_clearance) for row in accepted])
    dominate = (values[:, None] <= values[None, :]).all(axis=-1) & (values[:, None] < values[None, :]).any(axis=-1)
    pareto = ~dominate.any(axis=0)
    scores = values @ weights
    choices = [dict(index=row['index'], nondominated=bool(pareto[i]), score=float(scores[i]),
                    dimensionless=dict(zip(names, values[i].tolist()))) for i, row in enumerate(accepted)]
    choices.sort(key=lambda row: (not row['nondominated'], row['score'], row['index']))
    v1 = min(accepted, key=lambda row: (selection_score(row['validation'], task), row['index']))
    return dict(selected_index=choices[0]['index'], v1_selected_index=v1['index'],
                pareto_indices=[row['index'] for row in choices if row['nondominated']], quality_ranking=choices,
                quality_weights=dict(zip(names, weights)))
