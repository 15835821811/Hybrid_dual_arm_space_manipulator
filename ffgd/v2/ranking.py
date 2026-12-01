"""Pareto filtering and dimensionless ranking after independent plan validation."""
import numpy as np

from ..validation import selection_score


NAMES = ('peak_torque', 'rms_torque', 'acceleration', 'clearance_reserve', 'base_excursion', 'pose_error')
WEIGHTS = (.22, .18, .25, .14, .16, .05)


def dimensions(report, task):
    if report['status'] != 'PLAN_VALID':
        raise ValueError('Motion quality ranks only independently valid candidates')
    quality = report['motion_quality']
    pose = selection_score(report, task) - report['max_nominal_torque_ratio']
    return np.array([
        quality['peak_torque_ratio']/.8,
        quality['rms_torque_ratio']/.8,
        quality['normalized_acceleration_integral'],
        1.-np.clip(quality['minimum_clearance_m']/.015, 0., 1.),
        .5*(quality['maximum_base_translation_m']/.10+quality['maximum_base_rotation_rad']/np.deg2rad(12.)),
        pose,
    ])


def rank(records, task):
    accepted = [row for row in records if row['status'] == 'PLAN_VALID']
    if not accepted:
        return dict(selected_index=None, v1_selected_index=None, pareto_indices=[], quality_ranking=[])
    values = np.vstack([dimensions(row['validation'], task) for row in accepted])
    dominate = (values[:, None] <= values[None, :]).all(axis=-1) & (values[:, None] < values[None, :]).any(axis=-1)
    pareto = ~dominate.any(axis=0)
    scores = values @ WEIGHTS
    choices = [dict(index=row['index'], nondominated=bool(pareto[i]), score=float(scores[i]),
                    dimensionless=dict(zip(NAMES, values[i].tolist()))) for i, row in enumerate(accepted)]
    choices.sort(key=lambda row: (not row['nondominated'], row['score'], row['index']))
    v1 = min(accepted, key=lambda row: (selection_score(row['validation'], task), row['index']))
    return dict(selected_index=choices[0]['index'], v1_selected_index=v1['index'],
                pareto_indices=[row['index'] for row in choices if row['nondominated']], quality_ranking=choices,
                quality_weights=dict(zip(NAMES, WEIGHTS)))
