"""Shared front-end and trajectory-update budget accounting."""
from dataclasses import replace


PHYSICAL_COUNTERS = ('energy_evaluations', 'gradient_evaluations', 'local_metric_refreshes')


def divide_budget(total, sampling, estimate, *, frontend_separate=False):
    """Charge the public estimator before allocating bounded update blocks."""
    if set(total) != set(PHYSICAL_COUNTERS) or any(type(value) is not int or value < 0 for value in total.values()):
        raise ValueError('Invalid total physical budget')
    front = {name: estimate['costs'][name] if estimate is not None and not frontend_separate else 0 for name in PHYSICAL_COUNTERS}
    allowance = {name: total[name]-front[name] for name in PHYSICAL_COUNTERS}
    if any(value < 0 for value in allowance.values()):
        raise ValueError('Public estimator exceeded the total physical budget')
    selected = sampling
    if sampling.guide_steps:
        if sampling.local_metric != 'instantaneous_multispace' or sampling.updates_per_step != 1:
            raise ValueError('Matched V2 physical budget requires one update and refresh per active step')
        steps = min(sampling.guide_steps, allowance['gradient_evaluations'], allowance['local_metric_refreshes'],
                    allowance['energy_evaluations']//(1+sampling.line_trials))
        if steps < 3:
            raise ValueError('Matched V2 physical budget requires three remaining guide steps')
        selected = replace(sampling, guide_steps=steps)
    ledger = dict(total=total, frontend=front, backend_allowance=allowance,
                  per_candidate_frontend_charge=not frontend_separate, shared_frontend_wall_once_per_task=True)
    if frontend_separate:
        ledger.update(scope='BACKEND_ONLY', independent_frontend_counts=None if estimate is None else estimate['costs'])
    return selected, ledger


def observed_totals(budget, backend):
    result = {key: budget['frontend'][key]+backend[key] for key in PHYSICAL_COUNTERS}
    if any(result[key] > budget['total'][key] for key in PHYSICAL_COUNTERS):
        raise ValueError('V2 total candidate physics budget was exceeded')
    return result
