from ffgd.v2.spec_test96 import _planning_observation_coverage


def test_operational_infrastructure_outcomes_retain_denominators_and_limit_attribution():
    def arm(status, detail=None):
        return dict(records=[dict(seed=seed,status=status,status_detail=detail) for seed in (11,17,23)])

    baseline = {f'B{index}':arm('REJECTED') for index in range(6)}
    first = dict(baseline,B2=arm('PROCESS_TIMEOUT'),B4=arm('PLAN_VALID'),
                 B5=arm('INCOMPLETE_BUDGET','RESOURCE_MEMORY_BUDGET_EXHAUSTED'))
    second = dict(baseline,B0=arm('NOT_RUN_BUDGET_EXHAUSTED'),B1=arm('INCOMPLETE_VALIDATION'))
    coverage = _planning_observation_coverage([dict(arms=first),dict(arms=second)])

    methods = coverage['methods']
    assert all(row['candidate_requests'] == 6 and row['task_requests'] == 2 for row in methods.values())
    assert methods['B0']['registered_budget_limited_candidates'] == 3
    assert methods['B1']['candidate_outcome_classes']['INCOMPLETE_HARD_VALIDATION'] == 3
    assert methods['B2']['infrastructure_candidates'] == methods['B5']['infrastructure_candidates'] == 3
    assert methods['B2']['strict_verdict_candidates'] == 3
    pair = coverage['primary_contrasts']['B4_minus_B2']
    assert pair['task_pairs_requested'] == 2 and pair['full_physical_pair_tasks'] == 1
    assert pair['paired_hard_verdict_candidates'] == 3
    assert pair['evidence_scope'] == 'INFRASTRUCTURE_LIMITED'
    assert _planning_observation_coverage([dict(arms=first)])['primary_contrasts']['B4_minus_B2']['evidence_scope'] == 'NO_PAIRED_HARD_VERDICTS'
