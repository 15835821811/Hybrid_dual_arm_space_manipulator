"""Analyse the frozen test without fitting or rerunning any method."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from ffgd_compare_joint_pairs import METHODS, checked_sha, distribution
from ffgd_verify_multimodal import ROOT, read_json, sha256, write_json


CONTRASTS = {
    'learned_initialization': ('post', 'quintic'),
    'in_denoising': ('guided', 'post'),
    'complete_vs_quintic': ('guided', 'quintic'),
    'physical_guidance': ('guided', 'bare'),
}
PRACTICAL_RATE_DIFFERENCE = .10


def exact_task_sign_test(differences):
    """Two-sided randomization test switching method labels by whole task."""
    null = Counter({0: 1})
    for difference in differences:
        updated = Counter()
        for score, multiplicity in null.items():
            updated[score + int(difference)] += multiplicity
            updated[score - int(difference)] += multiplicity
        null = updated
    observed = abs(sum(differences))
    return sum(count for score, count in null.items() if abs(score) >= observed) / sum(null.values())


def paired_change(left, right, bootstrap, divisor, *, lower_is_better=False):
    difference = left - right
    estimates = difference[bootstrap].mean(axis=1) / divisor
    low, high = np.percentile(estimates, [2.5, 97.5])
    preference = -difference if lower_is_better else difference
    return dict(difference=float(difference.mean() / divisor), ci95=[float(low), float(high)],
                better_tasks=int((preference > 0).sum()), tied_tasks=int((preference == 0).sum()),
                worse_tasks=int((preference < 0).sum()))


def first_pass(stage, deadline):
    return min((row['validation_elapsed_seconds'] for row in stage['records']
                if row['status'] == 'PLAN_VALID'), default=deadline)


def method_stats(tasks, method, checkpoints):
    stages = [case['stages'][method] for case in tasks]
    records = [row for stage in stages for row in stage['records']]
    successes = [row for row in records if row['status'] == 'PLAN_VALID']
    gates = Counter(gate for row in records if row['status'] != 'PLAN_VALID' for gate in row['failures'])
    valid_times = [row['validation_elapsed_seconds'] for row in successes]
    keys = ('terminal_position_mm', 'terminal_rotation_deg', 'clearance_m', 'torque_ratio', 'velocity_ratio', 'acceleration_ratio')
    return dict(
        candidates=len(records), candidate_passes=len(successes), tasks=len(tasks),
        tasks_passed=sum(any(row['status'] == 'PLAN_VALID' for row in stage['records']) for stage in stages),
        candidate_statuses=dict(Counter(row['status'] for row in records)), failed_gates=dict(gates),
        all_candidates={key: distribution(row[key] for row in records) for key in keys},
        candidate_wall_seconds=distribution(row['wall_seconds'] for row in records),
        task_wall_seconds=distribution(stage['unit_wall_seconds'] for stage in stages),
        first_pass_seconds=distribution(first_pass(stage, checkpoints[-1]) for stage in stages
                                        if any(row['status'] == 'PLAN_VALID' for row in stage['records'])),
        wall_curve=[dict(seconds=limit, candidate_passes=sum(time <= limit for time in valid_times),
                         tasks_passed=sum(any(row['status'] == 'PLAN_VALID' and row['validation_elapsed_seconds'] <= limit
                                              for row in stage['records']) for stage in stages)) for limit in checkpoints],
    )


def bare_coverage(tasks):
    records = [row for case in tasks for row in case['stages']['bare']['records']]
    near = [row for row in records if row['terminal_position_mm'] is not None
            and row['terminal_position_mm'] <= 20. and row['terminal_rotation_deg'] <= 3.5]
    noncolliding = [row for row in near if row['clearance_m'] is not None and row['clearance_m'] >= 0.]
    return dict(candidates=len(records), measured_pose=sum(row['terminal_position_mm'] is not None for row in records),
                pose_within_envelope=len(near), pose_within_envelope_and_nonnegative_clearance=len(noncolliding),
                terminal_position_envelope_mm=20., terminal_rotation_envelope_deg=3.5)


def audit_runs(tasks, manifest, inputs):
    frozen = {row['id']: row for row in manifest['problems']}
    if set(frozen) != {task['id'] for task in tasks} or len(tasks) != 24:
        raise ValueError('Test denominator differs from frozen task manifest')
    measured = paired_initials = 0
    for task in tasks:
        admission = frozen[task['id']]
        public = Path(task['public_problem'])
        checked_sha(public, admission['sha256'])
        problem = read_json(public)
        checked_sha(public.parent / problem['initial']['snapshot_file'], admission['initial_state_sha256'])
        assert task['stratum'] == admission['stratum']
        paths = {method: Path(stage['run']) for method, stage in task['stages'].items()}
        for index, seed in enumerate(inputs['seeds']):
            post_initial = paths['post'] / f'candidate_{index:03d}' / 'initial_free.npy'
            bare_candidate = paths['bare'] / f'candidate_{index:03d}' / 'candidate.npz'
            if post_initial.exists() and bare_candidate.exists():
                with np.load(bare_candidate, allow_pickle=False) as saved:
                    assert np.array_equal(saved['free'], np.load(post_initial, allow_pickle=False))
                paired_initials += 1
            for method, stage in task['stages'].items():
                row = stage['records'][index]
                raw = paths[method] / f'candidate_{index:03d}' / 'candidate.json'
                physical = read_json(raw)
                assert row['seed'] == seed == physical['seed'] and row['status'] == physical['status']
                if physical['validated']:
                    report = physical['validation']
                    assert report['input_unchanged']
                    measured += 1
                    if row['status'] == 'PLAN_VALID':
                        assert report['status'] == 'PLAN_VALID' and all(report['gates'].values())
                        assert len(report['task_errors']) == 2 and all(item['passed'] for item in report['task_errors'])
                        assert 0. <= row['validation_elapsed_seconds'] <= 450.
        for method, path in paths.items():
            unit = read_json(path / 'manifest.json')
            sentinel = read_json(path / 'architecture_sentinel.json')
            assert unit['end'] and unit['source_hash'] == inputs['source_hash']
            assert sentinel['file_audit_enforced'] and not sentinel['forbidden_calls']
            assert sentinel['call_audit_backend'] == inputs['experiment']['call_audit_backend']
            assert not any('paper_test24_private' in file for file in sentinel['files_read'])
    return dict(tasks=len(tasks), requested_candidates=len(tasks) * 4 * 3,
                validation_reports=measured, post_initial_bitwise_matches=paired_initials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frozen-analysis-source', type=Path,
                        help='preserved original source for an audited ancillary reporting correction')
    args = parser.parse_args()
    comparison = read_json(args.comparison)
    inputs, tasks = comparison['inputs'], comparison['tasks']
    protocol = inputs['experiment']
    if protocol['scope'] != 'PAPER_FROZEN_TEST24' or len(inputs['seeds']) != 3:
        raise ValueError('Only analyse a completed frozen Test24 experiment')
    checked_sha(args.frozen_analysis_source or Path(__file__), inputs['analysis_sha256'])
    checked_sha(ROOT / 'paper/EXPERIMENT_TEST24_PROTOCOL.md', inputs['protocol_sha256'])
    holdout = Path(inputs['holdout_manifest'])
    checked_sha(holdout, inputs['holdout_sha256'])
    evidence = audit_runs(tasks, read_json(holdout), inputs)
    checkpoints = protocol['wall_checkpoints_seconds']
    names = [stratum['name'] for stratum in protocol['strata']]
    strata = {name: [case for case in tasks if case['stratum'] == name] for name in names}
    if any(len(cases) != 6 for cases in strata.values()):
        raise ValueError('Incorrect number of tasks in an evaluation stratum')
    rng = np.random.default_rng(protocol['paired_bootstrap_seed'])
    draws = protocol['paired_bootstrap_replicates']
    bootstrap = np.concatenate([rng.choice([index for index, case in enumerate(tasks) if case['stratum'] == name],
                                           size=(draws, len(cases)), replace=True) for name, cases in strata.items()], axis=1)
    pass_counts = {method: np.array([sum(row['status'] == 'PLAN_VALID' for row in case['stages'][method]['records'])
                                    for case in tasks]) for method in METHODS}
    planned = ('learned_initialization', 'in_denoising')
    contrasts = {}
    for label, (candidate, control) in CONTRASTS.items():
        left, right = pass_counts[candidate], pass_counts[control]
        ltime = np.array([first_pass(case['stages'][candidate], checkpoints[-1]) for case in tasks])
        rtime = np.array([first_pass(case['stages'][control], checkpoints[-1]) for case in tasks])
        contrasts[label] = dict(candidate=candidate, comparator=control,
                                candidate_rate=paired_change(left, right, bootstrap, 3),
                                task_rate=paired_change((left > 0).astype(int), (right > 0).astype(int), bootstrap, 1),
                                first_pass_restricted_seconds=paired_change(ltime, rtime, bootstrap, 1, lower_is_better=True),
                                exact_task_sign_p=exact_task_sign_test(left - right))
    adjusted = 0.
    ordered = sorted(planned, key=lambda label: contrasts[label]['exact_task_sign_p'])
    for rank, label in enumerate(ordered):
        row = contrasts[label]
        adjusted = max(adjusted, min(1., row['exact_task_sign_p'] * (len(ordered) - rank)))
        row['holm_adjusted_p'] = adjusted
        estimate = row['candidate_rate']
        row['positive_rate_benefit_supported'] = (estimate['difference'] >= PRACTICAL_RATE_DIFFERENCE
                                                   and estimate['ci95'][0] > 0 and adjusted < .05)
    write_json(args.output, dict(comparison_sha256=sha256(args.comparison), audit=evidence,
                                analysis_source_sha256=sha256(Path(__file__)),
                                frozen_analysis_source_sha256=inputs['analysis_sha256'],
                                practical_rate_difference=PRACTICAL_RATE_DIFFERENCE, contrasts=contrasts,
                                overall={method: method_stats(tasks, method, checkpoints) for method in METHODS},
                                by_stratum={name: {method: method_stats(rows, method, checkpoints) for method in METHODS}
                                            for name, rows in strata.items()},
                                by_witness={label: {method: method_stats(rows, method, checkpoints) for method in METHODS}
                                            for label, rows in (('nonstraight', [case for case in tasks if case['nonstraight']]),
                                                                ('direct', [case for case in tasks if not case['nonstraight']]))},
                                bare_coverage=bare_coverage(tasks),
                                bare_coverage_by_stratum={name: bare_coverage(rows) for name, rows in strata.items()}))


if __name__ == '__main__':
    main()
