"""Independently recompute the completed Test96 statistics from sealed receipts."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean, median

import numpy as np


METHODS = ('B0', 'B1', 'B2', 'B3', 'B4', 'B5')
CONTRASTS = (('B4', 'B2'), ('B5', 'B4'), ('B5', 'B2'))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def exact_label_exchange(differences):
    """Convolve the binomial distributions of tasks with equal absolute differences."""
    distribution = Counter({0: 1})
    counts = Counter(abs(int(value)) for value in differences if value)
    for size, frequency in counts.items():
        next_distribution = Counter()
        for plus in range(frequency+1):
            coefficient = comb(frequency, plus)
            offset = size*(2*plus-frequency)
            for previous, weight in distribution.items():
                next_distribution[previous+offset] += weight*coefficient
        distribution = next_distribution
    observed = abs(int(sum(differences)))
    return Fraction(sum(weight for total, weight in distribution.items() if abs(total) >= observed), 2**sum(counts.values()))


def check_effect(expected, observed, label):
    for key in ('difference', 'ci95', 'p_value', 'holm_p_value', 'median_difference'):
        if key in expected:
            values = zip(np.atleast_1d(expected[key]), np.atleast_1d(observed[key]), strict=True)
            require(all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-13) for a, b in values), f'{label} differs at {key}')
    for key in ('better_tasks', 'tied_tasks', 'worse_tasks', 'tasks', 'preferred_direction', 'meets_joint_advantage_criterion'):
        if key in expected:
            require(expected[key] == observed[key], f'{label} differs at {key}')


def effect(difference, resampled_sums, denominator, *, lower_preferred=False):
    preferred = -difference if lower_preferred else difference
    return dict(difference=float(sum(difference)/denominator),
                ci95=np.quantile(resampled_sums/denominator, [.025,.975]).tolist(),
                better_tasks=int((preferred>0).sum()), tied_tasks=int((preferred==0).sum()),
                worse_tasks=int((preferred<0).sum()))


def selected_quality(case, method):
    stage = case['arms'][method]
    selected = stage['records'][stage['selection']]
    return dict(selected['motion_quality'], weighted_score=selected['motion_quality_score'])


def terminal_outcome(row, config):
    position, rotation = row['terminal_position_mm'], row['terminal_rotation_deg']
    if position is None or rotation is None:
        return 'unmeasured_pose'
    outside = (position>config['near_position_mm'], rotation>config['near_rotation_deg'])
    return {(False,False):'near', (True,False):'position_only',
            (False,True):'orientation_only', (True,True):'position_and_orientation'}[outside]


def recompute(root):
    output = root/'artifacts/ffgd/v2'
    test = output/'benchmarks/test96'
    config_file = root/'configs/ffgd/v2/test96.json'
    frozen_file = test/'frozen/manifest.json'
    protocol_file = test/'frozen/protocol.json'
    comparison_file, audit_file, analysis_file = [test/f'{name}.json' for name in ('comparison','audit','analysis')]
    state = read(output/'campaign_state.json')['work_units']
    for unit, path in (('T50',frozen_file), ('T50',protocol_file), ('T51',comparison_file),
                       ('T52',audit_file), ('T53',analysis_file)):
        committed = state[unit]
        hashes = {Path(row['path']).resolve(): row['sha256'] for row in committed['outputs']}
        require(committed['status']=='DONE' and hashes.get(path.resolve())==digest(path), f'{unit} has no matching receipt for {path}')
    config, frozen, protocol = (read(path) for path in (config_file, frozen_file, protocol_file))
    comparison, audit, published = (read(path) for path in (comparison_file, audit_file, analysis_file))
    freeze_file = output/'ablations/freeze_manifest.json'
    require(read(freeze_file)['test96_config_sha256']==digest(config_file), 'Test96 configuration changed')
    require(comparison['manifest_sha256']==digest(frozen_file) and comparison['freeze_sha256']==digest(freeze_file),
            'The comparison is detached from its frozen inputs')
    require(audit['comparison_sha256']==published['comparison_sha256']==digest(comparison_file)
            and published['audit_sha256']==digest(audit_file), 'The official analysis and audit use different evidence')
    cases = comparison['cases']
    seeds = config['candidate_seeds']
    require(len(cases)==96 and len(set(seeds))==3 and seeds==protocol['inputs']['candidate_seeds']==frozen['seeds'],
            'Unexpected task or seed denominator')
    require([case['id'] for case in cases]==[task['id'] for task in frozen['problems']]
            and len({case['id'] for case in cases})==96, 'Unexpected or repeated tasks')
    layers = sorted({case['stratum'] for case in cases})
    layer_indices = {layer: np.array([index for index,case in enumerate(cases) if case['stratum']==layer]) for layer in layers}
    require(len(layers)==4 and all(len(indices)==config['tasks_per_stratum']==24 for indices in layer_indices.values()),
            'The stratified bootstrap denominator changed')
    require(all(sum(cases[index]['nonstraight'] for index in indices)==12 for indices in layer_indices.values()),
            'Unbalanced direct and nonstraight task roster')

    counts = {name: [] for name in METHODS}
    statuses = {name: Counter() for name in METHODS}
    poses = {name: Counter() for name in METHODS}
    first_pass_seconds = {name: [] for name in METHODS}
    deadline = max(config['wall_seconds'])
    receipts = {}
    for index, case in enumerate(cases):
        folder = test/'tasks'/case['id']
        receipt = folder/'verified_task.json'
        require(read(receipt)==case, f'Task summary changed for {case["id"]}')
        receipts[case['id']] = digest(receipt)
        shift = index%len(METHODS)
        require(case['order']==list(METHODS[shift:]+METHODS[:shift]) and set(case['arms'])==set(METHODS),
                f'Method order changed for {case["id"]}')
        for name,stage in case['arms'].items():
            rows = stage['records']
            require(read(folder/name/'verified_stage.json')==stage and
                    [(row['candidate_index'],row['seed']) for row in rows]==list(enumerate(seeds)),
                    f'Method receipt changed for {case["id"]} {name}')
            valid_indices = {row['candidate_index'] for row in rows if row['status']=='PLAN_VALID'}
            require(all(selection in valid_indices if valid_indices else selection is None
                        for selection in (stage['selection'],stage['v1_selection'])),
                    f'Invalid selection for {case["id"]} {name}')
            counts[name].append(len(valid_indices))
            statuses[name].update(row['status'] for row in rows)
            poses[name].update(terminal_outcome(row, config) for row in rows)
            clocks = [row['validation_elapsed_seconds'] for row in rows if row['candidate_index'] in valid_indices]
            require(all(0<=clock<=deadline for clock in clocks), f'Invalid pass clock for {case["id"]} {name}')
            first_pass_seconds[name].append(min(clocks,default=deadline))
    status_total = sum(statuses.values(), Counter())
    require(status_total==audit['statuses'] and sum(status_total.values())==comparison['requested_candidates']==1728,
            'Request accounting differs from the formal audit')

    method_summary = {}
    for name,values in counts.items():
        counts[name] = np.array(values, dtype=int)
        observed = published['methods'][name]
        summary = dict(candidate_passes=sum(values), candidates=sum(statuses[name].values()),
                       tasks_passed=sum(value>0 for value in values), tasks=len(cases), candidate_statuses=dict(statuses[name]),
                       limited_mean_first_valid_seconds=mean(first_pass_seconds[name]))
        require(all(observed[key]==value for key,value in summary.items()), f'{name} pass counts or denominators changed')
        approximate = observed['approximate_pose']
        require(approximate['candidates']==summary['candidates'] and approximate['outcomes']==poses[name]
                and approximate['near']==poses[name]['near'], f'{name} approximate terminal coverage changed')
        summary['approximate_pose_counts'] = poses[name]
        for layer,indices in layer_indices.items():
            subset = [values[index] for index in indices]
            expected = (len(subset)*len(seeds),sum(subset),len(subset),sum(value>0 for value in subset))
            keys = ('candidates','candidate_passes','tasks','tasks_passed')
            require(expected==tuple(observed['strata'][layer][key] for key in keys), f'{name} {layer} counts changed')
        nonstraight = [values[index] for index,case in enumerate(cases) if case['nonstraight']]
        require(observed['nonstraight_candidates']['strict_pass']==sum(nonstraight)
                and observed['nonstraight_candidates']['total']==len(nonstraight)*len(seeds), f'{name} nonstraight counts changed')
        method_summary[name] = summary

    replicates = config['paired_bootstrap_replicates']
    rng = np.random.Generator(np.random.PCG64(config['paired_bootstrap_seed']))
    draws = {layer: rng.integers(0,len(indices),size=(replicates,len(indices))) for layer,indices in layer_indices.items()}

    def stratified_sums(values):
        return sum(values[indices][draws[layer]].sum(axis=1) for layer,indices in layer_indices.items())

    effects, p_values = {}, {}
    for left,right in CONTRASTS:
        label = f'{left}_minus_{right}'
        difference = counts[left]-counts[right]
        task_difference = (counts[left]>0).astype(int)-(counts[right]>0).astype(int)
        p_values[label] = exact_label_exchange(difference)
        effects[label] = dict(effect(difference,stratified_sums(difference),len(cases)*len(seeds)),
                              task_any_success=effect(task_difference,stratified_sums(task_difference),len(cases)),
                              p_value=float(p_values[label]))
    lower, upper = sorted(('B4_minus_B2','B5_minus_B4'),key=p_values.__getitem__)
    p_first = min(1,2*p_values[lower])
    for label,adjusted in ((lower,p_first),(upper,max(p_first,p_values[upper]))):
        row = effects[label]
        row['holm_p_value'] = float(adjusted)
        row['meets_joint_advantage_criterion'] = (row['difference']>=config['practical_candidate_difference']
                                                  and row['ci95'][0]>0 and adjusted<Fraction(1,20))
    published_effects = published['primary_paired_contrasts']
    for label,row in effects.items():
        check_effect(row,published_effects[label],label)
        check_effect(row['task_any_success'],published_effects[label]['task_any_success'],label+' task success')
    require('holm_p_value' not in published_effects['B5_minus_B2'], 'Supplemental contrast entered Holm family')

    common = [case for case in cases if all(case['arms'][name]['selection'] is not None for name in ('B2','B5'))]
    observed_quality = published['quality']['B5_minus_B2_paired_selected']
    require(observed_quality['tasks']==len(common), 'Common successful task denominator changed')
    paired_quality = [(selected_quality(case,'B2'),selected_quality(case,'B5')) for case in common]
    quality = {}
    for key in paired_quality[0][0] if paired_quality else ():
        deltas = np.array([b5[key]-b2[key] for b2,b5 in paired_quality if b2[key] is not None and b5[key] is not None])
        if len(deltas):
            resampled = rng.integers(0,len(deltas),size=(replicates,len(deltas)))
            preferred = 'higher' if 'clearance' in key else 'lower'
            quality[key] = dict(effect(deltas,deltas[resampled].sum(axis=1),len(deltas),lower_preferred=preferred=='lower'),
                                tasks=len(deltas),median_difference=median(deltas),preferred_direction=preferred)
            check_effect(quality[key],observed_quality['metrics'][key],key)
    require(set(quality)==set(observed_quality['metrics']), 'Common quality metrics changed')
    return dict(schema='ffgd_v2_test96_independent_recomputation_v1', status='VERIFIED',
                files={path.relative_to(root).as_posix():digest(path) for path in
                       (config_file,frozen_file,protocol_file,freeze_file,comparison_file,audit_file,analysis_file,Path(__file__).resolve())},
                tasks=len(cases), candidate_requests=sum(status_total.values()), method_task_groups=len(cases)*len(METHODS),
                request_status_counts=status_total, method_counts=method_summary, seeds=seeds, task_receipts_sha256=receipts,
                bootstrap_replicates=replicates, exact_two_sided_label_exchange=True, primary_holm_family=['B4_minus_B2','B5_minus_B4'],
                contrasts=effects, both_selected_quality=dict(tasks=len(common),metrics=quality))


def self_test():
    for changes in ((), (0,0), (1,1,1), (3,-1,2,-2,0), (1,1,-1,2,-2,3,-3)):
        threshold = abs(sum(changes))
        all_signs = list(product((-1,1),repeat=len(changes)))
        extremes = sum(abs(sum(sign*x for sign,x in zip(signs,changes)))>=threshold for signs in all_signs)
        require(exact_label_exchange(changes)==Fraction(extremes,len(all_signs)), 'Exact label-exchange arithmetic failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    options = parser.parse_args()
    self_test()
    if options.self_test:
        print('Software check passed against exhaustive label exchanges')
        return
    script = Path(__file__).resolve()
    report = script.with_name('test96_independent_statistics.json')
    result = recompute(script.parents[4])
    # Compare across retries and leave a complete receipt by rename.
    payload = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if report.is_file():
        require(report.read_text(encoding='utf-8')==payload, 'The existing independent receipt differs')
    else:
        staging = report.with_suffix('.json.tmp')
        staging.write_text(payload,encoding='utf-8')
        staging.replace(report)
    print(json.dumps(dict(report=str(report),sha256=digest(report),candidate_requests=result['candidate_requests'],
                          request_status_counts=result['request_status_counts'],contrasts=result['contrasts'],
                          common_quality_tasks=result['both_selected_quality']['tasks'])))


if __name__=='__main__':
    main()
