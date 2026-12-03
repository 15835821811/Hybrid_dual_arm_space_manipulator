"""Reconcile the registered Test96 budget comparison with its original candidate ledgers."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('B0','B1','B2','B3','B4','B5')
CAPS = (6,12,24)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def committed(state, unit, path):
    actual = digest(path)
    record = state[unit]
    require(record['status']=='DONE' and any(Path(row['path']).resolve()==path.resolve() and row['sha256']==actual
                                            for row in record['outputs']), f'{unit} has no matching receipt for {path}')
    return actual


def check_group(stage, cap, method, seeds, frozen, profile):
    caps = dict(gradient_evaluations=cap,local_metric_refreshes=cap,energy_evaluations=3*cap)
    rows = stage['records']
    expected = list(enumerate(seeds))
    require([(row['candidate_index'],row['seed']) for row in rows]==expected,'Candidate order or seed changed')
    if stage['run'] is None:
        require(all(row.get('accounting_incomplete') and row['status'] in ('PROCESS_TIMEOUT','NATIVE_PROCESS_FAILED')
                    for row in rows), 'The unarchived methods lack a recorded process failure')
        return
    run = Path(stage['run'])
    plan = read(run/'planning_manifest.json')
    ledger = plan['total_physical_budget']
    require(ledger['total']==caps and ledger['scope']=='BACKEND_ONLY',f'Different backend budget for {run}')
    require(read(run/'manifest.json')['source_hash']==frozen['head_sha256'] and plan['profile']==profile,
            f'Frozen planner or hard tolerances changed for {run}')
    require(plan['budget']['sampling']['steps']==32 and plan['budget']['seeds']==seeds,
            f'Registered sampling schedule changed for {run}')
    expected_updates = 0 if method=='B3' else cap
    require(stage['declared_guidance_steps']==expected_updates,'Declared guidance steps differ from the budget lane')
    original = read(run/'planning_result.json')
    require(original['selected_index']==stage['selection'] and original['wall_seconds']==stage['unit_wall_seconds'],
            f'Final CLI selection or time changed in {run}')
    frontend = plan['public_prior']['equivalent_frontend_seconds']
    require(frontend==stage['equivalent_frontend_seconds'] and 0<=frontend<=stage['unit_wall_seconds'],
            f'Public endpoint estimation clock changed in {run}')
    for row,raw in zip(rows,original['records'],strict=True):
        require((row['candidate_index'],row['seed'],row['status'])==(raw['index'],raw['seed'],raw['status']),
                f'Candidate outcome changed in {run}')
        spent = row['accounting']
        require(spent==raw.get('total_physical_counts',ledger['frontend']) and
                all(0<=spent[key]<=(0 if method=='B3' else limit) for key,limit in caps.items()),
                f'Candidate charges differ from measured CLI or declared caps in {run}')
        if raw['validated']:
            clock=raw['validation_elapsed_seconds']
            require(frontend<=clock<=stage['unit_wall_seconds'] and row['validation_elapsed_seconds']==clock
                    and raw['validation']['input_unchanged'], f'Validation clock or read-only check failed in {run}')
        if row['status']=='PLAN_VALID':
            require(raw['validated'] and raw['validation']['gates'] and all(raw['validation']['gates'].values()),
                    f'Strict pass lacks its original verifier gates in {run}')


def check_learned_pairs(case, seeds, checkpoint):
    archives = {}
    for name in ('B3','B4','B5'):
        arm = case['arms'][name]
        if arm['run'] is not None:
            run = Path(arm['run'])
            manifest = read(run/'planning_manifest.json')
            require(manifest['checkpoint']['sha256']==checkpoint,f'Checkpoint changed for {run}')
            archives[name] = run
    counts = Counter()
    for index,seed in enumerate(seeds):
        directories = {name:run/f'candidate_{index:03d}' for name,run in archives.items()}
        raw = {name:read(folder/'candidate.json') for name,folder in directories.items()}
        for name,row in raw.items():
            recorded = case['arms'][name]['records'][index]
            require(row['seed']==seed and row['index']==index and row['status']==recorded['status'] and
                    row.get('initial_noise_hash')==recorded['initial_noise_hash'] and
                    row.get('ddim_noise_levels')==recorded['noise_levels'], f'Learned request does not match its raw archive in {case["id"]}')
        for field in ('initial_noise_hash','ddim_noise_levels'):
            values = [row[field] for row in raw.values() if row.get(field) is not None]
            require(not values or values.count(values[0])==len(values),f'Paired learned sampling differs in {case["id"]}/{index}')
            counts[field]+=len(values)==3
        if raw.get('B3',{}).get('sampled') and 'initial_hash' in raw.get('B4',{}):
            initial = np.load(directories['B4']/'initial_free.npy',allow_pickle=False)
            with np.load(directories['B3']/'candidate.npz',allow_pickle=False) as bare:
                require(sha256(initial.tobytes()).hexdigest()==raw['B4']['initial_hash'] and np.array_equal(initial,bare['free']),
                        f'Post-optimization initializer differs from the bare diffusion path in {case["id"]}/{index}')
            counts['initializers']+=1
    return counts


def summarize(arms, checkpoints):
    records = [record for arm in arms for record in arm['records']]
    outcomes = Counter(row['status'] for row in records)
    clocks = [[row['validation_elapsed_seconds'] for row in arm['records'] if row['status']=='PLAN_VALID'] for arm in arms]
    available = [row['accounting'] for row in records if not row.get('accounting_incomplete')]
    counters = ('gradient_evaluations','local_metric_refreshes','energy_evaluations')
    return dict(tasks=len(arms),candidates=len(records),candidate_passes=outcomes['PLAN_VALID'],
                tasks_passed=sum(bool(task) for task in clocks),candidate_statuses=outcomes,
                limited_mean_first_valid_seconds=mean(min(task,default=checkpoints[-1]) for task in clocks),
                measured_backend_count_rows=len(available),
                mean_actual_backend_counts={key:mean(row[key] for row in available) if available else None for key in counters},
                wall_curve=[dict(seconds=seconds,candidate_passes=sum(clock<=seconds for task in clocks for clock in task),
                                 tasks_passed=sum(any(clock<=seconds for clock in task) for task in clocks))
                            for seconds in checkpoints])


def verify(root, *, sealed_only=False):
    campaign = root/'artifacts/ffgd/v2'
    budget = campaign/'benchmarks/budget'
    test = campaign/'benchmarks/test96'
    manifest_path, main_path = budget/'manifest.json', test/'comparison.json'
    state = read(campaign/'campaign_state.json')['work_units']
    freeze_path,protocol_path = campaign/'ablations/freeze_manifest.json',test/'frozen/protocol.json'
    config_path = root/'configs/ffgd/v2/test96.json'
    input_hashes = {'budget_manifest':committed(state,'T50',manifest_path), 'main_comparison':committed(state,'T51',main_path),
                    'test_manifest':committed(state,'T50',test/'frozen/manifest.json'),
                    'freeze':committed(state,'T46',freeze_path),'protocol':committed(state,'T50',protocol_path),
                    'test_config':digest(config_path)}
    manifest, main = read(manifest_path), read(main_path)
    frozen, config = read(freeze_path), read(config_path)
    profile = read(protocol_path)['hard_tolerances']
    require(frozen['test96_config_sha256']==input_hashes['test_config'], 'The Test96 configuration changed after registration')
    seeds, task_ids = manifest['candidate_seeds'], manifest['tasks']
    require(manifest['source_sha256']==main['manifest_sha256']==input_hashes['test_manifest']
            and len(task_ids)==len(set(task_ids))==16 and seeds==config['candidate_seeds'], 'The preregistered roster differs')
    require(manifest['update_budgets']==list(CAPS) and manifest['energy_caps']==[3*cap for cap in CAPS],
            'The preregistered gradient or energy budgets changed')
    originals = {row['id']:row for row in main['cases'] if row['id'] in task_ids}
    require(list(originals)==task_ids and dict(Counter(row['stratum'] for row in originals.values()))==manifest['stratum_counts'],
            'Budget subset order or stratification changed')
    published = None
    if not sealed_only:
        comparison,analysis = budget/'comparison.json',budget/'analysis.json'
        input_hashes.update(budget_comparison=committed(state,'T54',comparison),budget_analysis=committed(state,'T54',analysis))
        comparison_data,published = read(comparison),read(analysis)
        require(comparison_data['manifest_sha256']==input_hashes['budget_manifest'] and
                comparison_data['source_primary_comparison_sha256']==input_hashes['main_comparison'] and
                published['comparison_sha256']==input_hashes['budget_comparison'], 'Budget analysis has incompatible inputs')
        require(published['failed_requests_time_limit_seconds']==config['wall_seconds'][-1]
                and published['includes_equivalent_frontend_wall'],'Registered timing convention changed')
    results, receipts, pairing, total = {}, {}, {}, Counter()
    for cap in CAPS:
        cases, task_receipts = [], {}
        pairs = Counter()
        for task in task_ids:
            original = originals[task]
            folder = (test/'tasks'/task) if cap==12 else (budget/f'updates_{cap}'/task)
            task_file = folder/'verified_task.json'
            if sealed_only and not task_file.is_file():
                continue
            case = read(task_file)
            if cap==12:
                require(case==original,f'12-update task was not reused exactly: {task_file}')
            else:
                require(case['order']==[name for name in original['order'] if name!='B3'] and
                        case['reference_sha256']==original['reference_sha256'] and not (folder/'B3').exists(),
                        f'Extra lane changed task order, reran B3, or changed the public reference: {task_file}')
            for method,stage in case['arms'].items():
                require(read(folder/method/'verified_stage.json')==stage,f'Candidate ledger detached from {task_file}')
                registered = original['arms'][method]
                if stage['run'] is not None and registered['run'] is not None:
                    require((stage['initial_state_hash'],stage['scene_hash'])==(registered['initial_state_hash'],registered['scene_hash']),
                            f'Budget variant changed the task initial state or scene for {task_file}')
                check_group(stage,cap,method,seeds,frozen,profile)
                total['reused' if cap==12 else 'new']+=len(stage['records'])
            if cap!=12:
                case=dict(case,arms=dict(case['arms'],B3=original['arms']['B3']),bare_reused_from_main=True)
                total['reused']+=len(case['arms']['B3']['records'])
            require(case['id']==task and set(case['arms'])==set(METHODS),f'Wrong method roster for {task_file}')
            pairs.update(check_learned_pairs(case,seeds,frozen['weights_sha256']))
            cases.append(case)
            task_receipts[task]=digest(task_file)
        receipts[str(cap)]=task_receipts
        pairing[str(cap)]=pairs
        if not cases:
            continue
        summary = {method:summarize([case['arms'][method] for case in cases],config['wall_seconds']) for method in METHODS}
        if published is not None:
            require(cases==comparison_data['cases_by_update_cap'][str(cap)],f'{cap}-update records were changed on aggregation')
            paired=published['pairing_by_update_cap'][str(cap)]
            require(pairs['initializers']==paired['bitwise_B3_B4_initial_matches'] and
                    {field:pairs[field] for field in ('initial_noise_hash','ddim_noise_levels')}==paired['B3_B4_B5_sampling_matches'],
                    f'{cap}-update matched learned candidate counts differ')
            for method,metrics in summary.items():
                source=published['by_update_cap'][str(cap)][method]
                require(all(source[key]==value for key,value in metrics.items()),f'{cap}-update summary differs for {method}')
        results[str(cap)] = summary
    if not sealed_only:
        require(total=={'new':480,'reused':384} and all(len(rows)==16 for rows in receipts.values()),
                'Final comparison has missing or duplicated candidate requests')
    return dict(schema='ffgd_v2_independent_budget_readback_v1',scope='SEALED_READBACK' if sealed_only else 'COMMITTED_T54',
                evidence_sha256=input_hashes,task_receipts_sha256=receipts,source_candidate_counts=total,
                learned_pair_counts=pairing,
                first_pass_censoring_seconds=config['wall_seconds'][-1],by_update_cap=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed-only',action='store_true',help='Check completed task receipts during a live run')
    args = parser.parse_args()
    result=verify(ROOT,sealed_only=args.sealed_only)
    if not args.sealed_only:
        receipt=ROOT/'artifacts/ffgd/v2/logs/t54_independent_budget_readback.json'
        result['script_sha256']=digest(Path(__file__))
        contents=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if receipt.is_file():
            require(receipt.read_text(encoding='utf-8')==contents,'Independent budget receipt differs from current inputs')
        else:
            staging=receipt.with_suffix('.json.tmp')
            staging.write_text(contents,encoding='utf-8')
            staging.replace(receipt)
        print(receipt)
    print(json.dumps(dict(scope=result['scope'],tasks_by_cap={key:len(rows) for key,rows in result['task_receipts_sha256'].items()},
                          candidate_counts=result['source_candidate_counts']),allow_nan=False))


if __name__=='__main__':
    main()
