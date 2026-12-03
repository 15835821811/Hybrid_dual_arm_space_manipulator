from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ffgd.diffusion import SamplingBudget, sample, sampling_schedule
from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_guidance
from ffgd.v2.history import read_json
from ffgd.v2.spec_guidance import _audit_mechanism_candidate, _summarize_observed_budget


@pytest.fixture
def guided_trace(tmp_path):
    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1))

        def forward(self, x, node, condition):
            return self.weight*x

    def energy(free):
        merit = (free-3.).square().sum()
        return dict(total=merit, feasibility=merit, quality=merit*0.)

    budget = SamplingBudget(steps=8, guide_steps=3, guidance_transport='retain_network_noise',
                            local_metric='instantaneous_multispace', trust_region='control', feasibility_first=True)
    metric = torch.eye(2, dtype=torch.float64)
    model = Denoiser()
    observed = []
    hook = model.register_forward_pre_hook(lambda _, args: observed.append(args[0].detach().numpy().copy()))
    result = sample(model, None, 2, 123, budget, energy, control_jacobian=metric,
                    metric_callback=lambda: (torch.zeros_like(metric), {}))
    hook.remove()
    trace = result['trace']
    arrays = {field: np.stack([row[field] for row in trace]) for field in ('input','clean','guided','output')}
    raw = dict(index=0, seed=123, status='REJECTED', sampled=True, observed_network_calls=len(observed),
               ddim_noise_levels=[row['noise_level'] for row in trace], post_sampling_trajectory_repair_calls=0,
               initial_noise_hash=sha256(arrays['input'][0].tobytes()).hexdigest(),
               total_physical_counts=dict(energy_evaluations=sum(1+update['trials'] for row in trace for update in row['updates']),
                                          gradient_evaluations=3, local_metric_refreshes=3))
    atomic_json(tmp_path/'candidate.json',raw)
    atomic_json(tmp_path/'denoising.json',[{key:value for key,value in row.items() if key not in arrays} for row in trace])
    np.savez(tmp_path/'denoising.npz',**arrays)
    np.savez(tmp_path/'candidate.npz',free=result['free'])
    np.save(tmp_path/'observed_network_inputs.npy',np.stack(observed))
    np.save(tmp_path/'initial_noise.npy',arrays['input'][0])
    alpha, nodes = sampling_schedule(budget)
    return raw, budget, alpha.numpy(), list(nodes), dict(mean=np.zeros(2),scale=np.ones(2))


def test_t41_accounts_for_real_nonfinal_network_consumption(tmp_path,guided_trace):
    raw, budget, alpha, nodes, bound = guided_trace
    observed = _audit_mechanism_candidate('G2',tmp_path,raw,budget,alpha,nodes,2e-12,bound)
    assert observed['candidate_status'] == 'REJECTED'
    assert observed['nonfinal_changed_steps_consumed'] == [5,6]
    assert observed['physical_counts'] == raw['total_physical_counts']


@pytest.mark.parametrize('artifact, message',[('observed_network_inputs.npy','Observed network inputs'),
                                               ('candidate.npz','Final candidate differs')])
def test_t41_rejects_corrupt_network_or_final_candidate_artifacts(tmp_path,guided_trace,artifact,message):
    raw, budget, alpha, nodes, bound = guided_trace
    path = tmp_path/artifact
    if path.suffix == '.npy':
        inputs = np.load(path,allow_pickle=False)
        inputs[6,0,0] += .1
        np.save(path,inputs)
    else:
        np.savez(path,free=np.zeros(2))
    with pytest.raises(ValueError,match=message):
        _audit_mechanism_candidate('G2',tmp_path,raw,budget,alpha,nodes,2e-12,bound)


def test_t42_omits_unmeasured_timeout_placeholders_but_retains_measured_zero():
    stages = [dict(records=[dict(accounting=dict(gradient_evaluations=0),status='REJECTED'),
                            dict(accounting=dict(gradient_evaluations=0),status='PROCESS_TIMEOUT',accounting_incomplete=True),
                            dict(accounting=dict(gradient_evaluations=12),status='REJECTED')])]
    summary = _summarize_observed_budget(stages,['gradient_evaluations'])
    assert summary['measured_backend_count_rows'] == 2
    assert summary['unmeasured_backend_count_rows'] == 1
    assert summary['observed_budget']['gradient_evaluations']['median'] == 6


def test_t43_reads_real_t42_writer_output_and_reuses_its_guidance_groups(tmp_path, monkeypatch):
    import ffgd_v2_guidance_ablation as runner
    import ffgd_v2_prior_ablation as prior

    output = tmp_path/'output'
    guidance = output/'ablations/guidance'
    original_stages = {key: dict(run=str(tmp_path/key), public_reference_origin_sha256='shared',
                                 records=[],unit_wall_seconds=1.)
                       for key in ('G0', 'G1', 'G4')}
    tasks = [dict(id=key, stratum=stratum, public_file=str(tmp_path/key/'problem.json'))
             for key, stratum in [('first', 'roomy'), ('duplicate_stratum', 'roomy'), ('second', 'tight')]]
    for task in tasks:
        atomic_json(guidance/'tasks'/task['id']/'public_hint.json', {})
    work = SimpleNamespace(output=output, log_dir=tmp_path)
    budget = dict(gradient_evaluations=12)
    options = dict(common_nonlearning_amplitude_rad=.12, wall_checkpoints_seconds=[60], total_physical_budget=budget)
    monkeypatch.setattr(spec_guidance, '_options', lambda _: (options, None))
    monkeypatch.setattr(spec_guidance, '_development', lambda *_: ('backend', 'source', tasks, original_stages))
    monkeypatch.setattr(spec_guidance, '_measure_guidance', lambda _work,_backend,_source,_folder,_task,groups: groups)
    monkeypatch.setattr(spec_guidance, '_shared_plan', lambda *_: dict(total_physical_budget=budget))
    monkeypatch.setattr(prior, '_path_signatures', lambda *_: [[.1]])
    monkeypatch.setattr(runner, 'paired_initializers', lambda stages, *_: 3 if stages['B5']==original_stages['G4'] else 0)

    calls = []
    def run(entry, problem, method, plan, backend, source, *, runtime_root):
        calls.append((entry.parent.name, entry.name, problem.parent.name, plan['public_hint_receipt']['strategy']))
        records = [dict(initializer=f'mode_{i}') for i in range(3)]
        atomic_json(entry/'planning_result.json', dict(records=records))
        return dict(run=str(entry), records=records, public_reference_origin_sha256='shared')

    monkeypatch.setattr(runner, 'run_budgeted_case', run)
    comparison = read_json(spec_guidance.compare_guidance(work)['outputs'][0])
    assert comparison['cases'][0] == dict(tasks[0],stages=original_stages,order=list(original_stages))
    result = spec_guidance.audit_baselines(work)
    report = read_json(result['outputs'][0])
    assert calls == [(task, method, task, hint) for task in ('first','second')
                     for method, hint in [('B0','H0'), ('B1','H0'), ('B2','PRIMARY')]]
    assert [row['task'] for row in report['tasks']] == ['first', 'second']
    assert report['compared_B1_B2_templates'] == report['paired_B3_B4_initializers'] == 6
