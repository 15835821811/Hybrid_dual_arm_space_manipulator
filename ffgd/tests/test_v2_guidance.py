from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch

from ffgd.contracts import PoseConstraint, TaskSpec
from ffgd.diffusion import SamplingBudget, build_guidance_step, ddim_transition, guidance_indices, sample
from ffgd.v2.physical_budget import divide_budget
from ffgd.v2.ranking import rank


class FixedVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.1))

    def forward(self, x, t, condition):
        return self.scale*x


def _positive_energy(x):
    feasibility = ((x-.02)**2).sum()
    return {'feasibility':feasibility, 'quality':(x*x).sum(), 'total':feasibility}


def test_transports_propagate_under_the_same_costed_denoiser_and_physics_caps():
    cap = dict(gradient_evaluations=12, local_metric_refreshes=12, energy_evaluations=36)
    estimate = dict(costs=dict(gradient_evaluations=5, local_metric_refreshes=5, energy_evaluations=10))
    proto = SamplingBudget(steps=32, guide_steps=12, local_metric='instantaneous_multispace', feasibility_first=True,
                           trust_region='control', max_control_change=.05, step_size=.7)
    scheduled, ledger = divide_budget(cap, proto, estimate)
    assert scheduled.guide_steps == 7
    assert len(set(guidance_indices(scheduled))) == 7
    assert ledger['frontend']['gradient_evaluations'] == 5
    generated = []
    model = FixedVelocity()
    for transport, placement in [('retain_network_noise','late'), ('reconstruct_noise','distributed_mid'), ('direct_ddim_state','mixed')]:
        budget = replace(scheduled, guidance_transport=transport, guidance_placement=placement)
        counts = Counter()
        eye = torch.eye(17, dtype=torch.float64)

        def energy(x):
            counts['energy']+=1
            return _positive_energy(x)

        output=sample(model,None,17,37,budget,energy=energy,control_jacobian=eye,metric=eye,
                      metric_callback=lambda: (torch.zeros_like(eye),{}),
                      physical_coordinate_scale=.15,count_query=lambda key: counts.update((key,)))
        assert output['network_calls'] == 32
        assert counts['full_energy_gradients'] == counts['local_metric_refreshes'] == 7
        assert counts['energy'] <= ledger['backend_allowance']['energy_evaluations']
        assert all(np.array_equal(p['output'], q['input']) for p,q in zip(output['trace'],output['trace'][1:]))
        assert all(update['proposed_maximum_control_change'] <= .05+1e-12
                   for node in output['trace'] for update in node['updates'])
        assert any(row['prior_pullback_fraction'] is not None for row in output['trace'])
        generated.append(output['free'].tobytes())
    assert len(set(generated)) == 3


def test_feasible_candidate_cannot_accept_quality_step_that_reintroduces_violation():
    def energy(x):
        feasibility=torch.relu(x[0]-.01).square()
        quality=(x[0]-1.).square()
        return dict(feasibility=feasibility,quality=quality,total=feasibility+quality)

    proto=SamplingBudget(steps=8,guide_steps=3,step_size=.40,max_update_norm=.6,feasibility_first=True)
    clean=torch.zeros(1,dtype=torch.float64)
    step=build_guidance_step(proto,energy,clean,torch.ones_like(clean))
    point,updates,_=step(clean,1,.05)
    assert updates[0]['priority_merit']=='quality'
    assert not updates[0]['accepted']
    torch.testing.assert_close(point,clean)


def test_retain_network_noise_is_the_next_state_plus_signal_scaled_update():
    rng = torch.Generator().manual_seed(1847)
    clean = torch.randn(323, generator=rng, dtype=torch.float64)
    noise = torch.randn(323, generator=rng, dtype=torch.float64)
    delta = torch.randn(323, generator=rng, dtype=torch.float64)*.02
    alpha, next_alpha = .41, .69
    signal, sigma = np.sqrt(alpha), np.sqrt(1.-alpha)
    state = signal*clean + sigma*noise
    delivered, gain, error = ddim_transition(state,clean,clean+delta,signal,sigma,next_alpha,'retain_network_noise')
    unguided = np.sqrt(next_alpha)*clean + np.sqrt(1.-next_alpha)*noise
    torch.testing.assert_close(delivered, unguided+np.sqrt(next_alpha)*delta, rtol=0., atol=2e-12)
    assert gain == np.sqrt(next_alpha) and error < 2e-12


def test_direct_guidance_evaluates_the_actual_next_state_and_keeps_frontend_separate():
    model = FixedVelocity()
    budget = SamplingBudget(steps=32, guide_steps=12, local_metric='instantaneous_multispace',
                            feasibility_first=True, trust_region='control', max_control_change=.05)
    cap = dict(gradient_evaluations=12, local_metric_refreshes=12, energy_evaluations=36)
    historic_costs = dict(jacobian_evaluations=4, initial_path_evaluations=1, trial_path_evaluations=2)
    scheduled, ledger = divide_budget(cap, budget, dict(costs=historic_costs), frontend_separate=True)
    assert scheduled.guide_steps == 12 and ledger['backend_allowance'] == cap
    assert ledger['independent_frontend_counts'] == historic_costs
    direct = replace(scheduled, guidance_transport='direct_ddim_state')
    plain_budget = replace(scheduled, guide_steps=0, local_metric='none')
    baseline = sample(model,None,323,418,plain_budget)
    inputs = []
    eye = torch.eye(323,dtype=torch.float64)

    def energy(x):
        inputs.append(x.detach().numpy().copy())
        return _positive_energy(x)

    result = sample(model,None,323,418,direct,energy=energy,control_jacobian=eye,metric=eye,
                    metric_callback=lambda:(torch.zeros_like(eye),{}))
    first = guidance_indices(direct)[0]
    np.testing.assert_array_equal(inputs[0], baseline['trace'][first]['output'].astype(np.float64))
    assert result['trace'][first]['intervention_space'] == 'ddim_state'
    np.testing.assert_array_equal(result['trace'][first]['output'],result['trace'][first+1]['input'])
    assert len(inputs) <= 36


def test_pareto_choice_ignores_rejected_rows_and_preserves_legacy_choice():
    task=TaskSpec(4.,(PoseConstraint(4.,0,np.zeros(3),np.eye(3)),))

    def row(index, torque, gap, position):
        return dict(index=index,status='PLAN_VALID',validation=dict(status='PLAN_VALID',
           task_errors=[dict(time=4.,tip=0,position_m=position,rotation_rad=0.)], max_nominal_torque_ratio=torque,
           motion_quality=dict(peak_torque_ratio=torque,rms_torque_ratio=torque/2,
                 normalized_acceleration_integral=.01,minimum_clearance_m=gap,
                 maximum_base_translation_m=.01,maximum_base_rotation_rad=.01)))

    best=row(0,.15,.014,.004)
    legacy=row(1,.55,.001,.0001)
    dominated=row(2,.58,.001,.003)
    result=rank([best,legacy,dominated,dict(index=3,status='REJECTED')],task)
    assert result['selected_index']==0 and result['v1_selected_index']==1
    assert result['pareto_indices']==[0,1]


def test_separate_clearance_tradeoff_keeps_both_nondominated_and_ties_by_index():
    task=TaskSpec(4.,(PoseConstraint(4.,0,np.zeros(3),np.eye(3)),))
    values=dict(peak_torque_ratio=.2,rms_torque_ratio=.10,normalized_acceleration_integral=.1,
                minimum_clearance_m=.003,minimum_self_clearance_m=.003,minimum_external_clearance_m=.012,
                maximum_base_translation_m=.01,maximum_base_rotation_rad=.01)
    validation=dict(status='PLAN_VALID',task_errors=[dict(time=4.,tip=0,position_m=.001,rotation_rad=0.)],
                    max_nominal_torque_ratio=.2,motion_quality=values)
    first=dict(index=1,status='PLAN_VALID',validation=validation)
    second=deepcopy(first)
    second['index']=2
    motion=second['validation']['motion_quality']
    motion['minimum_self_clearance_m'],motion['minimum_external_clearance_m']=.012,.003
    rows=[second,first,dict(index=0,status='REJECTED')]
    before=deepcopy(rows)
    scores=rank(rows,task,split_clearance=True)
    assert scores['pareto_indices']==[1,2] and scores['selected_index']==1
    assert rows==before
    assert rank([rows[-1]],task,split_clearance=True)['selected_index'] is None
