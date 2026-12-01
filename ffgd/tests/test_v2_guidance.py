from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from ffgd.contracts import PoseConstraint, TaskSpec
from ffgd.diffusion import SamplingBudget, build_guidance_step, guidance_indices, sample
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
