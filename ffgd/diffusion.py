"""Guided DDIM on every free scalar; no sampling-after repair stage.

Network and physics alternate. Provenance preserves the actual network inputs,
clean estimates and guided estimates for counterfactual/sentinel checks.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
import torch


LOW_NOISE_SIGMA = .20


@dataclass(frozen=True)
class SamplingBudget:
    steps: int = 60
    guide_steps: int = 18
    updates_per_step: int = 1
    line_trials: int = 2
    step_size: float = .01
    max_update_norm: float = .1
    max_control_change: float = .02
    step_rule: str = 'constant'
    acceleration_metric_weight: float = 0.
    task_metric: bool = False
    jacobian_batch_size: int = 1
    max_step_coefficient: float | None = None
    rejection_backoff: bool = False
    guidance_transport: str = 'reconstruct_noise'
    line_rule: str = 'halving'
    local_metric: str = 'none'
    balance_terms: bool = False
    trust_region: str = 'normalized'
    low_noise_points: int = 0
    correct_late_constraint_conflicts: bool = False
    guidance_placement: str = 'late'
    feasibility_first: bool = False

    def __post_init__(self):
        if not 1<=self.steps<=1000 or not 0<=self.guide_steps<=self.steps:raise ValueError('invalid DDIM schedule')
        if not 1<=self.updates_per_step<=3 or not 1<=self.line_trials<=2:raise ValueError('invalid guidance budget')
        if self.guide_steps and (self.step_size<=0 or self.max_update_norm<=0 or self.max_control_change<=0):raise ValueError('invalid guidance scale')
        if self.step_rule not in ('constant','polyak') or self.acceleration_metric_weight<0:raise ValueError('invalid guidance rule/metric')
        if not 1<=self.jacobian_batch_size<=12:raise ValueError('invalid Jacobian VJP batch size')
        if self.max_step_coefficient is not None and (not np.isfinite(self.max_step_coefficient) or self.max_step_coefficient<=0):raise ValueError('invalid step coefficient cap')
        if type(self.rejection_backoff) is not bool:raise ValueError('invalid rejection backoff')
        if self.guidance_transport not in ('reconstruct_noise','retain_network_noise','direct_ddim_state'):raise ValueError('invalid guidance transport')
        if self.line_rule not in ('halving','quadratic_rejection'):raise ValueError('invalid bounded line rule')
        if self.local_metric not in ('none','instantaneous_multispace'):raise ValueError('invalid local guidance metric')
        if self.task_metric and self.local_metric!='none':raise ValueError('select one task curvature implementation')
        if type(self.balance_terms) is not bool:raise ValueError('invalid term balancing flag')
        if self.trust_region not in ('normalized','control','late_control'):raise ValueError('invalid trust region space')
        if type(self.low_noise_points) is not int or not 0<=self.low_noise_points<self.steps:
            raise ValueError('invalid low-noise DDIM allocation')
        if self.low_noise_points and self.steps-self.low_noise_points<2:
            raise ValueError('low-noise allocation requires both DDIM endpoints')
        if type(self.correct_late_constraint_conflicts) is not bool:
            raise ValueError('invalid late constraint conflict flag')
        if self.correct_late_constraint_conflicts and (not self.balance_terms or self.trust_region!='late_control'):
            raise ValueError('late conflict correction requires term balancing and the late control metric')
        if self.guidance_placement not in ('late', 'distributed_mid', 'mixed'):
            raise ValueError('invalid guidance placement')
        if self.feasibility_first and self.balance_terms:
            raise ValueError('Select a single feasibility priority rule')


def ddim_schedule(steps, low_noise_points, alpha):
    """Insert declared low-noise nodes while preserving the original schedule."""
    schedule=np.rint(np.linspace(999,0,steps-low_noise_points)).astype(int)
    if low_noise_points:
        domain=np.flatnonzero((1-alpha.numpy())<=LOW_NOISE_SIGMA**2)
        for _ in range(low_noise_points):
            separation=np.abs(domain[:,None]-schedule[None,:]).min(axis=1)
            best=int(np.argmax(separation))
            if separation[best]==0:raise ValueError('low-noise DDIM grid is exhausted')
            schedule=np.sort(np.r_[schedule,domain[best]])[::-1]
    return schedule


def balanced_gradient(terms,variable,weights,metric_factor,*,correct_conflicts=False):
    """Limit dominance among active, dimensionless terms in the step metric."""
    names=tuple(weights)
    active=[i for i,name in enumerate(names) if name!='smoothness' and float(terms[name].detach())*weights[name]>.01]
    if len(active)<2:
        return torch.autograd.grad(terms['total'],variable)[0],None,None
    weighted=torch.stack([terms[name]*weights[name] for name in names])
    cotangents=torch.eye(len(names),dtype=variable.dtype,device=variable.device)
    gradients=torch.autograd.grad(weighted,variable,grad_outputs=cotangents,is_grads_batched=True)[0]
    preconditioned=gradients if metric_factor is None else torch.cholesky_solve(gradients.T,metric_factor).T
    norms=(gradients*preconditioned).sum(dim=1).clamp_min(0).sqrt()
    reference=norms[active].median().clamp_min(1e-12)
    factors=torch.ones_like(norms)
    factors[active]=(8*reference/norms[active].clamp_min(1e-12)).clamp(.2,1.)
    uncoupled=factors.clone()
    if correct_conflicts:
        gram=gradients@preconditioned.T
        for index in active:
            descent=gram@factors
            self_descent=gram[index,index]
            if descent[index]<0 and self_descent>1e-12:
                increase=(.5-descent[index]/self_descent).clamp(max=2.)
                coupled=gram[active,index]
                other_descent=descent[active]
                protected=(coupled<0)&(other_descent>0)
                if protected.any():
                    limit=.9*other_descent[protected]/-coupled[protected]
                    increase=torch.minimum(increase,limit.min())
                factors[index]+=increase
    effective={name:weights[name]*float(factor) for name,factor in zip(names,factors)}
    diagnostics={name:dict(norm=float(norm),factor=float(factor),conflict_adjustment=float(adjustment))
                 for name,norm,factor,adjustment in zip(names,norms,factors,factors-uncoupled)}
    return factors@gradients,effective,diagnostics


def rejected_trial_scale(before,after,directional_delta,scale,rule):
    """Choose the next already-budgeted trial; never evaluates an energy.

    E(s) is approximated by E(0)-s*g.delta+c*s*s. Only a rejected
    observation is used, and the next trial is at most half as large.
    Native energy acceptance remains authoritative for nonsmooth costs.
    """
    if rule=='halving':return scale*.5
    if rule!='quadratic_rejection':raise ValueError('invalid bounded line rule')
    denominator=2*(after-before+scale*directional_delta)
    if not np.isfinite(denominator) or not np.isfinite(directional_delta) or directional_delta<=0 or denominator<=0:
        return scale*.5
    proposed=directional_delta*scale*scale/denominator
    return float(np.clip(proposed,.05*scale,.5*scale))


def sampling_schedule(budget):
    """Return the noise grid shared by guided and unguided sampling."""
    alpha=torch.cumprod(1-torch.linspace(.0001,.02,1000,dtype=torch.float64),0)
    schedule=ddim_schedule(budget.steps,budget.low_noise_points,alpha)
    if len(set(schedule))!=budget.steps:raise ValueError('schedule contains duplicate network calls')
    return alpha,schedule


def guidance_indices(budget):
    count, steps = budget.guide_steps, budget.steps
    if not count:
        return ()
    if budget.guidance_placement == 'late':
        return tuple(range(steps-count, steps))
    late = (count+1)//2 if budget.guidance_placement == 'mixed' else 0
    middle = count-late
    if middle:
        stop = min(max(int(.72*steps), middle)-1, steps-late-1)
        start = min(int(.25*steps), stop-middle+1)
        distributed = np.rint(np.linspace(start, stop, middle)).astype(int).tolist()
    else:
        distributed = []
    selected = tuple(distributed + list(range(steps-late, steps)))
    if len(set(selected)) != count or min(selected) < 0:
        raise ValueError('Could not place the declared guidance updates')
    return selected


def network_prediction(model, state, time_index, condition, alpha):
    with torch.no_grad():
        velocity = model(state[None], torch.tensor([time_index], device=state.device), condition)[0]
    signal, sigma = float(torch.sqrt(alpha[time_index])), float(torch.sqrt(1-alpha[time_index]))
    return signal*state-sigma*velocity, signal, sigma


def ddim_transition(state, clean, guided, signal, sigma, next_alpha, transport):
    decomposition = guided if transport == 'reconstruct_noise' else clean
    residual = (state-signal*decomposition)/sigma
    following = next_alpha**.5 * guided + (1-next_alpha)**.5 * residual
    gain = next_alpha**.5 - (1-next_alpha)**.5 * signal/sigma if transport == 'reconstruct_noise' else next_alpha**.5
    error = float(torch.max(abs(state-signal*decomposition-sigma*residual)))
    return following, gain, error


def directional_pullback(previous_clean, delivered_delta, next_clean, control_jacobian):
    adjustment = delivered_delta
    observed = next_clean-(previous_clean+delivered_delta)
    if control_jacobian is not None:
        adjustment = control_jacobian @ adjustment
        observed = control_jacobian @ observed
    squared = float(adjustment @ adjustment)
    if squared <= 1.e-16:
        return None
    return float(-(adjustment @ observed)/squared)


def build_guidance_step(budget,energy,mean,scale,control_jacobian=None,metric=None,metric_callback=None,*,count_query=None):
    """Prepare one bounded physical update block independently of the network."""
    free_dim=len(scale)
    if budget.guide_steps and energy is None:raise ValueError('missing physical energy')
    if budget.local_metric!='none' and metric_callback is None:raise ValueError('missing declared local metric callback')
    if budget.balance_terms and budget.guide_steps and not hasattr(energy,'weights'):
        raise ValueError('term balancing requires declared energy weights')
    if budget.trust_region!='normalized' and budget.guide_steps and control_jacobian is None:
        raise ValueError('control trust region requires the physical control Jacobian')
    metric_factor=None if metric is None else torch.linalg.cholesky(metric)
    late_metric=None
    if budget.trust_region=='late_control':
        identity=torch.eye(free_dim,dtype=scale.dtype)
        normalized_metric=identity if metric is None else metric
        late_metric=normalized_metric-identity+torch.diag(scale.square()/scale.square().mean())

    def step(guided,index,s):
        updates=[];step_terms=None
        # A rejection bound belongs to this physical subproblem. The next
        # network update changes the clean state and refreshes its metric;
        # carrying a stale cap across it can consume the remaining budget
        # merely recovering a previous step size. Keep backoff within the
        # current step, with the same trust caps and bounded native trials.
        feedback_cap=None
        use_late_metric=late_metric is not None and s<=LOW_NOISE_SIGMA
        base_metric=late_metric if use_late_metric else metric
        step_metric_factor=torch.linalg.cholesky(late_metric) if use_late_metric else metric_factor
        control_trust=budget.trust_region=='control' or use_late_metric
        trust_radius=.60 if use_late_metric else budget.max_update_norm
        metric_diagnostics=None
        local_metric_diagnostics=None
        for update in range(budget.updates_per_step):
            variable=guided.detach().requires_grad_()
            terms=energy(mean+scale*variable)
            if step_terms is None:step_terms={name:float(value.detach()) for name,value in terms.items()}
            if budget.local_metric!='none' and update==0:
                import time
                metric_start=time.perf_counter()
                if count_query is not None:
                    count_query('local_metric_refreshes')
                addition,local_metric_diagnostics=metric_callback()
                if addition.shape!=(free_dim,free_dim) or not torch.isfinite(addition).all():raise ValueError('INVALID_LOCAL_METRIC')
                regularizer=torch.eye(free_dim,dtype=variable.dtype) if base_metric is None else base_metric
                step_metric_factor=torch.linalg.cholesky(regularizer+addition)
                local_metric_diagnostics=dict(local_metric_diagnostics,refresh_step=index,refresh_update=0,seconds=time.perf_counter()-metric_start)
            if budget.task_metric and update==0:
                # Refresh at every guided noise level, reuse only within its
                # bounded (at most three) updates. Full physical gradient is
                # preconditioned; no free variable or constraint is removed.
                from .guidance_metric import residual_jacobian
                import time
                metric_start=time.perf_counter()
                J=residual_jacobian(getattr(energy,'task_residual',None),variable,batch_size=budget.jacobian_batch_size)
                regularizer=torch.eye(free_dim,dtype=variable.dtype) if base_metric is None else base_metric
                local_metric=regularizer+J.T@J
                step_metric_factor=torch.linalg.cholesky(local_metric)
                singular=torch.linalg.svdvals(J)
                metric_diagnostics=dict(refresh_step=index,residual_dimension=len(J),full_free_dimension=free_dim,
                                        condition=float(torch.linalg.cond(local_metric)),jacobian_singular_values=singular.tolist(),
                                        seconds=time.perf_counter()-metric_start)
            merit = 'total'
            if budget.feasibility_first:
                if 'feasibility' not in terms or 'quality' not in terms:
                    raise ValueError('Priority guidance requires feasibility and quality energies')
                merit = 'feasibility' if float(terms['feasibility'].detach()) > 1.e-10 else 'quality'
            if count_query is not None:
                count_query('full_energy_gradients')
            if budget.balance_terms:
                grad,effective_weights,balance=balanced_gradient(terms,variable,energy.weights,step_metric_factor,
                    correct_conflicts=use_late_metric and budget.correct_late_constraint_conflicts)
            else:
                grad=torch.autograd.grad(terms[merit],variable)[0]
                effective_weights=balance=None
            conflict_adjusted=balance is not None and any(x['conflict_adjustment']>0 for x in balance.values())
            total=terms[merit] if effective_weights is None else sum(terms[name]*w for name,w in effective_weights.items())
            if not torch.isfinite(grad).all() or not torch.isfinite(terms['total']):raise ValueError('NONFINITE_GUIDANCE')
            direction=grad if step_metric_factor is None else torch.cholesky_solve(grad[:,None],step_metric_factor).squeeze(1)
            directional_descent=float(grad@direction)
            coefficient=budget.step_size
            if budget.step_rule=='polyak':
                # All five energies are nonnegative. Their common lower bound
                # zero supplies a conservative energy-scaled step, with the
                # same two bounded acceptance trials as constant guidance.
                coefficient*=max(float(total.detach()),0.)/max(directional_descent,1e-30)
            uncapped_coefficient=coefficient
            if budget.max_step_coefficient is not None:coefficient=min(coefficient,budget.max_step_coefficient)
            if budget.rejection_backoff and feedback_cap is not None:coefficient=min(coefficient,feedback_cap)
            delta=coefficient*direction
            trust_delta=control_jacobian@delta if control_trust else delta
            norm_factor=min(1.,trust_radius/max(float(torch.linalg.vector_norm(trust_delta)),1e-30))
            delta=delta*norm_factor
            effective_coefficient=coefficient*norm_factor
            before=float(total.detach());accepted=False;after=before;chosen=0.
            physical_change=None
            if control_jacobian is not None:
                physical_change=float(torch.max(abs(control_jacobian@delta)))
                factor=min(1.,budget.max_control_change/max(physical_change,1e-30));delta=delta*factor;physical_change*=factor
                effective_coefficient*=factor
            diagnostics=dict(getattr(energy,'diagnostics',{}))
            step=1.;trial_evaluations=[]
            directional_delta=float(grad@delta)
            for trial in range(budget.line_trials):
                proposal=(guided-step*delta).detach()
                with torch.no_grad():after_terms=energy(mean+scale*proposal)
                trial_value=(float(after_terms[merit]) if effective_weights is None else
                             sum(float(after_terms[name])*w for name,w in effective_weights.items()))
                trial_evaluations.append(dict(scale=step,energy=trial_value if np.isfinite(trial_value) else None))
                guarded = not budget.feasibility_first or float(after_terms['feasibility']) <= max(float(terms['feasibility'].detach()), 1.e-10)
                if np.isfinite(trial_value) and trial_value<=before and guarded:
                    guided=proposal;after=trial_value;accepted=True;chosen=step;break
                if trial+1<budget.line_trials:
                    step=rejected_trial_scale(before,trial_value,directional_delta,step,budget.line_rule)
                    if conflict_adjusted and budget.line_rule=='quadratic_rejection':
                        step*=.5
            # Spend only the next ALREADY budgeted update on a smaller
            # physical step instead of repeating an identical rejection.
            # Carry the scalar within this candidate, never across seeds.
            # Use the effective coefficient after both trust caps: merely
            # halving the uncapped Polyak scale can repeat the same delta.
            previous_feedback_cap=feedback_cap
            if budget.rejection_backoff:
                if not accepted:feedback_cap=effective_coefficient*step*.5
                elif feedback_cap is not None:feedback_cap=2.*effective_coefficient*chosen
            updates.append(dict(gradient_norm=float(torch.linalg.vector_norm(grad)),before=before,after=after,accepted=accepted,
                                preconditioned_gradient_norm=float(torch.linalg.vector_norm(direction)),directional_descent=directional_descent,step_coefficient=coefficient,step_rule=budget.step_rule,
                                uncapped_step_coefficient=uncapped_coefficient,
                                effective_step_coefficient=effective_coefficient,
                                feedback_cap_before=previous_feedback_cap,feedback_cap_after=feedback_cap,
                                feedback_scope='current_denoising_step',
                                line_rule=budget.line_rule,trial_evaluations=trial_evaluations,
                                line_scale=chosen,trials=trial+1,terms={n:float(value.detach()) for n,value in terms.items()},
                                terms_after={n:float(value.detach()) for n,value in (after_terms if accepted else terms).items()},
                                proposed_maximum_control_change=physical_change,
                                accepted_maximum_control_change=physical_change*chosen if physical_change is not None else None,diagnostics=diagnostics))
            updates[-1]['task_metric']=metric_diagnostics
            updates[-1]['local_metric']=local_metric_diagnostics
            updates[-1]['term_gradient_balance']=balance
            updates[-1]['constraint_conflict_adjusted']=conflict_adjusted
            updates[-1]['trust_region']='control' if control_trust else 'normalized'
            if budget.feasibility_first:
                updates[-1]['priority_merit'] = merit
        return guided,updates,step_terms

    return step


def sample(model,condition,free_dim,seed,budget,energy=None,mean=None,scale=None,observer=None,control_jacobian=None,audit_inactive_energy=False,metric=None,metric_callback=None,physical_coordinate_scale=None,count_query=None):
    """One candidate, exactly the requested network calls; never adds seeds."""
    device=next(model.parameters()).device
    generator=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn(free_dim,generator=generator,device=device,dtype=torch.float32)
    if observer:observer('initial',x.detach().cpu().numpy())
    alpha,schedule=sampling_schedule(budget)
    mean=torch.zeros(free_dim,dtype=torch.float64) if mean is None else torch.as_tensor(mean,dtype=torch.float64)
    scale=torch.ones(free_dim,dtype=torch.float64) if scale is None else torch.as_tensor(scale,dtype=torch.float64)
    if mean.shape!=(free_dim,) or scale.shape!=(free_dim,) or bool((scale<=0).any()):raise ValueError('invalid reversible scaler')
    if physical_coordinate_scale is None:
        guide_mean, guide_scale, guide_jacobian = mean, scale, control_jacobian
    else:
        if not np.isfinite(physical_coordinate_scale) or physical_coordinate_scale <= 0. or control_jacobian is None:
            raise ValueError('Invalid shared physical coordinate scale')
        guide_mean = torch.zeros_like(mean)
        guide_scale = torch.full_like(scale, physical_coordinate_scale)
        guide_jacobian = (control_jacobian/scale[None, :])*physical_coordinate_scale
    guide_step=build_guidance_step(budget,energy,guide_mean,guide_scale,guide_jacobian,metric,metric_callback,count_query=count_query)
    planned_guidance=set(guidance_indices(budget))
    trace=[];calls=0
    direct = budget.guidance_transport == 'direct_ddim_state'
    v2_diagnostics = budget.feasibility_first or direct or budget.guidance_placement != 'late'
    previous = None
    model.eval()
    for index,k in enumerate(schedule):
        input_x=x.detach().clone()
        if observer:observer('before_step',dict(index=index,noise_level=int(k),input=input_x.cpu().numpy()))
        clean,a,s=network_prediction(model,x,k,condition,alpha)
        calls+=1
        original=clean.detach().cpu().double()
        updates=[]
        active=index in planned_guidance
        next_alpha=float(alpha[schedule[index+1]]) if index+1<len(schedule) else 1.
        if v2_diagnostics:
            unguided,_,unguided_error = ddim_transition(x,clean,clean,a,s,next_alpha,'retain_network_noise')
        intervention = unguided.detach().cpu().double() if direct else original
        guided = intervention.clone()
        step_terms=None
        if not active and audit_inactive_energy:
            if energy is None:raise ValueError('missing energy for inactive-step audit')
            with torch.no_grad():diagnostic=energy(mean+scale*guided)
            if not all(torch.isfinite(v) for v in diagnostic.values()):raise ValueError('NONFINITE_ENERGY_AUDIT')
            step_terms={name:float(value) for name,value in diagnostic.items()}
        if active:
            update_sigma = float(np.sqrt(1.-next_alpha)) if direct else s
            if physical_coordinate_scale is None:
                guided,updates,step_terms=guide_step(guided,index,update_sigma)
            else:
                physical = (mean+scale*guided)/physical_coordinate_scale
                updated,updates,step_terms=guide_step(physical,index,update_sigma)
                guided = guided+(physical_coordinate_scale/scale)*(updated-physical)
        gc=guided.to(device=device,dtype=x.dtype)
        if direct:
            x=gc
            gain=1.
            decomposition_error=unguided_error
        else:
            x,gain,decomposition_error=ddim_transition(x,clean,gc,a,s,next_alpha,budget.guidance_transport)
        if not torch.isfinite(x).all():raise ValueError('NONFINITE_SAMPLE')
        trace.append(dict(index=index,noise_level=int(k),input=input_x.cpu().numpy(),clean=original.numpy(),guided=guided.detach().numpy(),
                          output=x.detach().cpu().numpy(),active=active,updates=updates,
                          energies_before_guidance=step_terms,energy_status='MEASURED' if step_terms is not None else 'NOT_RUN',
                          guidance_transport=budget.guidance_transport,
                          decomposition_reference='guided_clean' if budget.guidance_transport=='reconstruct_noise' else 'network_clean',
                          clean_to_next_state_gain=gain,decomposition_error=decomposition_error))
        if v2_diagnostics:
            pullback = None if previous is None else directional_pullback(*previous, original, control_jacobian)
            delivered = next_alpha**.5 * (x-unguided).detach().cpu().double()
            previous = (original, delivered) if active else None
            trace[-1].update(intervention_space='ddim_state' if direct else 'predicted_clean',
                             intervention_changed=not torch.equal(intervention.float(), guided.float()),
                             prior_pullback_fraction=pullback)
        if observer:observer('completed_step',trace[-1])
    return dict(free=(mean+scale*x.detach().cpu().double()).numpy(),seed=seed,network_calls=calls,trace=trace,
                post_sampling_trajectory_repair_calls=0,initial_noise_hash=hashlib.sha256(trace[0]['input'].tobytes()).hexdigest())
