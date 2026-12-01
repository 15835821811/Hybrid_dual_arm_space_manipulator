"""Five dimensionless multi-space energies evaluated on the same whole path."""
import numpy as np
import torch
from .physics import tensor
from .trajectory import derivative_control_operator, knots
from .convex_guide import ConvexSupportGuide
from .temporal import pose_errors, target_body, world_goal


def rotation_angle(R):
    vee=torch.stack((R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]))/2
    sine=torch.linalg.vector_norm(vee);cosine=((torch.trace(R)-1)/2).clamp(-1,1)
    if float(cosine.detach())<0 and float(sine.detach())<1e-8:raise ValueError('SO3_PI_NONDIFFERENTIABLE')
    return torch.atan2(sine,cosine)


def hinge(x):return torch.relu(x).square()


def constraint_pressure(x,linear_weight):
    """Squared hinge with a differentiable linear penalty outside a small band."""
    positive=torch.relu(x)
    band=.05
    linear=torch.where(positive<band,positive.square()/(2*band),positive-band/2)
    return positive.square()+linear_weight*linear


def rotation_log(R,angle=None):
    theta=rotation_angle(R) if angle is None else angle
    vee=torch.stack((R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]))/2
    sine=torch.linalg.vector_norm(vee);cosine=(torch.trace(R)-1)/2
    if float(cosine.detach())<-.99:
        # Near pi the antisymmetric part is tiny: normalizing it loses axis
        # derivatives to cancellation. Recover the same signed axis from the
        # symmetric part using its largest diagonal component instead.
        index=int(torch.argmax(torch.diag(R)).detach())
        component=torch.sqrt((R[index,index]-cosine)/(1-cosine))
        axis=torch.stack([component if j==index else (R[index,j]+R[j,index])/(2*(1-cosine)*component) for j in range(3)])
        axis=axis/torch.linalg.vector_norm(axis)
        if float((axis@vee).detach())<0:axis=-axis
        return theta*axis
    ratio=torch.where((sine<1e-5)&(cosine>0),1+sine.square()/6+3*sine**4/40,theta/sine.clamp_min(1e-12))
    return ratio*vee


class MultiSpaceEnergy:
    def __init__(self,propagator,codec,geometry,task,intervals=32,buffer=.002,torque_fraction=.8,collect_task_residual=False,collision_aggregation='pair_mean',joint_peak_penalty=False,task_objective='center_squared',planning_margins=None,*,max_collision_step_s=None,motion_quality=False):
        if codec.duration!=task.duration:raise ValueError('time contract mismatch')
        def pulse_identity(items):return [(p.start,p.end,tuple(p.peak_force)) for p in items]
        if pulse_identity(getattr(propagator,'target_force_pulses',()))!=pulse_identity(task.target_force_pulses):raise ValueError('PROPAGATOR_TASK_FORCE_MISMATCH')
        self.p,self.codec,self.geometry,self.task=propagator,codec,geometry,task
        self.grid=np.unique(np.r_[np.linspace(0,task.duration,intervals+1),knots(codec.n)*task.duration,[x.time for x in task.poses],
                                 [t for x in task.intervals for t in (x.start,x.end)],
                                 [t for x in task.target_force_pulses for t in (x.start,(x.start+x.end)/2,x.end)]])
        self.interval_indices=[np.flatnonzero((self.grid>=x.start)&(self.grid<=x.end)) for x in task.intervals]
        self.collision_extra=np.empty(0)
        if max_collision_step_s is not None:
            if not hasattr(propagator,'target_motion'):
                raise ValueError('COLLISION_ONLY_REFINEMENT_REQUIRES_REDUCED_PROPAGATION')
            subdivisions=np.ceil(np.diff(self.grid)/max_collision_step_s).astype(int)
            self.collision_extra=np.concatenate([
                np.linspace(left,right,n+1)[1:-1]
                for left,right,n in zip(self.grid[:-1],self.grid[1:],subdivisions)])
        union=np.r_[self.grid,self.collision_extra]
        self.collision_order=np.argsort(union)
        self.collision_grid=union[self.collision_order]
        self.task_count=len(task.poses)+len(task.intervals)
        if task.intervals and collect_task_residual:raise ValueError('INTERVAL_TASK_METRIC_NOT_IMPLEMENTED')
        self.buffer,self.torque_fraction=buffer,torque_fraction
        self.motion_quality=motion_quality
        self.weights=dict(task=1.,collision=1.,joint=1.,actuator=1.,smoothness=1e-3)
        self.collision_guide=ConvexSupportGuide(geometry)
        self.collect_task_residual=collect_task_residual;self.last_task_residual=None
        if collision_aggregation not in ('pair_mean','pair_mean_plus_max','pair_mean_plus_max_time_peak','violation_norm'):raise ValueError('unknown collision aggregation')
        self.collision_aggregation=collision_aggregation
        self.joint_peak_penalty=joint_peak_penalty
        self.derivative_operators=tuple(derivative_control_operator(codec.n, codec.duration, order) for order in (1,2))
        spec=propagator.robot.spec
        self.derivative_limits=(spec.planner_velocity_limits,spec.planner_acceleration_limits)
        if task_objective not in ('center_squared','tolerance_squared_hinge','tolerance_violation_norm'):raise ValueError('unknown task objective')
        self.task_objective=task_objective
        self.set_planning_margins(planning_margins)

    def set_planning_margins(self,margins=None):
        # Guide-only reserves: never mutate TaskSpec, robot limits or validator.
        values=dict(task_tolerance_fraction=1.,derivative_limit_fraction=1.,configuration_limit_fraction=1.)
        if margins is not None:
            if set(margins)-set(values):raise ValueError('unknown planning margin')
            values.update(margins)
        if any(not np.isfinite(v) or not 0<v<=1 for v in values.values()):raise ValueError('invalid planning margin fraction')
        self.planning_margins=values

    def refined_collision_states(self,z,qpos):
        """Use analytic joints and interpolate the propagated floating pose."""
        r=self.p.robot
        times=self.collision_extra
        right=np.searchsorted(self.grid,times)
        left=right-1
        fraction=tensor((times-self.grid[left])/(self.grid[right]-self.grid[left]))[:,None]
        start=qpos[left][:,r.base_qpos]
        end=qpos[right][:,r.base_qpos]
        position=torch.lerp(start[:,:3],end[:,:3],fraction)
        qa,qb=start[:,3:],end[:,3:]
        qb=torch.where((qa*qb).sum(dim=1,keepdim=True)<0,-qb,qb)
        orientation=torch.nn.functional.normalize(torch.lerp(qa,qb,fraction),dim=1)
        state=qpos[left].index_copy(1,torch.as_tensor(r.base_qpos,dtype=torch.long),torch.cat((position,orientation),dim=1))
        joints=self.codec.evaluate(z,times)@self.p.tree.B.T
        state=state.index_copy(1,torch.as_tensor(r.qpos_ids,dtype=torch.long),joints)
        target,_=self.p.target_motion.sample(times)
        return state.index_copy(1,torch.as_tensor(self.p.target_motion.qpos_ids),tensor(target))

    def collision_penalty(self,gaps):
        penalties=hinge((self.buffer-gaps)/self.buffer)
        if self.collision_aggregation=='violation_norm':
            return penalties.mean()+torch.linalg.vector_norm(penalties,ord=4)
        return penalties.mean()+(penalties.max() if self.collision_aggregation!='pair_mean' else 0.)

    def evaluate(self,z,return_path=False):
        out=self.p.rollout(self.codec,z,grid=self.grid);tree=self.p.tree;r=self.p.robot
        capture_metric=getattr(self,'capture_metric_state',False) and torch.is_grad_enabled()
        if capture_metric:
            self.last_metric_qpos=out['qpos'].detach().cpu().numpy().copy()
        task=z.sum()*0;task_obligations=[];collision=[];actuator=[];drive_violations=[];smooth=[];raw=[];minima=[]
        support_pairs=0
        task_residuals=[];interval_values=[[] for _ in self.task.intervals]
        target_id=target_body(r)
        task_fraction=self.planning_margins['task_tolerance_fraction']
        tolerance_loss=self.task_objective!='center_squared'
        def task_violation(value):
            error=value-task_fraction
            return constraint_pressure(error,.25) if self.task_objective=='tolerance_violation_norm' else hinge(error)
        derivative_fraction=self.planning_margins['derivative_limit_fraction']
        configuration_reserve=.5*(1-self.planning_margins['configuration_limit_fraction'])
        b,a=r.base_dofs,r.dof_ids
        batched=None
        if getattr(tree,'use_batched_path_physics',False):
            batched=tree.path_kinematics_actuation(out['qpos'],out['velocity'],out['qdd'])
        for i,t in enumerate(self.grid):
            x,v=out['qpos'][i],out['velocity'][i]
            k=tree.kinematics(x,v) if batched is None else {name:value[i] for name,value in batched[0].items()}
            gaps=self.collision_guide.gaps(k);minima.append(gaps.min())
            support_pairs+=self.collision_guide.last_query['support_pairs']
            collision.append(self.collision_penalty(gaps))
            if batched is None:
                M=tree.mass(x,k);h=tree.inverse(x,v,torch.zeros_like(v),k)
                aa=tree.B@out['qdd'][i]
                ab=-torch.linalg.solve(M[b[:,None],b],M[b[:,None],a]@aa+h[b])
                tau=M[a[:,None],b]@ab+M[a[:,None],a]@aa+h[a]
            else:tau=batched[1][i]
            raw.append(tau)
            drive_limit=tensor(r.spec.torque_limits)*self.torque_fraction
            drive=hinge(tau.abs()/drive_limit-1)
            drive_violations.append(drive)
            actuator.append(drive.mean())
            if 'feedback_raw_torque' in out:
                feedback=hinge(out['feedback_raw_torque'][i].abs()/drive_limit-1)
                drive_violations.append(feedback)
                actuator[-1]=actuator[-1]+feedback.mean()
            smooth.append(out['qdd'][i].square().mean())
            for target in self.task.poses:
                if target.time != t:continue
                body=r.tips[target.tip];pos=k['position'][body]
                if target.tip==0:pos=pos+k['rotation'][body]@tensor([.0475,0,0])
                goal_p,goal_r=world_goal(target,k['position'],k['rotation'],target_id,tensor)
                obligation=task.new_zeros(())
                if target.position_enabled:
                    residual=(pos-goal_p)/target.position_tolerance
                    obligation=obligation+(task_violation(torch.linalg.vector_norm(residual)) if tolerance_loss else residual.square().sum())
                    # The preconditioner retains the raw target Jacobian even
                    # inside tolerance; it is a metric, not the loss gradient.
                    if self.collect_task_residual:task_residuals.append(residual)
                if target.rotation_enabled:
                    R=goal_r.T@k['rotation'][body];angle=rotation_angle(R)
                    normalized=angle/target.rotation_tolerance
                    obligation=obligation+(task_violation(normalized) if tolerance_loss else normalized**2)
                    if self.collect_task_residual:task_residuals.append(rotation_log(R,angle)/target.rotation_tolerance)
                task_obligations.append(obligation)
                task=task+obligation
            for j,interval in enumerate(self.task.intervals):
                if not interval.start<=t<=interval.end:continue
                goal_p,goal_r=world_goal(interval,k['position'],k['rotation'],target_id,tensor)
                body=r.tips[interval.tip];pos=k['position'][body];rot=k['rotation'][body]
                if interval.tip==0:pos=pos+rot@tensor([.0475,0,0])
                value=z.sum()*0
                if interval.position_enabled:
                    e=torch.linalg.vector_norm(pos-goal_p)/interval.position_tolerance
                    value=value+(task_violation(e) if tolerance_loss else e.square())
                if interval.rotation_enabled:
                    e=rotation_angle(goal_r.T@rot)/interval.rotation_tolerance
                    value=value+(task_violation(e) if tolerance_loss else e.square())
                interval_values[j].append(value)
        if len(self.collision_extra):
            def pose_only(x):
                kinematics=tree.kinematics(x)
                return kinematics['position'],kinematics['rotation']
            extra_states=self.refined_collision_states(z,out['qpos'])
            if capture_metric:
                self.last_metric_qpos=torch.cat((out['qpos'],extra_states))[self.collision_order].detach().numpy().copy()
            positions,rotations=torch.vmap(pose_only)(extra_states)
            for position,rotation in zip(positions,rotations):
                gaps=self.collision_guide.gaps(dict(position=position,rotation=rotation))
                minima.append(gaps.min())
                support_pairs+=self.collision_guide.last_query['support_pairs']
                collision.append(self.collision_penalty(gaps))
        collision=torch.stack(collision)[self.collision_order]
        for interval,indices,values in zip(self.task.intervals,self.interval_indices,interval_values):
            penalties=torch.stack(values)
            # An interval requires every instant to satisfy the contract.
            # Preserve integrated pressure but do not dilute a local violation
            # with the rest of a long, already satisfactory hold.
            obligation=torch.trapezoid(penalties,tensor(self.grid[indices]))/(interval.end-interval.start)+penalties.max()
            task_obligations.append(obligation)
            task=task+obligation
        q=out['q']
        joint=hinge((tensor(r.lower)-q)/(tensor(r.upper-r.lower))).mean(-1)+hinge((q-tensor(r.upper))/tensor(r.upper-r.lower)).mean(-1)
        controls=self.codec.decode(z)
        derivative_penalties=[hinge((tensor(D)@controls).abs()/tensor(limits)-derivative_fraction)
                              for D,limits in zip(self.derivative_operators,self.derivative_limits)]
        limited=r.model.jnt_limited[r.joints].astype(bool);limits=r.model.jnt_range[r.joints][limited]
        qa=q@tree.B.T
        control_span=.05*tensor(r.upper-r.lower)
        control_penalties=[constraint_pressure((tensor(r.lower)-controls)/control_span+configuration_reserve/.05,.5),
                           constraint_pressure((controls-tensor(r.upper))/control_span+configuration_reserve/.05,.5)]
        if limited.any():
            span=tensor(limits[:,1]-limits[:,0]);actual=qa[:,limited]
            joint=joint+hinge((tensor(limits[:,0])-actual)/span).mean(-1)+hinge((actual-tensor(limits[:,1]))/span).mean(-1)
            mapped=(controls@tree.B.T)[:,limited]
            control_penalties.extend([constraint_pressure((tensor(limits[:,0])-mapped)/(.05*span)+configuration_reserve/.05,.5),
                                      constraint_pressure((mapped-tensor(limits[:,1]))/(.05*span)+configuration_reserve/.05,.5)])
        actual_violation=None;actual_peaks=[]
        if 'actual_q67' in out:
            aq=out['actual_q67']@tensor(r.Bplus.T)
            actual_violation=hinge((tensor(r.lower)-aq)/tensor(r.upper-r.lower)).mean(-1)+hinge((aq-tensor(r.upper))/tensor(r.upper-r.lower)).mean(-1)
            av=out['actual_v67'];aa=out['actual_a67']
            actual_violation=actual_violation+hinge(av.abs()/tensor(abs(r.B)@r.spec.planner_velocity_limits)-derivative_fraction).mean(-1)+hinge(aa.abs()/tensor(abs(r.B)@r.spec.planner_acceleration_limits)-derivative_fraction).mean(-1)
            actual_peaks=[hinge((tensor(r.lower)-aq)/tensor(r.upper-r.lower)).max(),hinge((aq-tensor(r.upper))/tensor(r.upper-r.lower)).max(),
                hinge(av.abs()/tensor(abs(r.B)@r.spec.planner_velocity_limits)-derivative_fraction).max(),
                hinge(aa.abs()/tensor(abs(r.B)@r.spec.planner_acceleration_limits)-derivative_fraction).max(),
                hinge((av@tensor(r.Bplus.T)).abs()/tensor(r.spec.planner_velocity_limits)-derivative_fraction).max(),
                hinge((aa@tensor(r.Bplus.T)).abs()/tensor(r.spec.planner_acceleration_limits)-derivative_fraction).max()]
            if limited.any():
                actual_violation=actual_violation+hinge((tensor(limits[:,0])-out['actual_q67'][:,limited])/span).mean(-1)+hinge((out['actual_q67'][:,limited]-tensor(limits[:,1]))/span).mean(-1)
                actual_peaks.extend([hinge((tensor(limits[:,0])-out['actual_q67'][:,limited])/span).max(),hinge((out['actual_q67'][:,limited]-tensor(limits[:,1]))/span).max()])
            joint=joint+actual_violation
        time=tensor(self.grid)
        def integral(values):return torch.trapezoid(torch.stack(values) if isinstance(values,list) else values,time)/self.task.duration
        collision_mean=torch.trapezoid(collision,tensor(self.collision_grid))/self.task.duration
        terms=dict(task=task/self.task_count,collision=collision_mean,joint=integral(joint),actuator=integral(actuator),smoothness=integral(smooth))
        if self.task_objective=='tolerance_violation_norm':
            terms['task']=terms['task']+torch.linalg.vector_norm(torch.stack(task_obligations),ord=4)
        # Every violating coefficient contributes, including simultaneous peaks
        # on different spans. The independent validator uses the same hull.
        terms['joint']=terms['joint']+sum(v.sum()/self.codec.dof for v in derivative_penalties)
        if self.joint_peak_penalty:
            terms['joint']=terms['joint']+torch.linalg.vector_norm(torch.cat([v.flatten() for v in control_penalties]),ord=4)
        if self.collision_aggregation=='pair_mean_plus_max_time_peak':
            # Collision freedom is required throughout the path. A brief deep
            # penetration must not vanish in a long otherwise safe interval.
            terms['collision']=terms['collision']+collision.max()
        if self.collision_aggregation=='violation_norm':
            terms['collision']=terms['collision']+torch.linalg.vector_norm(collision,ord=4)
        terms['actuator']=terms['actuator']+torch.linalg.vector_norm(torch.cat(drive_violations),ord=4)
        if self.joint_peak_penalty:
            # Keep the original time average, but do not let one violated
            # joint/knot vanish among safe coordinates or a long duration.
            peaks=[hinge((tensor(r.lower)-q)/tensor(r.upper-r.lower)).max(),
                   hinge((q-tensor(r.upper))/tensor(r.upper-r.lower)).max(),
                   *(v.max() for v in derivative_penalties)]
            if limited.any():peaks.extend([hinge((tensor(limits[:,0])-actual)/span).max(),hinge((actual-tensor(limits[:,1]))/span).max()])
            terms['joint']=terms['joint']+torch.stack(peaks).max()
            if actual_violation is not None:terms['joint']=terms['joint']+torch.stack(actual_peaks).max()
        terms['total']=sum(self.weights[k]*v for k,v in terms.items())
        if self.motion_quality:
            acceleration = integral((out['qdd']/tensor(r.spec.planner_acceleration_limits)).square().mean(1))
            load = torch.stack(raw).abs()/tensor(r.spec.torque_limits)
            mean_load = integral(load.square().mean(1))
            peak_load = load.square().max()
            clearance = torch.stack(minima)[self.collision_order]
            clearance_loss = (1 - (clearance/.015).clamp(0., 1.)).square()
            clearance_loss = torch.trapezoid(clearance_loss, tensor(self.collision_grid)) / self.task.duration
            base = out['qpos'][:, r.base_qpos]
            base_translation = ((base[:, :3]-base[0, :3])/.10).square().sum(1)
            alignment = (base[:, 3:] @ base[0, 3:]).square().clamp(max=1.)
            base_rotation = (1-alignment) / np.sin(np.deg2rad(6.))**2
            terms['feasibility'] = sum(self.weights[k]*terms[k] for k in ('task', 'collision', 'joint', 'actuator'))
            terms['quality'] = (.40*acceleration + .35*(.5*mean_load+.5*peak_load)
                                + .10*clearance_loss + .15*integral(base_translation+base_rotation))
        self.last_task_residual=(torch.cat(task_residuals)*np.sqrt(self.weights['task']/len(self.task.poses))) if task_residuals else None
        self.last_diagnostics=dict(grid_points=len(self.grid),all_eligible_pairs=len(self.geometry.pairs),
                                   collision_aggregation=self.collision_aggregation,
                                   joint_peak_penalty=self.joint_peak_penalty,
                                   task_objective=self.task_objective,planning_margins=dict(self.planning_margins),
                                   interval_aggregation='time_mean_plus_max',
                                   support_pair_evaluations=support_pairs,broadphase_pair_evaluations=len(self.collision_grid)*len(self.geometry.pairs),
                                   mass_evaluations=out.get('prediction_steps',0)+2*len(self.grid) if 'prediction_steps' in out else 3*len(self.grid)-1,
                                   mass_evaluation_scope='forward_only_excludes_AD_recomputation',
                                   minimum_proxy_gap=float(torch.stack(minima).min().detach()),
                                   maximum_raw_torque_ratio=float((torch.stack(raw).abs()/tensor(r.spec.torque_limits)).max().detach()))
        if return_path:return terms,dict(**out,raw_torque=torch.stack(raw),collision_time=self.collision_grid,proxy_minimum=torch.stack(minima)[self.collision_order])
        return terms

    def native_evaluate(self,z):
        """Independent native scalar oracle for finite differences/verification.

        Never used as a finite-difference gradient backend in the planner.
        """
        import mujoco
        p=self.p;r=p.robot;m=r.model;g=self.geometry
        xs,vs=p.native_rollout(self.codec,z,len(self.grid)-1,grid=self.grid)
        q=self.codec.evaluate(z,self.grid);qdd=self.codec.evaluate(z,self.grid,2)
        task=0.;task_obligations=[];coll=[];act=[];drive_violations=[];actual_q67=[];actual_v67=[];actual_a67=[];a,b=r.dof_ids,r.base_dofs;d=mujoco.MjData(m)
        interval_values=[[] for _ in self.task.intervals]
        full_state=getattr(p,'prediction_mode',None)=='full_state'
        task_fraction=self.planning_margins['task_tolerance_fraction']
        tolerance_loss=self.task_objective!='center_squared'
        derivative_fraction=self.planning_margins['derivative_limit_fraction']
        configuration_reserve=.5*(1-self.planning_margins['configuration_limit_fraction'])
        def h(x):return np.maximum(x,0)**2
        def pressure(x,weight):
            positive=np.maximum(x,0)
            band=.05
            return positive**2+weight*np.where(positive<band,positive**2/(2*band),positive-band/2)
        def task_violation(value):
            error=value-task_fraction
            return pressure(error,.25) if self.task_objective=='tolerance_violation_norm' else h(error)
        def collision_penalty():
            distances=self.collision_guide.numpy_gaps(d.geom_xpos[g.ids],d.geom_xmat[g.ids].reshape(-1,3,3))
            penalties=h((self.buffer-distances)/self.buffer)
            if self.collision_aggregation=='violation_norm':
                return penalties.mean()+np.linalg.norm(penalties,ord=4)
            return penalties.mean()+(penalties.max() if self.collision_aggregation!='pair_mean' else 0.)
        for i,t in enumerate(self.grid):
            d.qpos[:]=xs[i];d.qvel[:]=vs[i];mujoco.mj_forward(m,d)
            M=r.mass(d);bias=d.qfrc_bias-d.qfrc_passive;aa=r.B@qdd[i]
            ab=-np.linalg.solve(M[np.ix_(b,b)],M[np.ix_(b,a)]@aa+bias[b])
            tau=M[np.ix_(a,b)]@ab+M[np.ix_(a,a)]@aa+bias[a]
            drive_limit=r.spec.torque_limits*self.torque_fraction
            drive=h(abs(tau)/drive_limit-1)
            drive_violations.append(drive)
            act.append(drive.mean())
            if full_state:
                index=min(int(np.floor(t/p.dt+1e-10)),len(p.last_native_prediction['raw'])-2)
                feedback=p.last_native_prediction['raw'][index]
                feedback_violation=h(abs(feedback)/drive_limit-1)
                drive_violations.append(feedback_violation)
                act[-1]+=feedback_violation.mean()
                # Compare the guide's declared contact-free equation. mj_forward
                # qacc includes contact reactions for intermediate penetrating
                # iterates; those belong to native execution, not this oracle.
                from .forcing import generalized_forces
                force=generalized_forces(r,self.task.target_force_pulses,np.array([t]))[0]
                force[a]+=np.clip(feedback,-r.spec.torque_limits,r.spec.torque_limits)
                acceleration=np.linalg.solve(M,force-bias)
                actual_q67.append(d.qpos[r.qpos_ids].copy());actual_v67.append(d.qvel[r.dof_ids].copy());actual_a67.append(acceleration[a].copy())
            coll.append(collision_penalty())
            for target in self.task.poses:
                if t!=target.time:continue
                position_error,rotation_error=pose_errors(r,d,target)
                obligation=0.
                if target.position_enabled:
                    normalized=position_error/target.position_tolerance
                    obligation+=task_violation(normalized) if tolerance_loss else normalized**2
                if target.rotation_enabled:
                    normalized=rotation_error/target.rotation_tolerance
                    obligation+=task_violation(normalized) if tolerance_loss else normalized**2
                task_obligations.append(obligation)
                task+=obligation
            for j,interval in enumerate(self.task.intervals):
                if not interval.start<=t<=interval.end:continue
                position_error,rotation_error=pose_errors(r,d,interval)
                value=0.
                if interval.position_enabled:
                    e=position_error/interval.position_tolerance
                    value+=task_violation(e) if tolerance_loss else e**2
                if interval.rotation_enabled:
                    e=rotation_error/interval.rotation_tolerance
                    value+=task_violation(e) if tolerance_loss else e**2
                interval_values[j].append(value)
        if len(self.collision_extra):
            for x in self.refined_collision_states(tensor(z),tensor(xs)).numpy():
                d.qpos[:]=x
                mujoco.mj_kinematics(m,d)
                coll.append(collision_penalty())
        coll=np.asarray(coll)[self.collision_order]
        for interval,indices,values in zip(self.task.intervals,self.interval_indices,interval_values):
            obligation=np.trapz(values,self.grid[indices])/(interval.end-interval.start)+np.max(values)
            task_obligations.append(obligation)
            task+=obligation
        joint=h((r.lower-q)/(r.upper-r.lower)).mean(-1)+h((q-r.upper)/(r.upper-r.lower)).mean(-1)
        controls=self.codec.decode(z)
        derivative_penalties=[h(abs(D@controls)/limits-derivative_fraction)
                              for D,limits in zip(self.derivative_operators,self.derivative_limits)]
        limited=m.jnt_limited[r.joints].astype(bool);limits=m.jnt_range[r.joints][limited];qa=q@r.B.T
        control_span=.05*(r.upper-r.lower)
        control_penalties=[pressure((r.lower-controls)/control_span+configuration_reserve/.05,.5),
                           pressure((controls-r.upper)/control_span+configuration_reserve/.05,.5)]
        if limited.any():
            span=limits[:,1]-limits[:,0];actual=qa[:,limited]
            joint+=h((limits[:,0]-actual)/span).mean(-1)+h((actual-limits[:,1])/span).mean(-1)
            mapped=(controls@r.B.T)[:,limited]
            control_penalties.extend([pressure((limits[:,0]-mapped)/(.05*span)+configuration_reserve/.05,.5),
                                      pressure((mapped-limits[:,1])/(.05*span)+configuration_reserve/.05,.5)])
        actual_violation=None;actual_peaks=[]
        if full_state:
            aq67=np.asarray(actual_q67);aq=aq67@r.Bplus.T;av=np.asarray(actual_v67);aa=np.asarray(actual_a67)
            actual_violation=h((r.lower-aq)/(r.upper-r.lower)).mean(-1)+h((aq-r.upper)/(r.upper-r.lower)).mean(-1)
            actual_violation+=h(abs(av)/(abs(r.B)@r.spec.planner_velocity_limits)-derivative_fraction).mean(-1)+h(abs(aa)/(abs(r.B)@r.spec.planner_acceleration_limits)-derivative_fraction).mean(-1)
            actual_peaks=[h((r.lower-aq)/(r.upper-r.lower)).max(),h((aq-r.upper)/(r.upper-r.lower)).max(),
                h(abs(av)/(abs(r.B)@r.spec.planner_velocity_limits)-derivative_fraction).max(),
                h(abs(aa)/(abs(r.B)@r.spec.planner_acceleration_limits)-derivative_fraction).max(),
                h(abs(av@r.Bplus.T)/r.spec.planner_velocity_limits-derivative_fraction).max(),
                h(abs(aa@r.Bplus.T)/r.spec.planner_acceleration_limits-derivative_fraction).max()]
            if limited.any():
                actual_violation+=h((limits[:,0]-aq67[:,limited])/span).mean(-1)+h((aq67[:,limited]-limits[:,1])/span).mean(-1)
                actual_peaks.extend([h((limits[:,0]-aq67[:,limited])/span).max(),h((aq67[:,limited]-limits[:,1])/span).max()])
            joint+=actual_violation
        def integral(v):return float(np.trapz(v,self.grid)/self.task.duration)
        collision_mean=float(np.trapz(coll,self.collision_grid)/self.task.duration)
        terms=dict(task=task/self.task_count,collision=collision_mean,joint=integral(joint),actuator=integral(act),smoothness=integral((qdd**2).mean(-1)))
        if self.task_objective=='tolerance_violation_norm':
            terms['task']+=float(np.linalg.norm(task_obligations,ord=4))
        terms['joint']+=sum(v.sum()/self.codec.dof for v in derivative_penalties)
        if self.joint_peak_penalty:
            terms['joint']+=float(np.linalg.norm(np.concatenate([v.ravel() for v in control_penalties]),ord=4))
        if self.collision_aggregation=='pair_mean_plus_max_time_peak':terms['collision']+=float(np.max(coll))
        if self.collision_aggregation=='violation_norm':terms['collision']+=float(np.linalg.norm(coll,ord=4))
        terms['actuator']+=float(np.linalg.norm(np.concatenate(drive_violations),ord=4))
        if self.joint_peak_penalty:
            peaks=[np.max(h((r.lower-q)/(r.upper-r.lower))),np.max(h((q-r.upper)/(r.upper-r.lower))),
                   *(v.max() for v in derivative_penalties)]
            if limited.any():peaks.extend([np.max(h((limits[:,0]-actual)/span)),np.max(h((actual-limits[:,1])/span))])
            terms['joint']+=max(peaks)
            if actual_violation is not None:terms['joint']+=float(max(actual_peaks))
        terms['total']=sum(self.weights[k]*v for k,v in terms.items())
        return terms

    def native_task_residual(self,z):
        """Independent native FK/SciPy SO(3) oracle for Jacobian calibration."""
        import mujoco
        from scipy.spatial.transform import Rotation
        r=self.p.robot;d=mujoco.MjData(r.model)
        target_id=target_body(r)
        xs,vs=self.p.native_rollout(self.codec,z,len(self.grid)-1,grid=self.grid)
        residual=[]
        for i,t in enumerate(self.grid):
            for target in self.task.poses:
                if target.time!=t:continue
                d.qpos[:]=xs[i];mujoco.mj_kinematics(r.model,d)
                body=r.tips[target.tip];R=d.xmat[body].reshape(3,3);pos=d.xpos[body].copy()
                if target.tip==0:pos+=R@np.array([.0475,0,0])
                goal_p,goal_r=world_goal(target,d.xpos,d.xmat.reshape(-1,3,3),target_id)
                if target.position_enabled:residual.extend((pos-goal_p)/target.position_tolerance)
                if target.rotation_enabled:residual.extend(Rotation.from_matrix(goal_r.T@R).as_rotvec()/target.rotation_tolerance)
        return np.asarray(residual)*np.sqrt(self.weights['task']/len(self.task.poses))
