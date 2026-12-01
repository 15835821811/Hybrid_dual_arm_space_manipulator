"""M3 learned checkpoint checks. No model-valid planning success is inferred."""
import json
from pathlib import Path
import numpy as np
import torch
import mujoco
from .model_io import load_model,normalize_condition,file_hash
from .model import ConditionalDenoiser
from .diffusion import sample,SamplingBudget
from .trajectory import Boundary,BoundaryCodec,derivative_control_operator
from .contracts import ForcePulse, PoseConstraint, Snapshot
from .conditioning import JOINT_ENDPOINT_SCHEMA
from .temporal import pose_errors
from .robot import Robot
from .physics import DifferentiableTree
from .propagation import Propagator
from .geometry import Geometry
from .orchestration import atomic_json,check_budget


def run(path,config):
    torch.set_num_threads(1);device=config.get('device','cpu')
    model,checkpoint,identity=load_model(config['checkpoint'],device)
    other,_,_=load_model(config['checkpoint'],device)
    torch.manual_seed(92342);unlearned=ConditionalDenoiser(**checkpoint['model_config']).to(device).eval()
    dataset=Path(config['dataset'])
    if file_hash(dataset/'prior.npz')!=checkpoint['dataset_hash']:raise ValueError('LEARNING_CHECK_DATASET_MISMATCH')
    with np.load(dataset/'prior.npz') as stored:data={k:stored[k] for k in stored.files}
    # A multimodal task legitimately repeats its exact condition across paths.
    # A condition intervention must substitute different visible task tokens.
    by_condition={}
    for index in np.flatnonzero(~data['is_train']):
        visible=data['tokens'][index,~data['padding'][index]]
        by_condition.setdefault(visible.tobytes(),int(index))
    available=np.array(list(by_condition.values()),dtype=int)
    manifest=checkpoint['dataset_manifest']
    endpoint_prior=manifest.get('condition_schema')==JOINT_ENDPOINT_SCHEMA
    parents=manifest.get('parents',())
    recipes=[p.get('motion_patterns',()) for p in parents] if parents else [manifest.get('config',{}).get('motion_patterns',())]
    if endpoint_prior:recipes=[('joint_pair',)]
    sources=data.get('source_dataset_index',np.zeros(len(data['group']),dtype=int))
    groups=data.get('source_group',data['group'])
    families=[]
    for source,group in zip(sources,groups):
        recipe=recipes[source]
        families.append(recipe[group%len(recipe)] if recipe else 'legacy')
    exemplars=[]
    for source,recipe in enumerate(recipes):
        source_val=available[sources[available]==source]
        for family in recipe or ('legacy',):
            match=[int(item) for item in source_val if families[item]==family]
            if not match:
                if not parents and recipe:raise ValueError('MISSING_VAL_MOTION_FAMILY')
                continue
            if source:
                # For the supplementary data, exercise a wide excursion from
                # a held-out family that the original prior could not cover.
                match.sort(key=lambda item: float(np.max(abs(data['control'][item]-data['control'][item,:1]))),reverse=True)
            exemplars.append(match[0])
    ids=np.asarray((exemplars+[int(i) for i in available if i not in exemplars])[:5])
    if len(ids)<5:raise ValueError('five VAL conditions required')
    r=Robot();tree=DifferentiableTree(r);geometry=Geometry(r);rows=[];outputs=[];budget=SamplingBudget(steps=60,guide_steps=0)
    from .model_io import bind_free_coordinates
    raw_checkpoint=checkpoint
    for index,item in enumerate(ids):
        check_budget();seed=54200+index
        snapshot=Snapshot(r.model_hash,int(checkpoint['dataset_manifest']['state_mask']),data['initial_state'][item])
        T=float(data['duration'][item]);n=int(checkpoint['dataset_manifest']['control_points'])
        pulses=tuple(ForcePulse(float(token[8])*T,float(token[9])*T,token[5:8])
                     for token in data['tokens'][item] if token[4] and token[27]==1)
        prop=Propagator(tree,snapshot,target_force_pulses=pulses)
        checkpoint=bind_free_coordinates(raw_checkpoint,T)
        bc=[Boundary(0,j,tuple(range(17)),tuple(prop.initial_q if j==0 else prop.initial_v if j==1 else np.zeros(17))) for j in (0,1,2)]
        policy=checkpoint['dataset_manifest'].get('terminal_policy','zero_derivatives')
        if policy=='zero_derivatives':bc.extend(Boundary(T,j,tuple(range(17)),(0.,)*17) for j in (1,2))
        elif policy!='free':raise ValueError('UNSUPPORTED_CHECKPOINT_TERMINAL_POLICY')
        public_task=None
        if endpoint_prior:
            problem=dataset/'families'/f"{data['group'][item]:06d}"/'problem.json'
            public_task=json.loads(problem.read_text(encoding='utf-8'))['task']
        codec=BoundaryCodec(n,17,T,bc,origin=checkpoint['dataset_manifest'].get('boundary_origin','pivot_zero'),
                            parameter_basis=checkpoint['dataset_manifest'].get('parameter_basis','control'),
                            nominal_joint_goal=None if public_task is None else public_task['nominal_joint_goal'])
        condition=normalize_condition(data['tokens'][item:item+1],data['padding'][item:item+1],checkpoint,device)
        result=sample(model,condition,codec.free_dim,seed,budget,mean=checkpoint['mean'],scale=checkpoint['scale'])
        C=codec.decode(result['free']);error=float(np.max(abs(codec.A@C.ravel()-codec.b)))
        np.savez_compressed(path/f'sample_{index}.npz',control=C,free=result['free'],seed=seed,duration=T,
                            initial_noise=result['trace'][0]['input'],task_tokens=data['tokens'][item],initial_state=snapshot.state)
        probe=torch.tensor(result['trace'][20]['input'][None],device=device);t=torch.tensor([500],device=device)
        with torch.no_grad():
            prediction=model(probe,t,condition)
            loaded=other(probe,t,condition)
            changed=dict(tokens=condition['tokens'].clone(),padding_mask=condition['padding_mask'])
            # Keep the codec fixed to isolate the network's response to its condition.
            flag,column=(31,5) if endpoint_prior else (3,9)
            active=(data['tokens'][item,:,flag]>0)&(~data['padding'][item])
            changed['tokens'][0,active,column]+= .03/float(checkpoint['condition_scale'][column])
            conditioned=model(probe,t,changed)
            alternate=ids[(index+1)%len(ids)]
            shuffled=normalize_condition(data['tokens'][alternate:alternate+1],data['padding'][alternate:alternate+1],checkpoint,device)
            scrambled=model(probe,t,shuffled)
            no_learning=unlearned(probe,t,condition)
            original_bias=model.output.bias.detach().clone();model.output.bias.add_(.1)
            intervened=model(probe,t,condition);model.output.bias.copy_(original_bias)
        repeat=None
        if index==0:
            again=sample(other,condition,codec.free_dim,seed,budget,mean=checkpoint['mean'],scale=checkpoint['scale'])
            repeat=float(np.max(abs(again['free']-result['free'])))
        counterfactual=sample(model,changed,codec.free_dim,seed,budget,mean=checkpoint['mean'],scale=checkpoint['scale'])
        alternate_path=codec.decode(counterfactual['free'])
        trajectory_response=float(np.linalg.norm(C-alternate_path))
        grid=np.linspace(0,T,129)
        xs,vs=prop.native_rollout(codec,result['free'],128,grid=grid)
        d=mujoco.MjData(r.model)
        qdd=codec.evaluate(result['free'],grid,2)
        clearance=float('inf');torque=0.
        a,b=r.dof_ids,r.base_dofs
        for i in range(len(grid)):
            d.qpos[:]=xs[i];d.qvel[:]=vs[i];mujoco.mj_forward(r.model,d)
            clearance=min(clearance,geometry.native_scan(d)['minimum'])
            M=r.mass(d);bias=d.qfrc_bias-d.qfrc_passive
            joint_acceleration=r.B@qdd[i]
            base_acceleration=-np.linalg.solve(M[np.ix_(b,b)],M[np.ix_(b,a)]@joint_acceleration+bias[b])
            force=M[np.ix_(a,b)]@base_acceleration+M[np.ix_(a,a)]@joint_acceleration+bias[a]
            torque=max(torque,float(np.max(abs(force)/r.spec.torque_limits)))
        task_error=[]
        for token in data['tokens'][item]:
            if token[3] and token[7]==1 and token[23]==0 and token[24]==0:
                tip=0 if token[5] else 1;body=r.tips[tip];position=d.xpos[body].copy()
                if tip==0:position+=d.xmat[body].reshape(3,3)@np.array([.0475,0,0])
                task_error.append(float(np.linalg.norm(position-token[9:12])))
        if public_task is not None:
            task_error=[pose_errors(r,d,PoseConstraint(**goal))[0] for goal in public_task['poses']]
        row=dict(index=index,seed=seed,free_dim=codec.free_dim,network_calls=result['network_calls'],boundary_residual=error,
                 duration_s=T,motion_family=families[item],source_dataset_index=int(sources[item]),
                 finite=bool(np.isfinite(C).all()),reload_prediction_error=float((prediction-loaded).abs().max()),
                 condition_intervention_norm=float(torch.linalg.vector_norm(prediction-conditioned)),
                 weight_intervention_norm=float(torch.linalg.vector_norm(prediction-intervened)),
                 condition_shuffle_norm=float(torch.linalg.vector_norm(prediction-scrambled)),
                 unlearned_prediction_difference=float(torch.linalg.vector_norm(prediction-no_learning)),
                 same_noise_condition_control_response=trajectory_response,
                 repeat_sampling_error=repeat,endpoint_position_errors_m=task_error,
                 reference_velocity_ratio=float(np.max(abs(derivative_control_operator(n,T,1)@C)/r.spec.planner_velocity_limits)),
                 reference_acceleration_ratio=float(np.max(abs(derivative_control_operator(n,T,2)@C)/r.spec.planner_acceleration_limits)),
                 sampled_native_clearance_m=clearance,sampled_nominal_torque_ratio=torque,native_grid_points=len(grid),
                 basic_q17_bounds=bool(np.all(C>=r.lower)&np.all(C<=r.upper)),model_valid_status='NOT_RUN')
        row['physically_plausible']=row['basic_q17_bounds'] and row['reference_velocity_ratio']<=1 and row['reference_acceleration_ratio']<=1 and clearance>=0 and torque<=.8
        row['passed']=row['finite'] and error<1e-10 and row['reload_prediction_error']==0 and (repeat is None or repeat==0) and all(row[k]>1e-8 for k in ('condition_intervention_norm','weight_intervention_norm','condition_shuffle_norm','unlearned_prediction_difference','same_noise_condition_control_response'))
        rows.append(row);outputs.append(result['free']);atomic_json(path/'progress.json',rows)
    variation=np.std(outputs,axis=0)
    plausible=sum(x['physically_plausible'] for x in rows)
    return dict(passed=all(x['passed'] for x in rows) and float(variation.min())>1e-8 and (not any(recipes) or plausible>=3),
                checkpoint=identity,samples=rows,physically_plausible_samples=plausible,minimum_sample_coordinate_std=float(variation.min()),
                dataset_accepted=checkpoint['dataset_manifest']['accepted'],full_free_dim=len(checkpoint['mean']),boundary_origin=checkpoint['dataset_manifest'].get('boundary_origin','pivot_zero'),
                free_coordinate_schema=checkpoint['dataset_manifest'].get('free_coordinate_schema','physical_position_v1'),
                architecture_status='NOT_RUN',engineering_status='NOT_RUN',learning_benefit_status='NOT_RUN',
                scope='unassisted full-noise sampling, condition intervention, and sampled native physical plausibility')
