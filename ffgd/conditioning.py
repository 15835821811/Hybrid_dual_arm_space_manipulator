"""Versioned public conditions for joint endpoint and workspace priors."""
import numpy as np


CONDITION_SCHEMA='initial_state_timed_poses_v1_scene_in_physics'
TASK_CONDITION_SCHEMA='initial_state_task_intervals_v2_scene_in_physics'
JOINT_ENDPOINT_SCHEMA='joint_endpoints_v3_workspace_in_physics'


def encode_condition(robot,snapshot,task,momentum,include_scene=False,*,schema=CONDITION_SCHEMA):
    # The first-version prior is trained without external obstacles. Appending
    # unseen obstacle tokens at inference activates untrained input columns.
    # Scene geometry instead enters the full denoising energy and native gates.
    # Explicit True exists only for diagnosis of the previous schema mismatch.
    d=robot.restore(snapshot);q=robot.Bplus@d.qpos[robot.qpos_ids];v=robot.Bplus@d.qvel[robot.dof_ids]
    if schema==JOINT_ENDPOINT_SCHEMA:
        if task.nominal_joint_goal is None:raise ValueError('NOMINAL_JOINT_GOAL_REQUIRED')
        if include_scene:raise ValueError('JOINT_ENDPOINT_CONDITION_DOES_NOT_ENCODE_SCENE')
        tokens=np.zeros((4,32),dtype=np.float32)
        tokens[0,0]=1;tokens[0,5:22]=q;tokens[0,22]=task.duration
        tokens[1,1]=1;tokens[1,5:22]=v
        tokens[2,2]=1;tokens[2,5:12]=d.qpos[robot.base_qpos];tokens[2,12:18]=momentum
        tokens[2,18:24]=d.qvel[robot.base_dofs]
        tokens[3,31]=1;tokens[3,5:22]=task.nominal_joint_goal-q;tokens[3,22]=task.duration
        return tokens
    if schema not in (CONDITION_SCHEMA,TASK_CONDITION_SCHEMA):
        raise ValueError('UNKNOWN_CONDITION_SCHEMA')
    boxes=robot.scene.boxes if include_scene else ()
    from .temporal import condition_poses
    full_task=schema==TASK_CONDITION_SCHEMA
    poses=task.poses if full_task else condition_poses(robot,snapshot,task)
    intervals=task.intervals if full_task else ()
    requests=(*poses,*intervals)
    environment_tokens=1+len(task.target_force_pulses) if full_task else 0
    tokens=np.zeros((3+len(requests)+len(boxes)+environment_tokens,32),dtype=np.float32)
    tokens[0,0]=1;tokens[0,5:22]=q;tokens[0,22]=task.duration
    tokens[1,1]=1;tokens[1,5:22]=v
    tokens[2,2]=1;tokens[2,5:12]=d.qpos[robot.base_qpos];tokens[2,12:18]=momentum
    tokens[2,18:24]=d.qvel[robot.base_dofs]
    tokens[2,24]=np.linalg.norm(d.qpos[robot.qpos_ids]-robot.B@q)
    tokens[2,25]=np.linalg.norm(d.qvel[robot.dof_ids]-robot.B@v)
    for row,p in enumerate(requests,3):
        is_interval=row-3>=len(poses)
        time=p.start if is_interval else p.time
        tokens[row,3]=1;tokens[row,5+p.tip]=1;tokens[row,7:9]=[time/task.duration,task.duration]
        tokens[row,9:12]=p.position;tokens[row,12:18]=p.rotation[:,:2].T.ravel()
        tokens[row,18:22]=[p.position_tolerance,p.rotation_tolerance,float(p.position_enabled),float(p.rotation_enabled)]
        if full_task:
            tokens[row,22:25]=[(p.end if is_interval else time)/task.duration,float(is_interval),float(p.frame=='target')]
    for row,box in enumerate(boxes,3+len(requests)):
        tokens[row,4]=1;tokens[row,5:8]=box.center;tokens[row,8:11]=box.half_size
        tokens[row,11:17]=box.rotation[:,:2].T.ravel()
    if full_task:
        row=3+len(requests)+len(boxes)
        target=robot.model.joint(robot.spec.target_free_joint_name)
        qpos,dof=int(target.qposadr[0]),int(target.dofadr[0])
        tokens[row,4]=tokens[row,26]=1
        tokens[row,5:12]=d.qpos[qpos:qpos+7];tokens[row,12:18]=d.qvel[dof:dof+6]
        for i,pulse in enumerate(task.target_force_pulses,row+1):
            tokens[i,4]=tokens[i,27]=1
            tokens[i,5:8]=pulse.peak_force;tokens[i,8:10]=[pulse.start/task.duration,pulse.end/task.duration]
    return tokens
