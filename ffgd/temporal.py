"""Public interval semantics, independent of scenario, waypoint number or seed.

Target-frame requests are transformed by predicted/actual target body state.
Condition tokens use a declared free-body prediction, never future observations.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from dataclasses import replace
from .contracts import PoseConstraint


def target_body(robot):
    joint=robot.model.joint(robot.spec.target_free_joint_name)
    return int(robot.model.jnt_bodyid[joint.id])


def world_goal(request,positions,rotations,body,as_array=np.asarray):
    position,rotation=as_array(request.position),as_array(request.rotation)
    if request.frame=='world':return position,rotation
    return positions[body]+rotations[body]@position,rotations[body]@rotation


def pose_errors(robot,data,request):
    """Native tip/target errors at the state's already evaluated kinematics."""
    rotations=data.xmat.reshape(-1,3,3)
    goal_pos,goal_rot=world_goal(request,data.xpos,rotations,target_body(robot))
    tip=robot.tips[request.tip]
    position=data.xpos[tip].copy()
    if request.tip==0:position+=rotations[tip]@np.array([.0475,0,0])
    return (float(np.linalg.norm(position-goal_pos)),
            float(Rotation.from_matrix(goal_rot.T@rotations[tip]).magnitude()))


def interpolate_qpos(robot,times,qpos,t):
    """Read-only physical-state interpolation for non-grid task timestamps."""
    if t<times[0] or t>times[-1]:raise ValueError('TASK_TIME_OUTSIDE_RECORDED_STATES')
    right=min(int(np.searchsorted(times,t)),len(times)-1);left=max(0,right-1)
    if times[right]==t:return qpos[right].copy(),0.
    dt=times[right]-times[left];alpha=0. if dt==0 else (t-times[left])/dt
    x=(1-alpha)*qpos[left]+alpha*qpos[right]
    # Slerp every free/ball quaternion; linear position/hinge interpolation.
    for joint in range(robot.model.njnt):
        typ=robot.model.jnt_type[joint];qa=int(robot.model.jnt_qposadr[joint])
        if typ not in (mujoco.mjtJoint.mjJNT_FREE,mujoco.mjtJoint.mjJNT_BALL):continue
        adr=qa+3 if typ==mujoco.mjtJoint.mjJNT_FREE else qa
        a=qpos[left,adr:adr+4];b=qpos[right,adr:adr+4]
        if np.dot(a,b)<0:b=-b
        cosine=np.clip(a@b,-1.,1.);angle=np.arccos(cosine)
        value=(1-alpha)*a+alpha*b if angle<1e-7 else (np.sin((1-alpha)*angle)*a+np.sin(alpha*angle)*b)/np.sin(angle)
        x[adr:adr+4]=value/np.linalg.norm(value)
    return x,float(dt)


def condition_poses(robot,snapshot,task):
    """World-pose anchors for the v1 network; physical costs keep all intervals."""
    result=list(task.poses)
    for interval in task.intervals:
        for time in (interval.start,(interval.start+interval.end)/2,interval.end):
            result.append(PoseConstraint(time,interval.tip,interval.position,interval.rotation,interval.position_tolerance,
                                         interval.rotation_tolerance,interval.position_enabled,interval.rotation_enabled,interval.frame))
    relative=[i for i,pose in enumerate(result) if pose.frame=='target']
    if relative:
        from .propagation import TargetMotion
        motion=TargetMotion(robot,robot.restore(snapshot),task.target_force_pulses)
        target,_=motion.sample([result[i].time for i in relative])
        rotations=Rotation.from_quat(target[:,[4,5,6,3]]).as_matrix()
        for j,i in enumerate(relative):
            position,rotation=world_goal(result[i],target[:,:3],rotations,j)
            result[i]=replace(result[i],frame='world',position=position,rotation=rotation)
    return tuple(sorted(result,key=lambda p:(p.time,p.tip,tuple(p.position),tuple(p.rotation.ravel()))))


def inspect_intervals(robot,task,times,qpos):
    """Independent native FK at every supplied state inside each interval.

    Off-grid endpoints use an explicit interpolation, with its maximum temporal
    bracket reported. No interval is reduced to arrival-only acceptance.
    """
    if not task.intervals:return []
    times=np.asarray(times);qpos=np.asarray(qpos);r=robot;m=r.model;d=mujoco.MjData(m)
    reports=[]
    for interval in task.intervals:
        grid=np.unique(np.r_[interval.start,times[(times>=interval.start)&(times<=interval.end)],interval.end])
        complete=bool(times[0]<=interval.start and times[-1]>=interval.end)
        maximum_p=maximum_r=bracket=0.;worst_p=worst_r=None
        for t in grid:
            if not times[0]<=t<=times[-1]:continue
            d.qpos[:],dt=interpolate_qpos(r,times,qpos,t)
            mujoco.mj_kinematics(m,d)
            pe,re=pose_errors(r,d,interval)
            if pe>=maximum_p:maximum_p=pe;worst_p=float(t)
            if re>=maximum_r:maximum_r=re;worst_r=float(t)
            bracket=max(bracket,float(dt))
        reports.append(dict(start=interval.start,end=interval.end,tip=interval.tip,frame=interval.frame,samples=len(grid),
            maximum_position_m=maximum_p,maximum_rotation_rad=maximum_r,worst_position_time=worst_p,worst_rotation_time=worst_r,
            endpoint_interpolation_bracket_s=bracket,complete=complete,
            passed=complete and (not interval.position_enabled or maximum_p<=interval.position_tolerance) and (not interval.rotation_enabled or maximum_r<=interval.rotation_tolerance),
            scope='NATIVE_GRID_INTERVAL_WITH_INTERPOLATED_ENDPOINTS_NOT_CONTINUOUS_PROOF'))
    return reports
