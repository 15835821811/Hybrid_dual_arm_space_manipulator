"""Render recorded MuJoCo states with synchronized paths and physical metrics."""
from pathlib import Path

import mujoco
import numpy as np

from ffgd.contracts import Snapshot
from ffgd.execution import refine_physics
from ffgd.problem_io import load_problem
from ffgd.v2.hints import TIP_OFFSET
from ffgd.v2.history import read_json
from ffgd_v2_paper import _figure_settings


def _arm_chain(model, tip, base):
    order = []
    body = tip
    while body != base:
        order.append(body)
        body = int(model.body_parentid[body])
    return [base,*reversed(order)]


def render_saved_execution(execution, output):
    source = Path(execution)
    provenance = read_json(source/'provenance.json')
    robot, initial, task, problem = load_problem(Path(provenance['planning_directory'])/'problem.json')
    robot, initial = refine_physics(robot, initial, provenance['physics_substeps'])
    if robot.model_hash != provenance['execution_model_hash']:
        raise ValueError('Visualization received a different native model')
    with np.load(source/'execution.npz', allow_pickle=False) as recorded:
        arrays = {name:recorded[name] for name in ('states','mask','physics_dt','base_pose','clearance','raw_torque','ctrl')}
    states = arrays['states']
    t = np.arange(len(states))*float(arrays['physics_dt'])
    sample_times = np.r_[np.arange(0.,t[-1],1./30.),t[-1]]
    sampled = np.unique(np.clip(np.searchsorted(t,sample_times),0,len(t)-1))
    chains = [_arm_chain(robot.model, tip, robot.base_body) for tip in robot.tips]
    chains_over_time = [[],[]]
    for index in sampled:
        data = robot.restore(Snapshot(robot.model_hash,int(arrays['mask']),states[index]))
        mujoco.mj_forward(robot.model,data)
        for arm, ids in enumerate(chains):
            x = data.xpos[ids].copy()
            if arm == 0:
                x = np.vstack((x,x[-1]+data.xmat[ids[-1]].reshape(3,3)@TIP_OFFSET))
            chains_over_time[arm].append(x)
    chains_over_time = [np.asarray(view) for view in chains_over_time]
    plt = _figure_settings()
    output.mkdir(parents=True,exist_ok=True)
    poses = [(request.tip,np.asarray(request.position)) for request in task.poses if request.frame=='world']
    colors=['#007d83','#2d4a86']
    headings=['Continuum arm','Rigid arm']
    path_figure = plt.figure(figsize=(6.2,4.5),layout='constrained')
    ax = path_figure.add_subplot(111,projection='3d')
    for arm, trajectory in enumerate(chains_over_time):
        ax.plot(*trajectory[:,-1].T,color=colors[arm],label=headings[arm],linewidth=1.6)
        ax.plot(*trajectory[0].T,color=colors[arm],alpha=.32,linewidth=1.)
        ax.plot(*trajectory[-1].T,color=colors[arm],alpha=.82,linewidth=1.)
    tip_index = [0,0]
    for arm, goal in poses:
        tip_index[arm] += 1
        ax.scatter(*goal,color=colors[arm],s=22,marker='x')
        if len(poses)>2 and arm==0:
            ax.text(*goal,f'  W{tip_index[arm]}',fontsize=7)
    for obstacle in (*robot.scene.boxes,*robot.scene.spheres):
        ax.scatter(*obstacle.center,color='#c17a3d',alpha=.75,s=11)
    ax.set(xlabel='World x (m)',ylabel='World y (m)',zlabel='World z (m)')
    ax.legend(frameon=False,loc='upper left')
    geometry_file = output/'world_motion.pdf'
    path_figure.savefig(geometry_file)
    plt.close(path_figure)
    metric, axes=plt.subplots(3,1,sharex=True,figsize=(6.1,5.),layout='constrained')
    b=arrays['base_pose']
    axes[0].plot(t[:len(b)],1000*np.linalg.norm(b[:,:3]-b[0,:3],axis=1),color=colors[0],linewidth=1.5)
    axes[0].set_ylabel('Base drift (mm)')
    rotation=axes[0].twinx()
    angle=np.rad2deg(2*np.arccos(np.abs(b[:,3:]@b[0,3:]).clip(0.,1.)))
    rotation.plot(t[:len(b)],angle,color=colors[1],linestyle='--',linewidth=1.)
    rotation.set_ylabel('Base rotation (deg)')
    axes[1].plot(t[:len(arrays['clearance'])],1000*arrays['clearance'],color='#7b4d16',linewidth=1.2)
    axes[1].set_ylabel('Clearance (mm)')
    axes[1].axhline(0,color='#777777',linewidth=.6,linestyle='--')
    for key, label, color in (('raw_torque','Commanded',colors[1]),('ctrl','Applied','#c76a28')):
        value=np.max(np.abs(arrays[key])/robot.spec.torque_limits,axis=1)
        axes[2].plot(t[:len(value)],value,color=color,linewidth=1.1,label=label)
    axes[2].set(xlabel='Native simulation time (s)',ylabel='Peak torque ratio')
    axes[2].legend(frameon=False,ncols=2)
    metrics_file=output/'native_metrics.pdf'
    metric.savefig(metrics_file)
    plt.close(metric)

    from matplotlib.animation import FFMpegWriter
    animation=plt.figure(figsize=(7.0,4.5),layout='constrained')
    view=animation.add_subplot(111,projection='3d')
    whole=np.vstack([chain.reshape(-1,3) for chain in chains_over_time])
    center=.5*(whole.min(axis=0)+whole.max(axis=0))
    span=max(.12, float(np.ptp(whole,axis=0).max())/2.)
    view.set(xlim=(center[0]-span,center[0]+span), ylim=(center[1]-span,center[1]+span),
             zlim=(center[2]-span,center[2]+span),xlabel='World x (m)',ylabel='World y (m)',zlabel='World z (m)')
    view.set_box_aspect((1,1,1))
    lines=[view.plot([],[],[],color=color,linewidth=2.,label=label)[0] for color,label in zip(colors,headings)]
    trails=[view.plot([],[],[],color=color,alpha=.35,linewidth=1.)[0] for color in colors]
    for arm, goal in poses:
        view.scatter(*goal,color=colors[arm],marker='x',s=17)
    for obstacle in (*robot.scene.boxes,*robot.scene.spheres):
        view.scatter(*obstacle.center,color='#c17a3d',s=12,alpha=.7)
    view.legend(frameon=False,loc='upper right')
    title=animation.suptitle('')
    movie=output/'native_motion.mp4'
    writer=FFMpegWriter(fps=30,metadata={'title':problem['id'],'comment':'Recorded MuJoCo states with native forward kinematics'})
    with writer.saving(animation,str(movie),120):
        for index, saved_frame in enumerate(sampled):
            for arm, trajectory in enumerate(chains_over_time):
                lines[arm].set_data_3d(*trajectory[index].T)
                trails[arm].set_data_3d(*trajectory[:index+1,-1].T)
            title.set_text(f'Recorded execution    t = {t[saved_frame]:.3f} s')
            writer.grab_frame()
    plt.close(animation)
    return [geometry_file,metrics_file,movie]
