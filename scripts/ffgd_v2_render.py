"""Render recorded MuJoCo states with synchronized paths and physical metrics."""
from pathlib import Path

import mujoco
import numpy as np

from ffgd.contracts import Snapshot
from ffgd.execution import refine_physics
from ffgd.orchestration import atomic_json
from ffgd.problem_io import load_problem
from ffgd.v2.hints import TIP_OFFSET
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_v2_paper import _figure_settings


def _arm_chain(model, tip, base):
    order = []
    body = tip
    while body != base:
        order.append(body)
        body = int(model.body_parentid[body])
    return [base,*reversed(order)]


def _recorded_time(arrays):
    dt, duration = float(arrays['physics_dt']), float(arrays['duration'])
    if not np.isfinite((dt,duration)).all() or min(dt,duration)<=0:
        raise ValueError('Invalid time grid in native trace')
    planned = round(duration/dt)
    steps = len(arrays['ctrl'])
    if (abs(planned*dt-duration)>1e-10 or not 0<steps<=planned or len(arrays['raw_torque'])!=steps
            or any(len(arrays[name])!=steps+1 for name in ('states','base_pose','clearance','tracking_q67'))):
        raise ValueError('Native trace does not describe a consistent sequence of recorded inputs and states')
    return np.arange(steps+1)*dt, steps, planned


def _scene_view(ax, points):
    ax.set(xlabel='World x (m)',ylabel='World y (m)',zlabel='World z (m)')
    middle=.5*(points.min(axis=0)+points.max(axis=0))
    half_width=max(.12,float(np.ptp(points,axis=0).max())*.54)
    ax.set(xlim=(middle[0]-half_width,middle[0]+half_width),ylim=(middle[1]-half_width,middle[1]+half_width),
           zlim=(middle[2]-half_width,middle[2]+half_width))
    ax.set_box_aspect((1,1,1))
    ax.locator_params(axis='both', nbins=5)


def check_recorded_render(files, execution):
    receipts = [path for path in map(Path,files) if path.name=='recorded_render.json']
    if not receipts:
        return
    if len(receipts)!=1:
        raise ValueError('Native visualization has multiple source receipts')
    receipt=receipts[0]
    record=read_json(receipt)
    trace=Path(execution['execution_run'])/execution['recorded_trace']
    inputs,outputs=record['inputs_sha256'],record['outputs_sha256']
    observed=(record['recorded_trace'],record['recorded_steps'],record['planned_steps'])
    expected=(execution['recorded_trace'],execution['execution_steps'],execution['planned_steps'])
    if (record.get('schema')!='ffgd_v2_recorded_render_v1' or observed!=expected
            or record['partial_horizon']!=(execution['execution_steps']<execution['planned_steps'])
            or inputs.get(str(trace))!=execution['execution_sha256']
            or set(outputs)!={str(path) for path in map(Path,files) if path!=receipt}):
        raise ValueError(f'Native visualization differs from the registered trace or generated files: {receipt}')
    for path,expected_hash in {**inputs,**outputs}.items():
        check_digest(path,expected_hash)


def render_saved_execution(execution, output, *, recorded_trace='execution.npz'):
    source = Path(execution)
    output = Path(output)
    if recorded_trace not in ('execution.npz', 'execution_partial.npz'):
        raise ValueError(f'Unknown native trace archive: {recorded_trace}')
    provenance_file = source/'provenance.json'
    trace_file = source/recorded_trace
    provenance = read_json(provenance_file)
    problem_file = Path(provenance['planning_directory'])/'problem.json'
    robot, initial, task, problem = load_problem(problem_file)
    robot, initial = refine_physics(robot, initial, provenance['physics_substeps'])
    if robot.model_hash != provenance['execution_model_hash']:
        raise ValueError('Visualization received a different native model')
    with np.load(trace_file, allow_pickle=False) as recorded:
        arrays = {name:recorded[name] for name in ('states','mask','physics_dt','duration','base_pose','clearance',
                                                   'raw_torque','ctrl','tracking_q67')}
    states = arrays['states']
    t, steps, planned = _recorded_time(arrays)
    partial = steps < planned
    dataset_split=problem.get('split')
    simulation='MuJoCo simulation' if dataset_split is None else f'{dataset_split} MuJoCo simulation'
    trace_note = f'{simulation}\n{steps}/{planned} recorded steps ({t[-1]:.4g}/{task.duration:.4g} s)'
    if task.duration!=float(arrays['duration']):
        raise ValueError('The trace and published task durations differ')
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
    obstacles=(*robot.scene.boxes,*robot.scene.spheres)
    extent=np.vstack([*(chain.reshape(-1,3) for chain in chains_over_time),
                      *(goal for _,goal in poses), *(obstacle.center for obstacle in obstacles)])
    path_figure = plt.figure(figsize=(6.2,4.5),layout='constrained')
    ax = path_figure.add_subplot(111,projection='3d')
    for arm, trajectory in enumerate(chains_over_time):
        ax.plot(*trajectory[:,-1].T,color=colors[arm],label=headings[arm],linewidth=1.6)
        ax.plot(*trajectory[0].T,color=colors[arm],alpha=.32,linewidth=1.)
        ax.plot(*trajectory[-1].T,color=colors[arm],alpha=.82,linewidth=1.)
        ax.scatter(*trajectory[0,-1],color=colors[arm],s=15,marker='o',label='Start tip' if arm==0 else None)
        ax.scatter(*trajectory[-1,-1],color=colors[arm],s=30,marker='s',label='Last recorded tip' if arm==0 else None)
    tip_index = [0,0]
    for goal_index, (arm, goal) in enumerate(poses):
        tip_index[arm] += 1
        ax.scatter(*goal,color=colors[arm],s=22,marker='x',label='World position target' if goal_index==0 else None)
        if len(poses)>2 and arm==0:
            ax.text(*goal,f'  W{tip_index[arm]}',fontsize=7)
    for index, obstacle in enumerate(obstacles):
        ax.scatter(*obstacle.center,color='#c17a3d',alpha=.75,s=11,label='Obstacle center' if index==0 else None)
    _scene_view(ax,extent)
    ax.legend(frameon=False,loc='upper left',title=trace_note,title_fontsize=8)
    geometry_file = output/'world_motion.pdf'
    path_figure.savefig(geometry_file, bbox_extra_artists=(ax.zaxis.label,), pad_inches=.15)
    plt.close(path_figure)
    metric, axes=plt.subplots(4,1,sharex=True,figsize=(6.1,6.4),layout='constrained')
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
    tracking=arrays['tracking_q67']
    tracking_maxima={}
    for split,label,color in zip((slice(0,10),slice(10,17)),headings,colors,strict=True):
        mask=np.any(robot.B[:,split]!=0,axis=1)
        worst=np.max(np.abs(tracking[:,mask]),axis=1)
        tracking_maxima[label]=float(np.degrees(worst.max()))
        axes[2].plot(t,np.degrees(worst),color=color,linewidth=1.1,label=label)
    axes[2].set_ylabel('Max low-level joint\ntracking error (deg)')
    axes[2].legend(frameon=False,ncols=2,loc='lower right',bbox_to_anchor=(1,1.01))
    applied=arrays['ctrl'][:,robot.actuator_ids]
    for torque,label,color in ((arrays['raw_torque'],'Commanded',colors[1]),(applied,'Applied','#c76a28')):
        value=np.max(np.abs(torque)/robot.spec.torque_limits,axis=1)
        axes[3].plot(t[:len(value)],value,color=color,linewidth=1.1,label=label)
    timing_label=f'{simulation} time (s, partial)' if partial else f'{simulation} time (s)'
    axes[3].set(xlabel=timing_label,ylabel='Peak torque ratio')
    axes[3].legend(frameon=False,ncols=2,loc='lower right',bbox_to_anchor=(1,1.01))
    metrics_file=output/'native_metrics.pdf'
    metric.savefig(metrics_file)
    plt.close(metric)

    from matplotlib.animation import FFMpegWriter
    animation=plt.figure(figsize=(7.0,4.5),layout='constrained')
    view=animation.add_subplot(111,projection='3d')
    _scene_view(view,extent)
    lines=[view.plot([],[],[],color=color,linewidth=2.,label=label)[0] for color,label in zip(colors,headings)]
    trails=[view.plot([],[],[],color=color,alpha=.35,linewidth=1.)[0] for color in colors]
    for arm, goal in poses:
        view.scatter(*goal,color=colors[arm],marker='x',s=17)
    for obstacle in obstacles:
        view.scatter(*obstacle.center,color='#c17a3d',s=12,alpha=.7)
    view.legend(frameon=False,loc='upper right')
    title=animation.suptitle('')
    movie=output/'native_motion.mp4'
    writer=FFMpegWriter(fps=30,extra_args=['-threads','1'],
                        metadata={'title':problem['id'],'comment':'Recorded MuJoCo states with native forward kinematics'})
    scope = f'{simulation} (partial recording)' if partial else simulation
    with writer.saving(animation,str(movie),120):
        for index, saved_frame in enumerate(sampled):
            for arm, trajectory in enumerate(chains_over_time):
                lines[arm].set_data_3d(*trajectory[index].T)
                trails[arm].set_data_3d(*trajectory[:index+1,-1].T)
            title.set_text(f'{scope}    t = {t[saved_frame]:.3f} s')
            writer.grab_frame()
    plt.close(animation)
    figures=[geometry_file,metrics_file,movie]
    receipt=output/'recorded_render.json'
    sources=[trace_file,provenance_file,problem_file]
    if problem['initial'].get('snapshot_file') is not None:
        sources.append(problem_file.parent/problem['initial']['snapshot_file'])
    atomic_json(receipt,dict(schema='ffgd_v2_recorded_render_v1',method='FORWARD_KINEMATICS_OF_RECORDED_STATES',
                             task=problem['id'],dataset_split=dataset_split,planning_method=provenance.get('method'),
                             comparison_only=provenance.get('comparison_only'),
                             recorded_trace=recorded_trace,recorded_steps=steps,planned_steps=planned,partial_horizon=partial,
                             recorded_seconds=float(t[-1]),following_joint_error_peak_deg=tracking_maxima,
                             joint_tracking_definition='q67_actual minus B times q17_reference, per-arm maximum absolute error',
                             inputs_sha256={str(path):digest(path) for path in sources},
                             outputs_sha256={str(path):digest(path) for path in figures}))
    return [*figures,receipt]
