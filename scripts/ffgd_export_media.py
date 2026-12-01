"""Read-only views of an execution log; never planning, stepping, or replay.

Run with the project Python. Optional video needs ffmpeg on PATH or --ffmpeg.
The output is a new directory. Source hashes are checked after export.
"""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from ffgd.problem_io import load_problem
from ffgd.execution import refine_physics
from ffgd.trajectory import basis
from ffgd.temporal import target_body, world_goal, interpolate_qpos


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def export(execution, output, fps=15, ffmpeg=None, videos=False, geometry_pairs=False, *, compact=False, focus_tip=None):
    execution, output = Path(execution).resolve(), Path(output).resolve()
    if output == execution or execution in output.parents:
        raise ValueError('OUTPUT_MUST_BE_OUTSIDE_SOURCE_EXECUTION')
    if not 1 <= fps <= 60:
        raise ValueError('FPS_OUT_OF_RANGE')
    if focus_tip is not None and focus_tip not in (0, 1):
        raise ValueError('FOCUS_TIP_OUT_OF_RANGE')
    provenance = read_json(execution / 'provenance.json')
    summary = read_json(execution / 'execution.json')
    acceptance = read_json(execution / 'acceptance.json')
    planning = Path(provenance['planning_directory']).resolve()
    sources = [execution / p for p in ('execution.npz', 'execution.json', 'provenance.json', 'acceptance.json')]
    sources += [planning / 'problem.json', planning / 'manifest.json', planning / 'planning_manifest.json']
    planning_manifest = read_json(planning / 'planning_manifest.json')
    original = {str(p): digest(p) for p in sources}
    robot, initial, task, public = load_problem(planning / 'problem.json')
    r, _ = refine_physics(robot, initial, provenance['physics_substeps'])
    if r.model_hash != provenance['execution_model_hash'] or summary['model_hash'] != r.model_hash:
        raise ValueError('SAVED_MODEL_IDENTITY_MISMATCH')
    if summary['candidate_hash'] != provenance['candidate_hash']:
        raise ValueError('SAVED_CANDIDATE_IDENTITY_MISMATCH')
    with np.load(execution / 'execution.npz', allow_pickle=False) as archive:
        gallery_fields = {'states', 'mask', 'ctrl', 'raw_torque', 'control_points', 'physics_dt', 'duration', 'base_pose',
                          'clearance', 'continuum_clearance', 'momentum_residual'}
        saved = {k: archive[k] for k in archive.files if not compact or k in gallery_fields}
    states = saved['states']
    dt, duration = float(saved['physics_dt']), float(saved['duration'])
    count = len(states)
    if count != len(saved['ctrl']) + 1 or dt != provenance['physics_dt']:
        raise ValueError('INCONSISTENT_NATIVE_SAMPLE_COUNTS_OR_TIMESTEP')
    output.mkdir(parents=True, exist_ok=False)
    # These are source records, not new acceptance or replay conclusions.
    (output / 'source_task.json').write_text(json.dumps(public, indent=2), encoding='utf-8')
    for filename in ('execution.json', 'acceptance.json'):
        shutil.copyfile(execution / filename, output / ('source_' + filename))
    data = mujoco.MjData(r.model)
    mask = int(saved['mask'])
    if mask != int(mujoco.mjtState.mjSTATE_INTEGRATION):
        raise ValueError('INCOMPLETE_SAVED_STATE_MASK')
    if states.shape[1] != mujoco.mj_stateSize(r.model, mask):
        raise ValueError('SAVED_STATE_SIZE_MISMATCH')
    C = saved['control_points']
    times = np.arange(count) * dt
    satellite = target_body(r)
    references = tuple(basis(len(C), times, duration, order) @ C for order in range(1 if compact else 3))
    raw_ratio = np.max(abs(saved['raw_torque']) / r.spec.torque_limits, axis=1)
    applied_ratio = np.max(abs(saved['ctrl'][:, r.actuator_ids]) / r.spec.torque_limits, axis=1)
    continuum_clearance = saved.get('continuum_clearance', np.full_like(times, np.nan))
    if compact:
        tip_history = np.empty((count, 2, 3))
        target_history = np.empty((count, 3))
    # A display loop may restore saved states. This is explicitly NOT replay.
    def restore(index):
        mujoco.mj_setState(r.model, data, states[index], mask)
        mujoco.mj_kinematics(r.model, data)
        return data
    def tips():
        positions = data.xpos[r.tips].copy()
        rotations = data.xmat[r.tips].reshape(2, 3, 3).copy()
        positions[0] += rotations[0] @ np.array([.0475, 0, 0])
        return positions, rotations
    def names(prefix, n):
        return [f'{prefix}_{i}' for i in range(n)]
    headers = ['native_index', 'local_time_s', 'absolute_time_s', 'clearance_m']
    headers += names('base_xyz_wxyz', 7) + names('actual_q17_rad', 17) + names('actual_q67_rad', 67)
    headers += names('reference_q17_rad', 17) + names('reference_v17_rad_s', 17) + names('reference_a17_rad_s2', 17)
    headers += names('raw_torque_Nm', 67) + names('applied_control_Nm', 67)
    headers += names('momentum_residual', 6) + names('manifold_residual_rad', 67)
    headers += names('surface_centers_xyz_m', 6) + names('surface_rotations_row_major', 18)
    with ExitStack() as files:
        intervals = files.enter_context((output / 'interval_errors.csv').open('w', newline='', encoding='utf-8'))
        iw = csv.writer(intervals)
        if not compact:
            stream = files.enter_context((output / 'native_samples.csv').open('w', newline='', encoding='utf-8'))
            writer = csv.writer(stream)
            writer.writerow(headers)
        iw.writerow(['native_index', 'local_time_s', 'interval_index', 'tip', 'frame', 'position_error_m', 'rotation_error_rad', 'position_enabled', 'rotation_enabled', 'position_tolerance_m', 'rotation_tolerance_rad', 'goal_x_m', 'goal_y_m', 'goal_z_m'])
        for i, t in enumerate(times):
            restore(i)
            positions, rotations = tips()
            if compact:
                tip_history[i] = positions
                target_history[i] = data.xpos[satellite]
            else:
                low = data.qpos[r.qpos_ids]
                row = [i, t, data.time, saved['clearance'][i]]
                row += data.qpos[r.base_qpos].tolist() + (r.Bplus @ low).tolist() + low.tolist()
                for reference in references:
                    row += reference[i].tolist()
                # The final saved state has no corresponding command.
                row += saved['raw_torque'][i].tolist() if i < count - 1 else [''] * 67
                row += saved['ctrl'][i][r.actuator_ids].tolist() if i < count - 1 else [''] * 67
                row += saved['momentum_residual'][i].tolist() + saved['manifold_residual'][i].tolist()
                row += positions.ravel().tolist() + rotations.ravel().tolist()
                writer.writerow(row)
            for j, interval in enumerate(task.intervals):
                if interval.start <= t <= interval.end:
                    P, R = world_goal(interval, data.xpos, data.xmat.reshape(-1, 3, 3), satellite)
                    iw.writerow([i, t, j, interval.tip, interval.frame, np.linalg.norm(positions[interval.tip] - P),
                                 Rotation.from_matrix(R.T @ rotations[interval.tip]).magnitude(), interval.position_enabled, interval.rotation_enabled,
                                 interval.position_tolerance, interval.rotation_tolerance, *P])
    if compact:
        np.savez_compressed(output / 'plot_samples.npz', time_s=times, tips_xyz_m=tip_history,
                            target_xyz_m=target_history, base_xyz_wxyz=saved['base_pose'],
                            clearance_m=saved['clearance'], continuum_clearance_m=continuum_clearance,
                            peak_raw_torque_ratio=raw_ratio, peak_applied_torque_ratio=applied_ratio)
    goals = []
    goal_counts = [0, 0]
    with (output / 'pose_errors.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['local_time_s', 'pose_index', 'tip', 'position_error_m', 'rotation_error_rad', 'position_enabled', 'rotation_enabled', 'position_tolerance_m', 'rotation_tolerance_rad', 'interpolation_bracket_s', 'covered', 'frame', 'goal_x_m', 'goal_y_m', 'goal_z_m', 'label'])
        for j, pose in enumerate(task.poses):
            goal_counts[pose.tip] += 1
            label = ('W', 'R')[pose.tip] + str(goal_counts[pose.tip])
            if pose.time > times[-1]:
                writer.writerow([pose.time, j, pose.tip, '', '', pose.position_enabled, pose.rotation_enabled, pose.position_tolerance, pose.rotation_tolerance, '', False, pose.frame, '', '', '', label])
                continue
            right = min(int(np.searchsorted(times, pose.time)), count - 1)
            left = max(0, right - 1)
            qpos = np.array([restore(i).qpos.copy() for i in (left, right)])
            data.qpos[:], bracket = interpolate_qpos(r, times[[left, right]], qpos, pose.time)
            mujoco.mj_kinematics(r.model, data)
            positions, rotations = tips()
            P, R = world_goal(pose, data.xpos, data.xmat.reshape(-1, 3, 3), satellite)
            writer.writerow([pose.time, j, pose.tip, np.linalg.norm(positions[pose.tip] - P),
                             Rotation.from_matrix(R.T @ rotations[pose.tip]).magnitude(), pose.position_enabled, pose.rotation_enabled,
                             pose.position_tolerance, pose.rotation_tolerance, bracket, True, pose.frame, *P, label])
            if pose.position_enabled:
                goals.append((pose, P.copy(), label))
    pair_report = dict(status='NOT_RUN')
    if geometry_pairs:
        from ffgd.geometry import Geometry
        geometry = Geometry(r)
        error = 0.
        with (output / 'geometry_pairs.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['native_index', 'local_time_s', 'clearance_m', 'geom_a', 'geom_b', 'name_a', 'name_b', 'native_queries', 'capped'])
            for i, t in enumerate(times):
                scan = geometry.native_scan(restore(i))
                error = max(error, abs(scan['minimum'] - float(saved['clearance'][i])))
                a, b = scan['pair'] if scan['pair'] is not None else (-1, -1)
                names_pair = [mujoco.mj_id2name(r.model, mujoco.mjtObj.mjOBJ_GEOM, k) if k >= 0 else '' for k in (a, b)]
                writer.writerow([i, t, scan['minimum'], a, b, *names_pair, scan['queries'], scan['capped']])
        if error > 1e-10:
            raise ValueError('DISPLAY_GEOMETRY_DIFFERS_FROM_SAVED_CLEARANCE')
        pair_report = dict(status='SAVED_STATE_REQUERY_COMPLETE', maximum_saved_clearance_difference=error, policy_hash=geometry.policy_hash)
    video_records = []
    if videos:
        executable = ffmpeg or shutil.which('ffmpeg')
        if not executable:
            raise FileNotFoundError('FFMPEG_REQUIRED_FOR_VIDEO')
        indices = np.rint(np.linspace(0, count - 1, max(2, round(times[-1] * fps) + 1))).astype(int)
        np.savetxt(output / 'video_frame_indices.csv', np.c_[np.arange(len(indices)), indices, times[indices]],
                   delimiter=',', header='video_frame,native_index,local_time_s', comments='')
        width, height = 640, 480
        panel_width = 480
        focus_points = [P for pose, P, _ in goals if pose.tip == focus_tip]
        multiple_waypoints = len(focus_points) > 2
        def ass_time(frame):
            # Floor boundaries so every encoded frame uses its own record.
            cs = int(frame * 100 // fps)
            return f'{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}'
        def ass_text(value):
            return str(value).replace('\\', '/').replace('{', '(').replace('}', ')').replace('\n', ' ')[:64]
        telemetry = output / 'video_telemetry.ass'
        with telemetry.open('w', encoding='utf-8') as stream:
            stream.write(f'[Script Info]\nScriptType: v4.00+\nPlayResX: {width+panel_width}\nPlayResY: {height}\n'
                         '[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
                         'Style: Telemetry,Arial,14,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n'
                         '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n')
            for frame, i in enumerate(indices):
                restore(int(i)); positions, rotations = tips(); t = times[i]
                reference = references[0][i]
                if focus_tip is not None:
                    focus_points.append(positions[focus_tip])
                tracking = np.max(abs(r.Bplus @ data.qpos[r.qpos_ids] - reference))
                p, angular = np.linalg.norm(saved['momentum_residual'][i, :3]), np.linalg.norm(saved['momentum_residual'][i, 3:])
                lines = [f"Method: {provenance['method']}", execution.name,
                         f"t={t:.4f}s  absolute={data.time:.4f}s  frame={int(i)}",
                         f"Clearance: {1000*saved['clearance'][i]:.3f} mm",
                         f"Max |actual q17 - reference|: {np.degrees(tracking):.4f} deg",
                         f"Momentum residual |P|={p:.3e} kg m/s",
                         f"Momentum residual |L|={angular:.3e} kg m2/s"]
                if np.isfinite(continuum_clearance[i]):
                    lines.insert(4, f'Continuum clearance: {1000*continuum_clearance[i]:.3f} mm')
                if i < count-1:
                    lines += [f'Raw/applied torque ratios: {raw_ratio[i]:.4f} / {applied_ratio[i]:.4f}',
                              f'Torque clipping at this sample: {bool(raw_ratio[i] > 1)}']
                else:
                    lines += ['Terminal saved state: no command applied', 'Torque clipping: N/A at terminal state']
                for tip, name in enumerate(('C', 'R')):
                    lines.append(f"{name} actual XYZ m: " + ', '.join(f'{x:.4f}' for x in positions[tip]))
                    active = [g for g in task.intervals if g.tip==tip and g.start<=t<=g.end]
                    for g in active:
                        P, R = world_goal(g, data.xpos, data.xmat.reshape(-1, 3, 3), satellite)
                        if focus_tip == tip and g.position_enabled:
                            focus_points.append(P)
                        pe = 1000*np.linalg.norm(positions[tip]-P)
                        re = np.degrees(Rotation.from_matrix(R.T@rotations[tip]).magnitude())
                        lines += [f"{name} interval goal m: " + ', '.join(f'{x:.4f}' for x in P),
                                  f'{name} interval errors: {pe:.3f} mm / {re:.3f} deg']
                    if not active:
                        upcoming = [(g, P, label) for g, P, label in goals if g.tip == tip and g.time >= t]
                        if upcoming:
                            g, P, label = min(upcoming, key=lambda item: item[0].time)
                            lines.append(f'{name} next goal {label} @{g.time:.3f}s: ' + ', '.join(f'{x:.3f}' for x in P))
                lines += [f"Recorded execution: {summary['status']}",
                          f"Recorded safety abort: {summary['safety_abort']}",
                          f"Recorded Cartesian assist: {summary['task_based_cartesian_assist']}",
                          f"Recorded clipped samples: {summary['clipped_control_steps']}",
                          f"Source acceptance: {acceptance['status']}",
                          'Weights: ' + planning_manifest['checkpoint']['sha256'][:16],
                          'Candidate: ' + summary['candidate_hash'][:16],
                          'DISPLAY ONLY - NOT INDEPENDENT REPLAY']
                text = r'{\pos(656,8)}' + r'\N'.join(ass_text(line) for line in lines)
                stream.write(f'Dialogue: 0,{ass_time(frame)},{ass_time(frame+1)},Telemetry,,0,0,0,,{text}\n')
        camera = mujoco.MjvCamera()
        option = mujoco.MjvOption()
        visible = np.flatnonzero((r.model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
                                 & (r.model.geom_rgba[:, 3] > 0)
                                 & np.asarray(option.geomgroup)[r.model.geom_group].astype(bool))
        if not len(visible):
            raise ValueError('NO_VISIBLE_GEOMETRY_FOR_CAMERA')
        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        for i in indices:
            restore(int(i))
            radius = r.model.geom_rbound[visible, None]
            lower = np.minimum(lower, np.min(data.geom_xpos[visible]-radius, axis=0))
            upper = np.maximum(upper, np.max(data.geom_xpos[visible]+radius, axis=0))
        views = [('overview', 135, -30, lower, upper), ('opposite', -45, -20, lower, upper)]
        if focus_tip is not None:
            points = np.asarray(focus_points)
            margin = .14 if focus_tip == 0 else .15
            work_azimuth, work_elevation = (178, -18) if multiple_waypoints else (135, -30)
            views.extend([('top', 90, -88, lower, upper),
                          ('work_area', work_azimuth, work_elevation, points.min(axis=0)-margin, points.max(axis=0)+margin)])
        # Display-only illumination; no physical model/state stepping.
        r.model.vis.headlight.ambient[:] = .4
        r.model.vis.headlight.diffuse[:] = .8
        renderer = mujoco.Renderer(r.model, height=height, width=width)
        # Windows ffmpeg often ships without fontconfig; use the installed
        # font explicitly, without copying it into the delivery bundle.
        font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/arial.ttf'
        font_option = "fontfile='" + font.as_posix().replace(':', r'\:') + "':" if os.name == 'nt' and font.is_file() else ''
        goal_colors = np.array([[.24, .88, 1., .92], [1., .79, .37, .92]], dtype=np.float32)

        def add_marker(position, tip, label, work_area):
            scene = renderer.scene
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            radius = .008 if work_area else .013
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), position,
                               np.eye(3).ravel(), goal_colors[tip])
            geom.label = label
            scene.ngeom += 1

        try:
            for label, azimuth, elevation, low, high in views:
                camera.lookat[:] = (low + high) / 2
                corners = np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])]) - camera.lookat
                camera.azimuth, camera.elevation = azimuth, elevation
                az, el = np.radians([azimuth, elevation])
                view = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
                right = np.array([-np.sin(az), np.cos(az), 0.])
                up = np.cross(view, right)
                tangent = np.tan(np.radians(r.model.vis.global_.fovy)/2)
                camera.distance = 1.1*max(np.max(corners@view+abs(corners@right)/(tangent*width/height)),
                                          np.max(corners@view+abs(corners@up)/tangent), .1)
                if focus_tip is not None and label != 'work_area':
                    camera.distance *= .77
                target = output / f'actual_{label}.mp4'
                command = [str(executable), '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                           '-video_size', f'{width}x{height}', '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-vf', f'pad={width+panel_width}:{height}:0:0:color=0x111827,'
                           + 'drawtext=' + font_option + 'text=RECORDED MUJOCO EXECUTION:fontcolor=white:box=1:boxcolor=black:x=8:y=8,'
                           + 'ass=video_telemetry.ass', str(target)]
                with (output / f'{label}_ffmpeg.log').open('wb') as log:
                    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log, stdout=subprocess.DEVNULL, cwd=output)
                    try:
                        for i in indices:
                            restore(int(i))
                            renderer.update_scene(data, camera=camera)
                            if focus_tip is not None:
                                work_area = label == 'work_area'
                                time = times[i]
                                active = [goal for goal in task.intervals if goal.position_enabled and goal.start <= time <= goal.end]
                                active_tips = {goal.tip for goal in active}
                                scheduled = {}
                                for goal, _, name in sorted(goals, key=lambda entry: (entry[0].time < time, abs(entry[0].time - time))):
                                    scheduled.setdefault(goal.tip, name)
                                for goal, P, name in goals:
                                    if work_area and goal.tip != focus_tip:
                                        continue
                                    show_name = name == scheduled[goal.tip] and (goal.tip not in active_tips or abs(goal.time - time) < .2)
                                    marker_label = name if show_name or (work_area and multiple_waypoints) else ''
                                    add_marker(P, goal.tip, marker_label, work_area)
                                for goal in active:
                                    if not work_area or goal.tip == focus_tip:
                                        P, _ = world_goal(goal, data.xpos, data.xmat.reshape(-1, 3, 3), satellite)
                                        add_marker(P, goal.tip, 'TRACK' if goal.frame == 'target' else 'HOLD', work_area)
                            process.stdin.write(renderer.render().tobytes())
                        process.stdin.close()
                        if process.wait(timeout=60) != 0:
                            raise RuntimeError('FFMPEG_FAILED_SEE_SAVED_LOG')
                    finally:
                        if process.stdin and not process.stdin.closed:
                            try:
                                process.stdin.close()
                            except BrokenPipeError:
                                pass
                        if process.poll() is None:
                            process.kill()
                            process.wait()
                video_records.append(dict(file=target.name, frames=len(indices), fps=fps, actual_state_frames_only=True,
                                          telemetry='video_telemetry.ass', width=width+panel_width, height=height,
                                          camera=dict(lookat=camera.lookat.tolist(),distance=camera.distance,azimuth=azimuth,elevation=elevation),
                                          render_only_headlight=dict(ambient=.4,diffuse=.8)))
        finally:
            renderer.close()
    after = {str(p): digest(p) for p in sources}
    if original != after:
        raise RuntimeError('SOURCE_EVIDENCE_CHANGED_DURING_EXPORT')
    report = dict(kind='READ_ONLY_MEDIA_EXPORT_NOT_EXECUTION_OR_REPLAY', execution=str(execution), planning=str(planning),
                  source_hashes=original, source_files_unchanged=True, native_steps_executed=0, saved_states=count,
                  full_state_csv=not compact, compact_samples='plot_samples.npz' if compact else None,
                  csv_units='SI; angles radians; quaternion wxyz; world surface centers',
                  terminal_control_fields='blank; no command after final state', interval_error_scope='SAVED_NATIVE_GRID_ONLY_NOT_NEW_ACCEPTANCE',
                  task_poses='source_task.json; no interpolated hidden path', source_execution_status=summary['status'],
                  source_acceptance_status=acceptance['status'],
                  source_method=provenance['method'], source_candidate_hash=summary['candidate_hash'],
                  source_planning_manifest=read_json(planning / 'manifest.json'), videos=video_records, geometry_pair_export=pair_report,
                  generator_sha256=digest(Path(__file__)))
    (output / 'media_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return dict(output=str(output), states=count, videos=len(video_records), source_unchanged=True, new_physics_steps=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--videos', action='store_true')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--ffmpeg')
    parser.add_argument('--compact', action='store_true', help='Save compact plotting samples for every recorded state')
    parser.add_argument('--focus-tip', type=int, choices=[0, 1], help='Add overhead and working-area cameras when rendering videos')
    parser.add_argument('--geometry-pairs', action='store_true', help='Re-query geometry on each saved state; no physics stepping')
    args = parser.parse_args()
    print(json.dumps(export(args.execution, args.output, args.fps, args.ffmpeg, args.videos, args.geometry_pairs,
                            compact=args.compact, focus_tip=args.focus_tip), indent=2))
