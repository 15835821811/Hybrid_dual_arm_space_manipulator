"""Plot exported actual records with matplotlib; never import the simulator.

Use the optional isolated media environment from requirements-media-lock.txt.
All CSV samples are plotted. No success judgment is produced by this script.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def plot_compact(source, output, title):
    inputs = [source / name for name in ('plot_samples.npz', 'pose_errors.csv', 'interval_errors.csv',
                                         'source_task.json', 'source_execution.json', 'media_manifest.json')]
    before = {str(path): digest(path) for path in inputs}
    manifest = json.loads((source / 'media_manifest.json').read_text(encoding='utf-8'))
    task = json.loads((source / 'source_task.json').read_text(encoding='utf-8'))
    execution = json.loads((source / 'source_execution.json').read_text(encoding='utf-8'))
    with np.load(source / 'plot_samples.npz', allow_pickle=False) as stored:
        samples = {name: stored[name] for name in stored.files}
    time = samples['time_s']
    intervals = {}
    for row in rows(source / 'interval_errors.csv'):
        intervals.setdefault(int(row['interval_index']), []).append(row)
    poses = [row for row in rows(source / 'pose_errors.csv') if row['covered'] == 'True']
    output.mkdir(parents=True, exist_ok=False)
    zh_font = Path('C:/Windows/Fonts/msyh.ttc')
    if zh_font.is_file():
        font_manager.fontManager.addfont(zh_font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=zh_font).get_name()
    plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': False, 'axes.edgecolor': '#d8e3ec',
                         'axes.labelcolor': '#31475a', 'xtick.color': '#40576a', 'ytick.color': '#40576a',
                         'text.color': '#122a3a', 'figure.facecolor': 'white', 'svg.hashsalt': 'ffgd-m5-native'})
    colors = ('#007e86', '#bc6226')
    arms = ('连续体臂', '刚性臂')
    names = []
    title = title or task.get('id', 'FFGD 原生执行')

    def save(fig, name):
        for extension in ('png', 'svg'):
            path = output / f'{name}.{extension}'
            fig.savefig(path, dpi=160)
            names.append(path.name)
        plt.close(fig)

    def goal_xyz(values):
        return np.array([[float(row[f'goal_{axis}_m']) for axis in 'xyz'] for row in values]).reshape(-1, 3)

    fig = plt.figure(figsize=(12.5, 6.5))
    fig.subplots_adjust(left=.035, right=.965, bottom=.09, top=.84, wspace=.11)
    fig.suptitle(f'{title} · 双臂末端轨迹', y=.96, fontweight='bold', fontsize=18)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 16))
    sphere = np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    for tip, (arm, color) in enumerate(zip(arms, colors)):
        ax = fig.add_subplot(1, 2, tip + 1, projection='3d')
        path = samples['tips_xyz_m'][:, tip]
        ax.plot(*path.T, color=color, lw=2.1, label='实测末端')
        ax.scatter(*path[0], color=color, marker='o', s=40, label='起点', depthshade=False)
        ax.scatter(*path[-1], color='#142b37', marker='*', s=92, label='终点', depthshade=False)
        local = [row for row in poses if int(row['tip']) == tip and row['position_enabled'] == 'True']
        goals = goal_xyz(local)
        extent = [path, goals]
        if len(goals):
            ax.scatter(*goals.T, color='#813d9b', marker='x', s=52, linewidths=1.7, label='时刻目标', depthshade=False)
            for position, row in zip(goals, local):
                ax.text(*position, '  ' + row['label'], fontsize=9, color='#67317f', weight='bold')
        for group in intervals.values():
            if int(group[0]['tip']) == tip and group[0]['position_enabled'] == 'True':
                target = goal_xyz(group)
                extent.append(target)
                label = '卫星系目标（世界坐标）' if group[0]['frame'] == 'target' else '世界保持目标'
                if np.max(np.ptp(target, axis=0)) < 1e-8:
                    ax.scatter(*target[0], color='#813d9b', marker='x', s=52, label=label, depthshade=False)
                else:
                    ax.plot(*target.T, color='#813d9b', ls='--', lw=1.45, label=label)
        all_points = np.concatenate(extent)
        low, high = all_points.min(0), all_points.max(0)
        span = np.maximum(high - low, .035)
        margin = .13 * span + .012
        visible_sphere = False
        for obstacle in task.get('scene', {}).get('spheres', []):
            center, radius = np.asarray(obstacle['center']), obstacle['radius']
            if np.all(center + radius >= low - margin) and np.all(center - radius <= high + margin):
                ax.plot_surface(*(center[:, None, None] + radius * sphere), color='#e59849', alpha=.27, linewidth=0)
                visible_sphere = True
                low = np.minimum(low, center - radius)
                high = np.maximum(high, center + radius)
        bounds = [((a + b) / 2 - max((b-a) / 2 + m, .018), (a + b) / 2 + max((b-a) / 2 + m, .018))
                  for a,b,m in zip(low,high,margin)]
        ax.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2], xlabel='世界 X（m）',
               ylabel='世界 Y（m）', zlabel='世界 Z（m）', title=arm)
        ax.set_box_aspect([b - a for a, b in bounds], zoom=.86)
        ax.set_proj_type('ortho')
        ax.view_init(elev=24, azim=-56)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.96, .98, .99, 1.))
            axis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8)
        handles, labels = ax.get_legend_handles_labels()
        if visible_sphere:
            handles.append(Line2D([], [], linestyle='', marker='o', color='#d58b44', alpha=.62))
            labels.append('球形障碍')
        ax.legend(handles, labels, loc='upper left', fontsize=8)
    save(fig, 'tracking_paths_3d')

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6), layout='constrained')
    fig.suptitle(f'{title} · 执行诊断', fontweight='bold', fontsize=18)
    for ax, field, tolerance, scale, axis_title, units in (
        (axes[0, 0], 'position_error_m', 'position_tolerance_m', 1000., '任务位置误差', 'mm'),
        (axes[0, 1], 'rotation_error_rad', 'rotation_tolerance_rad', 180./np.pi, '任务姿态误差', '°'),
    ):
        enabled = 'position_enabled' if units == 'mm' else 'rotation_enabled'
        groups = [group for group in intervals.values() if group[0][enabled] == 'True']
        points = [row for row in poses if row[enabled] == 'True']
        limits = {float(row[tolerance]) * scale for row in [*points, *(group[0] for group in groups)]}
        if len(limits) == 1:
            ax.axhline(next(iter(limits)), color='#7d8999', ls='--', lw=1.1, label='验收门限')
        for group in groups:
            tip = int(group[0]['tip'])
            x = [float(row['local_time_s']) for row in group]
            ax.plot(x, [float(row[field]) * scale for row in group], color=colors[tip], lw=1.65, label=arms[tip]+'区间')
            if len(limits) > 1:
                ax.plot([x[0], x[-1]], [float(group[0][tolerance])*scale]*2, color=colors[tip], ls='--', alpha=.5)
        for tip, color in enumerate(colors):
            relevant = [row for row in points if int(row['tip']) == tip]
            if not relevant:
                continue
            x = [float(row['local_time_s']) for row in relevant]
            marker = 'D' if tip == 0 else 'o'
            ax.scatter(x, [float(row[field])*scale for row in relevant], marker=marker,
                       s=22 if tip == 0 else 44, facecolors=color if tip == 0 else 'none',
                       edgecolors=color, linewidths=1.2, label=arms[tip]+'时刻')
            if len(limits) > 1:
                ax.scatter(x, [float(row[tolerance])*scale for row in relevant], color=color, s=56, marker='_')
        ax.set(title=axis_title, ylabel=units, ylim=(0, None))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc='best')
    clear = axes[0, 2]
    clear.plot(time, 1000*samples['clearance_m'], label='整机', color='#254664', lw=1.6)
    if np.isfinite(samples['continuum_clearance_m']).any():
        clear.plot(time, 1000*samples['continuum_clearance_m'], label='连续体', color=colors[0], lw=1.25)
    clear.axhline(0, color='#7d8999', ls='--', lw=1.1)
    clear.set(title='几何净空', ylabel='mm')
    clear.legend(fontsize=8)

    torque = axes[1, 0]
    torque.plot(time[:-1], 100*samples['peak_applied_torque_ratio'], label='实加力矩', color=colors[0], lw=1.75)
    torque.plot(time[:-1], 100*samples['peak_raw_torque_ratio'], label='限幅前', color=colors[1], ls='--', alpha=.8, lw=1.05)
    torque.set(title='67 路驱动峰值', ylabel='占力矩上限（%）', ylim=(0, None))
    torque.legend(fontsize=8)

    base = samples['base_xyz_wxyz']
    translation = 1000 * np.linalg.norm(base[:, :3] - base[0, :3], axis=1)
    quaternions = base[:, 3:] / np.linalg.norm(base[:, 3:], axis=1, keepdims=True)
    rotation = np.degrees(2 * np.arccos(np.clip(abs(quaternions @ quaternions[0]), 0, 1)))
    axes[1, 1].plot(time, translation, color='#254664', lw=1.7)
    axes[1, 1].set(title='基座平移', ylabel='mm', ylim=(0, None))
    axes[1, 2].plot(time, rotation, color='#254664', lw=1.7)
    axes[1, 2].set(title='基座转角', ylabel='°', ylim=(0, None))
    target = samples['target_xyz_m']
    drift = 1000*np.linalg.norm(target-target[0], axis=1)
    if drift.max() > 1e-5:
        second = axes[1, 1].twinx()
        second.plot(time, drift, color='#813d9b', ls='--', lw=1.2)
        second.set(ylabel='卫星平移（mm）', ylim=(0, None))
        second.yaxis.label.set_color('#813d9b')
    for ax in axes.flat:
        ax.grid(alpha=.5, color='#dce8ed')
        ax.set(xlabel='物理时间（s）', xlim=(0, time[-1] * 1.025))
    save(fig, 'diagnostics')

    if before != {str(path): digest(path) for path in inputs}:
        raise RuntimeError('SOURCE_MEDIA_CHANGED_DURING_PLOTTING')
    report = dict(kind='PLOTS_FROM_SAVED_NATIVE_STATES', source_hashes=before, source_unchanged=True,
                  source_native_samples=manifest['saved_states'], plotted_native_samples=len(time),
                  source_candidate_hash=execution['candidate_hash'], files=names, subsampled=False,
                  matplotlib_version=matplotlib.__version__, numpy_version=np.__version__,
                  generator_sha256=digest(Path(__file__)))
    (output / 'plot_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return dict(output=str(output), files=names, plotted_samples=len(time))


def plot(source, output, title=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError('PLOT_OUTPUT_MUST_BE_NEW_AND_OUTSIDE_SOURCE')
    if (source / 'plot_samples.npz').is_file():
        return plot_compact(source, output, title)
    inputs = [source / p for p in ('native_samples.csv', 'interval_errors.csv', 'pose_errors.csv', 'source_task.json', 'source_execution.json', 'media_manifest.json')]
    before = {str(p): digest(p) for p in inputs}
    manifest = json.loads((source / 'media_manifest.json').read_text())
    task = json.loads((source / 'source_task.json').read_text())['task']
    execution = json.loads((source / 'source_execution.json').read_text())
    data = np.atleast_1d(np.genfromtxt(source / 'native_samples.csv', delimiter=',', names=True, filling_values=np.nan))
    intervals, poses = rows(source / 'interval_errors.csv'), rows(source / 'pose_errors.csv')
    t = data['local_time_s']
    def matrix(prefix, count):
        return np.stack([data[f'{prefix}_{i}'] for i in range(count)], axis=1)
    positions = matrix('surface_centers_xyz_m', 6).reshape(-1, 2, 3)
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .2, 'svg.hashsalt': 'ffgd-actual-records'})
    saved = []
    def save(fig, name):
        fig.suptitle(f"Saved actual execution: {Path(manifest['execution']).name}\n{execution['status']} | source acceptance: {manifest['source_acceptance_status']} | display only", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .94))
        for extension in ('png', 'svg'):
            path = output / f'{name}.{extension}'
            fig.savefig(path, dpi=160)
            saved.append(path.name)
        plt.close(fig)
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(221, projection='3d')
    for tip, color, label in [(0, '#157ea8', 'Continuum surface center'), (1, '#c24c29', 'Rigid surface center')]:
        P = positions[:, tip]
        ax.plot(*P.T, color=color, label=label)
        goal_rows = [p for p in poses if p['covered'] == 'True' and int(p['tip']) == tip and p['position_enabled'] == 'True']
        if goal_rows and 'goal_x_m' in goal_rows[0]:
            goals = np.array([[float(p[f'goal_{axis}_m']) for axis in 'xyz'] for p in goal_rows])
        else:
            goals = np.array([p['position'] for p in task.get('poses', [])
                              if p['tip'] == tip and p.get('frame', 'world') == 'world' and p.get('position_enabled', True)])
        if len(goals):
            ax.scatter(*goals.T, marker='x', color=color, s=35)
    ax.set(xlabel='World X (m)', ylabel='World Y (m)', zlabel='World Z (m)', title='Actual paths; crosses = public pose requests')
    ax.legend(fontsize=7)
    ap, ar = fig.add_subplot(222), fig.add_subplot(223)
    for group in sorted({r['interval_index'] for r in intervals}, key=int):
        selected = [r for r in intervals if r['interval_index'] == group]
        x = [float(r['local_time_s']) for r in selected]
        label = f"Interval {group}, tip {selected[0]['tip']}"
        if selected[0]['position_enabled'] == 'True':
            line, = ap.plot(x, [1000 * float(r['position_error_m']) for r in selected], label=label)
            ap.plot(x, [1000 * float(r['position_tolerance_m']) for r in selected], '--', color=line.get_color(), alpha=.6)
        if selected[0]['rotation_enabled'] == 'True':
            line, = ar.plot(x, [np.degrees(float(r['rotation_error_rad'])) for r in selected], label=label)
            ar.plot(x, [np.degrees(float(r['rotation_tolerance_rad'])) for r in selected], '--', color=line.get_color(), alpha=.6)
    for p in poses:
        if p['covered'] != 'True':
            continue
        if p['position_enabled'] == 'True':
            ap.scatter(float(p['local_time_s']), 1000 * float(p['position_error_m']), color='black', marker='x', s=25)
            ap.scatter(float(p['local_time_s']), 1000 * float(p['position_tolerance_m']), color='#157ea8', marker='_', s=80)
        if p['rotation_enabled'] == 'True':
            ar.scatter(float(p['local_time_s']), np.degrees(float(p['rotation_error_rad'])), color='black', marker='x', s=25)
            ar.scatter(float(p['local_time_s']), np.degrees(float(p['rotation_tolerance_rad'])), color='#157ea8', marker='_', s=80)
    ap.set(xlabel='Local time (s)', ylabel='Position error (mm)', title='Task errors; dashed = declared interval limits')
    ar.set(xlabel='Local time (s)', ylabel='Rotation error (deg)', title='Pose marks: black errors, blue limits; brackets recorded in CSV')
    for a in (ap, ar):
        a.set_xlim(0, max(t[-1], 1e-6) * 1.02)
        a.set_ylim(bottom=0)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=6)
    ac = fig.add_subplot(224)
    ac.plot(t, 1000 * data['clearance_m'], color='#157ea8')
    ac.axhline(0, color='red', linestyle='--')
    ac.set(xlabel='Local time (s)', ylabel='Minimum clearance (mm)', title=f"Saved whole-body clearance; minimum {1000 * min(data['clearance_m']):.4g} mm")
    save(fig, 'task_and_geometry')

    q = matrix('actual_q17_rad', 17)
    ref = matrix('reference_q17_rad', 17)
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    for a, indices, title in [(axes[0], range(10), 'Continuum q17 coordinates'), (axes[1], range(10, 17), 'Rigid q17 coordinates')]:
        for i in indices:
            color = plt.get_cmap('tab20')(i)
            a.plot(t, q[:, i], color=color, label=str(i))
            a.plot(t, ref[:, i], '--', color=color, linewidth=.7)
        a.set(ylabel='Radians', title=title + '; solid actual, dashed reference')
        a.legend(ncol=10, fontsize=7)
    axes[2].plot(t, matrix('actual_q67_rad', 67), linewidth=.5)
    axes[2].set(ylabel='Radians', title='All 67 actual joint coordinates (no projection)')
    axes[3].plot(t, np.max(abs(q - ref), axis=1), label='max |q17 actual-reference|')
    axes[3].plot(t, np.max(abs(matrix('manifold_residual_rad', 67)), axis=1), label='max |q67-B q17|')
    axes[3].set(xlabel='Local time (s)', ylabel='Radians', title='Tracking and manifold residual')
    axes[3].legend()
    save(fig, 'joint_tracking')

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(t, matrix('raw_torque_Nm', 67), linewidth=.5)
    axes[0, 0].set(ylabel='Raw torque (Nm)', title=f"All 67 actuators; clipped steps: {execution['clipped_control_steps']}")
    axes[0, 1].plot(t, matrix('applied_control_Nm', 67), linewidth=.5)
    axes[0, 1].set(ylabel='Applied torque (Nm)', title=f"Recorded controls; safety abort: {execution['safety_abort']}")
    base = matrix('base_xyz_wxyz', 7)
    axes[1, 0].plot(t, base[:, :3] - base[0, :3], label=['X', 'Y', 'Z'])
    axes[1, 0].set(ylabel='Base translation from first state (m)', title='Actual floating base (no resetting)')
    axes[1, 0].legend()
    H = matrix('momentum_residual', 6)
    a = axes[1, 1]
    a.plot(t, np.linalg.norm(H[:, :3], axis=1), color='#157ea8')
    a.set(ylabel='|P-P0| (kg m/s)', title='Saved physical momentum change\nExternal forcing may contribute')
    b = a.twinx()
    b.plot(t, np.linalg.norm(H[:, 3:], axis=1), color='#c24c29')
    b.set_ylabel('|L-L0| (kg m^2/s)', color='#c24c29')
    for a in axes.ravel():
        a.set_xlabel('Local time (s)')
    save(fig, 'actuators_base_momentum')
    if before != {str(p): digest(p) for p in inputs}:
        raise RuntimeError('SOURCE_MEDIA_CHANGED_DURING_PLOTTING')
    report = dict(kind='READ_ONLY_PLOTS_NOT_NEW_ACCEPTANCE', source_hashes=before, source_unchanged=True,
                  source_native_samples=len(data), plotted_native_samples=len(data), subsampled=False,
                  files=saved, matplotlib_version=matplotlib.__version__, numpy_version=np.__version__,
                  generator_sha256=digest(Path(__file__)))
    (output / 'plot_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return dict(output=str(output), files=saved, plotted_samples=len(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--media', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--title', help='Title for the compact application plots')
    args = parser.parse_args()
    print(json.dumps(plot(args.media, args.output, args.title), indent=2))
