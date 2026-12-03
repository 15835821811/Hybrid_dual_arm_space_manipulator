"""Render the registered Test96 planning comparison or its controlled-budget panel."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ffgd.orchestration import atomic_json
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_v2_paper import _figure_settings


METHODS = ('B0', 'B1', 'B2', 'B3', 'B4', 'B5')
CONTRASTS = ('B4_minus_B2', 'B5_minus_B4', 'B5_minus_B2')
BLUE = '#235b79'


def _acceptance(ax, methods):
    from matplotlib.ticker import PercentFormatter

    positions = np.arange(len(METHODS))
    for offset, numerator, denominator, label, style in (
        (-.24, 'candidate_passes', 'candidates', 'Strictly accepted candidates', dict(color=BLUE)),
        (.24, 'tasks_passed', 'tasks', 'Tasks with a strict pass',
         dict(facecolor='#f2e0bf', edgecolor='#795827', hatch='///', linewidth=.7)),
    ):
        counts = [(methods[key][numerator], methods[key][denominator]) for key in METHODS]
        rates = [100*passed/requests for passed,requests in counts]
        bars = ax.bar(positions+offset, rates, width=.31, label=label, **style)
        ax.bar_label(bars, [f'{passed}/{requests}' for passed,requests in counts], padding=2, fontsize=8)
    ax.set(xticks=positions, xticklabels=METHODS, ylabel='Pass rate', ylim=(0,106), xlim=(-.58,5.58))
    ax.set_yticks([0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.legend(loc='upper center', bbox_to_anchor=(.5,1.17), frameon=False, ncols=2)
    ax.text(-.09,1.10,'(a)',transform=ax.transAxes,va='top')


def _paired_effects(ax, contrasts):
    threshold = 100*contrasts[CONTRASTS[0]]['practical_candidate_difference']
    if threshold != 100*contrasts[CONTRASTS[1]]['practical_candidate_difference']:
        raise ValueError('The two primary contrasts have different practical thresholds')
    labels, bounds = [], []
    levels = (2,1,0)
    for level, name in zip(levels, CONTRASTS, strict=True):
        row = contrasts[name]
        low,high = [100*value for value in row['ci95']]
        estimate = 100*row['difference']
        supplement = name == CONTRASTS[-1]
        color = '#555555' if supplement else BLUE
        ax.hlines(level,low,high,color=color,linewidth=1.4,linestyles='dashed' if supplement else 'solid',zorder=2)
        ax.plot(estimate,level,marker='s' if supplement else 'o',markersize=5,
                markerfacecolor='white' if supplement else color,markeredgecolor=color,zorder=3)
        labels.append(name.replace('_minus_',' − ')+(' (supplemental)' if supplement else ''))
        bounds.extend((low,high,estimate))
    ax.axvline(0,color='#777777',linewidth=.8,zorder=1)
    ax.axvline(threshold,color='#795827',linewidth=.9,linestyle='--',zorder=1)
    ax.annotate(f'{threshold:+g} pp practical threshold',xy=(threshold,1),xycoords=ax.get_xaxis_transform(),
                xytext=(0,3),textcoords='offset points',ha='right',va='bottom',fontsize=8,color='#654725')
    ax.set(yticks=levels,yticklabels=labels,ylim=(-.47,2.55),
           xlim=(min(*bounds,0,threshold)-3,max(*bounds,0,threshold)+4),
           xlabel='Paired strict-candidate difference (percentage points)')
    ax.text(-.09,1.12,'(b)',transform=ax.transAxes,va='top')


def render_primary_results(path, analysis):
    methods = analysis['methods']
    if set(methods) != set(METHODS) or any((row['candidates'],row['tasks']) != (288,96) for row in methods.values()):
        raise ValueError('The main result figure requires the full six-method Test96 denominator')
    plt = _figure_settings()
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'pdf.fonttype':42}):
        fig, axes = plt.subplots(2,1,figsize=(7.1,4.3),height_ratios=(1.65,1),layout='constrained')
        try:
            _acceptance(axes[0],methods)
            _paired_effects(axes[1],analysis['primary_paired_contrasts'])
            fig.savefig(path,metadata={'Title':'Test96 registered planning results','CreationDate':None})
        finally:
            plt.close(fig)
    return path


def render_controlled_budget_results(path, analysis):
    from matplotlib.ticker import PercentFormatter

    caps = (6, 12, 24)
    results = analysis['by_update_cap']
    deadline = analysis['failed_requests_time_limit_seconds']
    if not analysis['includes_equivalent_frontend_wall']:
        raise ValueError('Controlled budget times must include the measured public frontend')
    if set(results) != {str(cap) for cap in caps} or any(set(results[str(cap)]) != set(METHODS) for cap in caps):
        raise ValueError('Controlled budget figure requires the three registered caps and all six methods')
    plt = _figure_settings()
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = (
        ('#4477AA', 'o', 'solid'), ('#BB6611', '^', 'dotted'), ('#228833', 's', 'dashed'),
        ('#666666', 'x', 'dotted'), ('#AA3377', 'D', 'dashdot'), ('#332288', 'v', 'solid'),
    )
    with plt.rc_context({'pdf.fonttype':42}):
        fig = plt.figure(figsize=(7.1,4.55),layout='constrained')
        grid = fig.add_gridspec(2,2)
        candidate_ax = fig.add_subplot(grid[0,0])
        task_ax = fig.add_subplot(grid[0,1])
        time_ax = fig.add_subplot(grid[1,:])
        try:
            for name,(color,marker,linestyle) in zip(METHODS,styles,strict=True):
                rows = [results[str(cap)][name] for cap in caps]
                if any((row['tasks'],row['candidates']) != (16,48) for row in rows):
                    raise ValueError('Controlled budget figure requires 16 tasks and 48 requests per method and cap')
                style = dict(label=name,color=color,marker=marker,linestyle=linestyle,markersize=4.2,
                             markerfacecolor='white' if name != 'B5' else color,linewidth=1.25)
                candidate_ax.plot(caps,[100*row['candidate_passes']/row['candidates'] for row in rows],**style)
                task_ax.plot(caps,[100*row['tasks_passed']/row['tasks'] for row in rows],**style)
                time_ax.plot(caps,[row['limited_mean_first_valid_seconds'] for row in rows],**style)
            candidate_ax.set(ylabel='Candidates strictly accepted')
            task_ax.set(ylabel='Tasks with a strict pass')
            for axis in (candidate_ax,task_ax):
                axis.set(yticks=[0,25,50,75,100],ylim=(-3,105))
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
            time_ax.set(xlabel='Gradient evaluation cap per candidate',
                        ylabel='Limited mean time to\nfirst strict pass (s)',ylim=(0,1.1*deadline))
            for label,axis in zip(('(a)','(b)','(c)'),(candidate_ax,task_ax,time_ax),strict=True):
                axis.set(xticks=caps,xlim=(5,25))
                axis.text(.025,.985,label,transform=axis.transAxes,va='top')
            handles,labels = candidate_ax.get_legend_handles_labels()
            fig.legend(handles,labels,loc='outside upper center',frameon=False,ncols=len(METHODS))
            fig.savefig(path,metadata={'Title':'Test96 controlled-budget subset','CreationDate':None})
        finally:
            plt.close(fig)
    return path


def main():
    campaign = ROOT/'artifacts/ffgd/v2'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--controlled-budget',action='store_true')
    args = parser.parse_args()
    if args.controlled_budget:
        task_id,source,filename,scope,render = ('T54','budget','controlled_budget_subsets.pdf',
                                               'REGISTERED_TEST96_BUDGET_SUBSET',render_controlled_budget_results)
    else:
        task_id,source,filename,scope,render = ('T53','test96','registered_planning.pdf',
                                               'REGISTERED_TEST96_PLANNING_RESULTS',render_primary_results)
    analysis_file = campaign/'benchmarks'/source/'analysis.json'
    record = read_json(campaign/'campaign_state.json')['work_units'][task_id]
    if record['status'] != 'DONE':
        raise ValueError(f'The registered Test96 analysis is pending for {task_id}')
    expected = next(row['sha256'] for row in record['outputs'] if Path(row['path']).resolve()==analysis_file.resolve())
    check_digest(analysis_file,expected)
    target = args.output or campaign/'logs/test96_primary_preview'/filename
    output = render(target.resolve(),read_json(analysis_file))
    atomic_json(output.with_suffix('.json'),dict(scope=scope,
                analysis=str(analysis_file),analysis_sha256=expected,figure=str(output),figure_sha256=digest(output),
                plotting_script_sha256=digest(Path(__file__).resolve()),task_id=task_id))
    print(output)


if __name__=='__main__':
    main()
