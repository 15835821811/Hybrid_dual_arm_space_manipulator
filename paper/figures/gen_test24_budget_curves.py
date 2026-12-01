"""Draw the paper budget curves and export the associated summary table."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


METHODS = (
    ('guided', 'FFGD', '#0072B2', '-', 'o'),
    ('quintic', 'Quintic + physics', '#D55E00', '--', 's'),
    ('post', 'Diffusion + post-refinement', '#009E73', '-.', '^'),
    ('bare', 'Unguided diffusion', '#555555', ':', 'x'),
)


def budget_figure(analysis, directory):
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'savefig.dpi': 300,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), sharey=True)
    fig.subplots_adjust(bottom=.29, wspace=.27)
    for ax, metric, denominator, ylabel in zip(
            axes, ('candidate_passes', 'tasks_passed'), ('candidates', 'tasks'),
            ('Feasible candidates (%)', 'Tasks with a feasible candidate (%)')):
        for key, label, color, line, marker in METHODS:
            outcome = analysis['overall'][key]
            counts = outcome['wall_curve']
            times = [row['seconds'] for row in counts]
            values = [100 * row[metric] / outcome[denominator] for row in counts]
            ax.plot(times, values, label=label, color=color, linestyle=line, marker=marker,
                    markersize=4, linewidth=1.45)
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator(times))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax.minorticks_off()
        ax.set_ylim(-2, 102)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Wall-clock deadline (s)')
        ax.grid(axis='y', color='0.90', linewidth=.5)
        ax.set_axisbelow(True)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .005))
    fig.savefig(directory / 'test24_budget_curves.pdf', bbox_inches='tight')
    fig.savefig(directory / 'test24_budget_curves.png', bbox_inches='tight')
    plt.close(fig)


def summary_table(analysis, directory):
    def number(stats, metric, digits):
        value = stats.get(metric)
        return '--' if value is None else f'{value["median"]:.{digits}f}'

    rows = []
    for key, label, *_ in METHODS:
        outcome = analysis['overall'][key]
        errors = outcome['all_candidates']
        row = (label, f'{outcome["candidate_passes"]}/{outcome["candidates"]}',
               f'{outcome["tasks_passed"]}/{outcome["tasks"]}', number(errors, 'terminal_position_mm', 2),
               number(errors, 'terminal_rotation_deg', 3), f'{outcome["task_wall_seconds"]["median"]:.2f}')
        rows.append(' & '.join(row) + r' \\')
    lines = [
        r'\begin{table}[t]', r'\centering',
        r'\caption{Strict planning feasibility on 24 frozen tasks with three paired trials per task. Position and orientation are the median over measured candidates of the worse of the two terminal-tip errors. Time includes all three candidates, initialization, and independent validation.}',
        r'\label{tab:test24}', r'\begin{tabular}{lrrrrr}', r'\toprule',
        r'Method & Candidates & Tasks & Pos. (mm) & Rot. ($^\circ$) & Time (s) \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}',
    ]
    (directory / 'TABLE_test24.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    outcome = json.loads(args.analysis.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    budget_figure(outcome, args.output)
    summary_table(outcome, args.output)


if __name__ == '__main__':
    main()
