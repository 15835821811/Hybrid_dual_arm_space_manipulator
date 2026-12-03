"""Plot the completed, paired Hint16 development diagnostic."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ffgd.orchestration import atomic_json
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_v2_paper import _figure_settings


HINT16_CAPTION = (
    r'Paired endpoint errors on the Hint16 development tasks. '
    r'(a) Worst-tip position error of 16 synchronous references under free-floating propagation. '
    r'H0 uses a fixed-base estimate and H1 estimates the endpoint with synchronous free-floating propagation. '
    r'(b,c) Worst-tip terminal position and orientation errors after unguided diffusion '
    r'with the same three seeds per task and V1 checkpoint. '
    r'Connecting lines link the same task in (a) or task and seed in (b,c). '
    r'Horizontal bars mark medians. A near-envelope hit requires errors of at most 20\,mm '
    r'and $3.5^\circ$ at both tips. Strict planning acceptance also requires all physical gates.'
)


def render_hint16(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    analysis_file, comparison_file, protocol_file = (source/name for name in ('analysis.json', 'comparison.json', 'protocol.json'))
    analysis, comparison = read_json(analysis_file), read_json(comparison_file)
    check_digest(comparison_file, analysis['comparison_sha256'])
    check_digest(protocol_file, comparison['protocol_sha256'])
    protocol = read_json(protocol_file)['protocol']
    cases, seeds = comparison['cases'], protocol['candidate_seeds']
    if (len(cases) != 16 or len({case['id'] for case in cases}) != 16 or analysis['independent_tasks'] != 16
            or len(seeds) != 3 or len(set(seeds)) != 3 or seeds != analysis['candidate_seeds']):
        raise ValueError('Hint16 figure requires all 16 tasks and three paired seeds')
    reference, position, rotation = (dict(H0=[], H1=[]) for _ in range(3))
    strict = dict(H0=0, H1=0)
    inputs = {str(file): digest(file) for file in (analysis_file, comparison_file, protocol_file)}
    for case in cases:
        estimate_file = Path(case['estimate_path'])
        check_digest(estimate_file, case['estimate_sha256'])
        inputs[str(estimate_file)] = case['estimate_sha256']
        estimate = read_json(estimate_file)
        noises = {}
        for hint in ('H0', 'H1'):
            tips = estimate[hint.lower()]['tips']
            if len(tips) != 2:
                raise ValueError(f'Missing reference tip measurements for {case["id"]}/{hint}')
            reference[hint].append(1e3 * max(row['position_error_m'] for row in tips))
            records = case['arms'][hint]['bare']['records']
            by_seed = {row['seed']: row for row in records}
            if len(records) != len(seeds) or set(by_seed) != set(seeds):
                raise ValueError(f'Missing paired candidates for {case["id"]}/{hint}')
            position[hint].extend(by_seed[seed]['terminal_position_mm'] for seed in seeds)
            rotation[hint].extend(by_seed[seed]['terminal_rotation_deg'] for seed in seeds)
            noises[hint] = [by_seed[seed]['initial_noise_hash'] for seed in seeds]
            strict[hint] += sum(row['status'] == 'PLAN_VALID' for row in records)
        if not all(noises['H0']) or noises['H0'] != noises['H1']:
            raise ValueError(f'Initial noise differs between paired Hint16 candidates: {case["id"]}')
    arrays = [np.column_stack((sample['H0'], sample['H1'])).astype(float)
              for sample in (reference, position, rotation)]
    if any(not np.all(np.isfinite(values) & (values > 0)) for values in arrays):
        raise ValueError('Hint16 figure requires recorded positive errors on the log axes')
    envelope = (1e3 * protocol['pose_envelope_m'], protocol['pose_envelope_deg'])
    near = ((arrays[1] <= envelope[0]) & (arrays[2] <= envelope[1])).sum(axis=0)
    metrics = {}
    for index, hint in enumerate(('H0', 'H1')):
        bare = analysis['methods'][hint]['bare']
        medians = [float(np.median(values[:, index])) for values in arrays]
        np.testing.assert_allclose(medians,
                                   [1e3 * analysis['frontend'][hint]['reference_position_error_m']['median'],
                                    bare['all_candidates']['terminal_position_mm']['median'],
                                    bare['all_candidates']['terminal_rotation_deg']['median']],
                                   rtol=1e-12, atol=1e-12)
        if (near[index] != bare['near_passes'] or strict[hint] != bare['candidate_passes']
                or bare['candidates'] != len(cases)*len(seeds)):
            raise ValueError(f'Hint16 {hint} plotted denominators differ from the verified analysis')
        metrics[hint] = dict(reference_pairs=len(cases), unguided_candidates=bare['candidates'],
                             near_passes=int(near[index]), strict_passes=strict[hint],
                             median_reference_position_mm=medians[0], median_unguided_position_mm=medians[1],
                             median_unguided_rotation_deg=medians[2])
    output.mkdir(parents=True, exist_ok=True)
    pdf, receipt = output/'ffgd_v2_hint16.pdf', output/'ffgd_v2_hint16.json'
    contract = dict(scope='HINT16_DEVELOPMENT_DIAGNOSTIC', input_sha256=inputs,
                    plot_source_sha256=digest(__file__), envelope_mm=envelope[0],
                    envelope_deg=envelope[1], metrics=metrics)
    if receipt.is_file():
        saved = read_json(receipt)
        check_digest(pdf, saved.pop('figure_sha256'))
        if saved != contract:
            raise ValueError(f'Existing Hint16 plot has different inputs or source: {receipt}')
        return pdf, receipt

    plt = _figure_settings()
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.65), layout='constrained')
    labels = ('Reference position error (mm)', 'Unguided position error (mm)', 'Unguided orientation error (deg)')
    for index, (axis, values, label) in enumerate(zip(axes, arrays, labels, strict=True)):
        axis.set(yscale='log', ylim=(.75 * values.min(), 1.55 * values.max()), xlim=(-.35, 1.35),
                 xticks=(0, 1), xticklabels=('H0', 'H1'), ylabel=label)
        axis.text(.04, .95, f'({chr(97 + index)})', transform=axis.transAxes, va='top', fontweight='bold')
        axis.plot((0, 1), values.T, color='#8b8b8b', alpha=.34 if index == 0 else .18,
                  linewidth=.65, zorder=1)
        axis.scatter(np.zeros(len(values)), values[:, 0], facecolors='white', edgecolors='#a55433',
                     marker='o', s=16, linewidths=.7, zorder=3)
        axis.scatter(np.ones(len(values)), values[:, 1], color='#216476', marker='^',
                     s=16, linewidths=0, zorder=3)
        for group, median in enumerate(np.median(values, axis=0)):
            axis.hlines(median, group-.14, group+.14, color='#202020', linewidth=1.4, zorder=4)
        if index > 0:
            axis.axhline(envelope[index-1], color='#545454', linewidth=.8, linestyle='--', zorder=0)
            limit_label = f'{envelope[0]:g} mm' if index == 1 else f'{envelope[1]:g} deg'
            axis.text(.5, envelope[index-1], limit_label, fontsize=7, va='bottom', ha='center',
                      bbox=dict(facecolor='white', edgecolor='none', pad=.5), zorder=5)
    axes[1].set_xticklabels([f'{hint}\n{row["near_passes"]}/{row["unguided_candidates"]} near'
                             for hint, row in metrics.items()])
    temporary = pdf.with_suffix('.pdf.tmp')
    with plt.rc_context({'pdf.fonttype': 42}):
        figure.savefig(temporary, format='pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(figure)
    temporary.replace(pdf)
    atomic_json(receipt, dict(contract, figure_sha256=digest(pdf)))
    return pdf, receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'artifacts/ffgd/v2/diagnostics/hint16')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/ffgd/v2/figures')
    options = parser.parse_args()
    for artifact in render_hint16(options.source, options.output):
        print(artifact)
