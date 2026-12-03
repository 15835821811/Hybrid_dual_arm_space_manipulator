"""Build paper tables and figures from immutable, completed campaign evidence."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from ffgd.orchestration import atomic_json
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_v2_guidance_ablation import stage_outputs
from ffgd_v2_test96 import analyze as analyze_test96


def _figure_settings():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.family':'serif', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                                'axes.grid':False, 'axes.labelsize':10, 'legend.fontsize':8,
                                'savefig.dpi':300, 'savefig.bbox':'tight', 'mathtext.fontset':'stix'})
    import matplotlib.pyplot as plt
    return plt


def _make_figures(folder, analysis, comparison):
    plt = _figure_settings()
    folder.mkdir(parents=True, exist_ok=True)
    budget, axes = plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    methods = tuple(analysis['methods'])
    palette = plt.get_cmap('tab10')
    for index, name in enumerate(methods):
        method = analysis['methods'][name]
        operations = method['fixed_physics_curve']
        clocks = method['wall_curve']
        style = dict(label=name, marker=('o','^','s','x','D','v')[index], markersize=3.1,
                     color=palette(index), linewidth=1.2)
        axes[0].plot([row['limit']['gradient_evaluations'] for row in operations],
                     [100*row['tasks_passed']/method['tasks'] for row in operations], **style)
        axes[1].plot([row['seconds'] for row in clocks],
                     [100*row['tasks_passed']/method['tasks'] for row in clocks], **style)
    axes[0].set(xlabel='Cumulative gradient allowance per task', ylabel='Tasks with a valid candidate (%)', ylim=(0,103))
    axes[1].set(xlabel='Wall-clock allowance per task (s)', ylim=(0,103))
    axes[1].legend(frameon=False,ncols=2,loc='best')
    budget_file=folder/'ffgd_v2_budget.pdf'
    budget.savefig(budget_file)
    plt.close(budget)
    pareto, ax = plt.subplots(figsize=(5.,3.2),layout='constrained')
    for index,name in enumerate(methods):
        eligible = [row['motion_quality'] for case in comparison['cases'] for row in case['arms'][name]['records']
                    if row['status']=='PLAN_VALID']
        if not eligible:
            continue
        x = [100*point['peak_torque_ratio'] for point in eligible]
        y = [point['normalized_acceleration_integral'] for point in eligible]
        ax.scatter(x,y,label=name,s=7,alpha=.26,color=palette(index),linewidths=0,rasterized=True)
        selected = [case['arms'][name]['records'][case['arms'][name]['selection']]['motion_quality']
                    for case in comparison['cases'] if case['arms'][name]['selection'] is not None]
        ax.scatter([100*point['peak_torque_ratio'] for point in selected],
                   [point['normalized_acceleration_integral'] for point in selected],
                   color=palette(index),marker='+',s=15,linewidths=.7)
    ax.set(xlabel='Peak nominal torque (% of channel limit)',ylabel='Normalized acceleration integral')
    ax.legend(frameon=False,ncols=3)
    pareto_file=folder/'ffgd_v2_pareto.pdf'
    pareto.savefig(pareto_file)
    plt.close(pareto)
    failure, ax=plt.subplots(figsize=(6.8,3.0),layout='constrained')
    failure_counts=[]
    for name in methods:
        reasons=Counter()
        for case in comparison['cases']:
            for candidate in case['arms'][name]['records']:
                if candidate['status']!='PLAN_VALID':
                    reasons.update(candidate['failures'] or [candidate['status'].lower()])
        failure_counts.append(reasons)
    categories=sorted(set().union(*(counter.keys() for counter in failure_counts)))
    if categories:
        table=np.array([[counts[category] for category in categories] for counts in failure_counts])
        plot=ax.imshow(table,aspect='auto',cmap='Blues')
        ax.set(xticks=np.arange(len(categories)),yticks=np.arange(len(methods)),yticklabels=methods)
        ax.set_xticklabels([name.replace('_',' ') for name in categories],rotation=30,ha='right')
        for i,j in np.ndindex(table.shape):
            ax.text(j,i,str(table[i,j]),ha='center',va='center',color='white' if table[i,j]>.60*table.max() else '#162536',fontsize=7)
        failure.colorbar(plot,ax=ax,label='Candidates with the recorded failure')
    else:
        ax.text(.5,.5,'All registered candidates passed',ha='center')
        ax.set_axis_off()
    failure_file=folder/'ffgd_v2_failures.pdf'
    failure.savefig(failure_file)
    plt.close(failure)
    return [budget_file,pareto_file,failure_file]


def _audit_architecture(root, comparison, output):
    calls = Counter()
    trajectories = 0
    for case in comparison['cases']:
        for name,arm in case['arms'].items():
            run=Path(arm['run'])
            architecture=read_json(run/'architecture_sentinel.json')
            if architecture['forbidden_calls'] or not architecture['file_audit_enforced']:
                raise ValueError(f'Unverified online data reads: {run}')
            saved=read_json(run/'planning_result.json')
            for candidate in saved['records']:
                if candidate.get('validated') and not candidate['validation']['input_unchanged']:
                    raise ValueError(f'Native validation changed its input: {run}')
                if name=='B5' and candidate.get('sampled'):
                    if not candidate['network_consumed_each_ddim_output'] or candidate['post_sampling_trajectory_repair_calls'] != 0:
                        raise ValueError(f'Guidance was not consumed in the denoising chain: {run}')
                    calls['nonfinal_guided_steps_consumed']+=candidate['nonfinal_guided_steps_consumed']
                trajectories+=1
            calls[name]+=1
    tests=subprocess.run([sys.executable,'-m','pytest','-q','ffgd/tests'],cwd=root,text=True,encoding='utf-8',
                         errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONUTF8='1'))
    log=output/'regression.log'
    log.write_text(tests.stdout,encoding='utf-8')
    if tests.returncode:
        raise RuntimeError(f'FFGD regression failed: {log}')
    receipt=output/'architecture_audit.json'
    atomic_json(receipt,dict(exact_candidate_rows=trajectories, paired_artifacts=dict(calls),
                            guard_quality='public-data-only runtime guard', validation_pure=True,
                            regression_sha256=digest(log), test_exit=tests.returncode))
    return receipt,log


def _main_table(analysis):
    lines=[r'\begin{table}[tbp]',r'\centering',r'\small',
           r'\caption{Frozen Test96 planning, native execution, and complete recorded-input replay.}',
           r'\label{tab:ffgd-v2-test96}',r'\begin{tabular}{lrrrr}',r'\toprule',
           r'Method & Valid candidates & Tasks with a valid plan & Execution valid & Replay valid\\',r'\midrule']
    for label,row in analysis['methods'].items():
        fields=[label,f"{row['candidate_passes']}/{row['candidates']}",f"{row['tasks_passed']}/{row['tasks']}",
                str(row['native_execution'].get('EXECUTION_VALID',0)),str(row['independent_replay'].get('REPLAY_VALID',0))]
        lines.append(' & '.join(fields)+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
    return '\n'.join(lines)


def _experiment_text(analysis):
    lines=[r'\subsection{Frozen world-task comparison}',r'\input{figures/ffgd_v2_main_table}',
           'We tested 96 new tasks with three paired candidate seeds and six methods. The four strata crossed short and regular horizons with tight and roomy scene clearance. B0 uses quintic initialization and B1 uses randomized spline initialization. B2 uses floating-base endpoint estimates and nonlearned multimode initialization. B3 uses bare diffusion, B4 adds physical refinement after diffusion, and B5 applies the physical steps during denoising. Independent native verification used the numerical acceptance limits for both terminal world poses and whole-body physical constraints.']
    for key, result in analysis['primary_paired_contrasts'].items():
        a,b=key.split('_minus_')
        low,high=[100*value for value in result['ci95']]
        text=(f'The {a} minus {b} paired difference was {100*result["difference"]:+.2f} percentage points '
              f'(task-cluster 95\\% interval {low:+.2f} to {high:+.2f} points, Holm-adjusted $p={result["holm_p_value"]:.3f}$).')
        lines.append(text)
    for stem,label,caption in [
        ('budget','budget','Task success under cumulative physical charges and wall-clock limits. The physical panel jointly limits gradient, metric-refresh and energy queries.'),
        ('pareto','pareto','Peak torque and normalized acceleration for valid candidates. Crosses show candidates selected by the six-dimensional Pareto procedure.'),
        ('failures','failures','Failure gates for all rejected candidates. A candidate can contribute to more than one gate.')]:
        lines.extend([r'\begin{figure}[tbp]',r'\centering',
                      r'\includegraphics[width=.91\linewidth]{figures/ffgd_v2_'+stem+'}',
                      r'\caption{'+caption+'}',r'\label{fig:ffgd-v2-'+label+'}',r'\end{figure}'])
    return '\n\n'.join(lines)+'\n'


def _method_text():
    return r"""\subsection{World-task conditioned residual prior}
Each family shares the public initial state, scene, time horizon and target world poses. Its retained motions satisfy a common independent native verifier and may end at different joint and base configurations. The inputs include world poses and obstacles expressed in the initial base frame. The physical propagation and independent geometric checks retain world coordinates.

The auxiliary joint target is estimated from fixed-base inverse kinematics and refined with differentiable propagation of complete floating-base references. The model receives the public estimate, its residual, joint clearance and an availability flag. During training, masking the estimate changes both the flag and the residual reference. With an available estimate, a rest-to-rest quintic is fitted to the cubic spline basis. With a masked estimate, the reference is the constant initial configuration. The known boundary component is imposed by the affine spline codec. This leaves 306 interior coordinates and 17 terminal coordinates.

We use the existing velocity-prediction Transformer and exponential moving average. Online guidance applies bounded physical steps in the full free space. The step objective prioritizes pose, geometry, motion and torque violations. When the feasibility penalty is below the numerical activation threshold, the step minimizes a separate dimensionless load, smoothness, clearance and base-motion objective under the same feasibility guard. The timing ablation chooses how guidance is transported through DDIM and how its fixed allowance is distributed. The total accounting includes every public endpoint estimate. Valid candidates are filtered for Pareto dominance and ranked by a weighted dimensionless score.
"""


def _conclusion_text(analysis):
    verdict=analysis['primary_paired_contrasts']
    statements=[]
    for key,title in (('B4_minus_B2','the learned prior'),('B5_minus_B4','guidance during denoising'),('B5_minus_B2','the complete method')):
        effect = verdict[key]
        low,high=effect['ci95']
        adjusted = effect['holm_p_value'] <= .05
        if low>0 and adjusted:
            statements.append(f'The frozen tasks provide evidence of a planning acceptance gain for {title}.')
        elif high<0 and adjusted:
            statements.append(f'The frozen tasks favor the comparator for the contrast evaluating {title}.')
        else:
            statements.append(f'The comparison leaves a planning acceptance advantage for {title} unresolved after multiplicity adjustment.')
    scope = ('The planning, execution and replay results apply to the stated simulation conditions, physical thresholds '
             'and candidate budgets. Whole-robot geometry is verified numerically on the independently refined time grid.')
    return '\n\n'.join([' '.join(statements), *_capability_limits(analysis), scope])+'\n'


def _capability_limits(analysis):
    """Tie unmet reference targets to recorded outcomes at their original denominator."""
    targets=analysis['research_targets']
    methods=analysis['methods']
    guided=methods['B5']

    def gate_counts(entries):
        leading=Counter(entries).most_common(2)
        return ', '.join(f'{name.lower().replace("_"," ")} ({count})' for name,count in leading)

    labels = {
        'bare_approximate_pose_rate':'the bare diffusion approximate pose rate',
        'strict_candidate_rate':'the guided candidate acceptance rate',
        'task_any_strict_rate':'the guided task acceptance rate',
        'nonstraight_candidate_rate':'the guided candidate acceptance rate on nonstraight tasks',
    }
    evidence = {
        'bare_approximate_pose_rate':methods['B3']['approximate_pose']['outcomes'],
        'strict_candidate_rate':guided['failure_entries'],
        'task_any_strict_rate':guided['failed_task_candidate_failure_entries'],
        'nonstraight_candidate_rate':guided['nonstraight_candidates']['failure_entries'],
    }
    paragraphs=[]
    for key,label in labels.items():
        target=targets[key]
        if target['status'] != 'BELOW_TARGET':
            continue
        outcomes = {name:count for name,count in evidence[key].items() if name!='near'}
        prefix = (f"{label.capitalize()} was {target['hits']}/{target['count']} "
                  f"({100*target['observed']:.1f}\\%) against a {100*target['target']:.0f}\\% research target.")
        if outcomes:
            prefix += f' The largest recorded failure counts were {gate_counts(outcomes)}.'
        paragraphs.append(prefix)
    for key in ('B4_minus_B2','B5_minus_B4'):
        target=targets[key]
        if target['status']=='BELOW_TARGET':
            effect=analysis['primary_paired_contrasts'][key]
            a,b=key.split('_minus_')
            paragraphs.append(f"The observed {a} minus {b} difference was {100*target['observed']:+.2f} percentage points "
                              f"against a {100*target['target']:.0f}-point reference. The methods favored {a} on "
                              f"{effect['better_tasks']} tasks, favored {b} on {effect['worse_tasks']}, "
                              f"and tied on {effect['tied_tasks']}.")
    motion=targets['motion_quality_B5_minus_B2']
    if motion['effect'] is None:
        paragraphs.append('The paired motion-quality comparison requires tasks with a valid selected plan from both B2 and B5.')
    else:
        delta=motion['effect']
        lo,hi=delta['ci95']
        paragraphs.append(f"Across {motion['tasks']} tasks with valid plans from both B2 and B5, the mean B5 minus B2 "
                          f"weighted score was {delta['difference']:+.4f} "
                          f"(paired 95\\% interval {lo:+.4f} to {hi:+.4f}, lower scores indicate better quality).")
    return paragraphs


def _campaign_summary(paper, state, analysis):
    hint=read_json(stage_outputs(state,'S1')['analysis.json'])
    prior=read_json(stage_outputs(state,'S3')['analysis.json'])
    selected=read_json(stage_outputs(state,'S3')['selected_prior.json'])
    guidance=read_json(stage_outputs(state,'S4')['analysis.json'])
    rows=['# FFGD V2 冻结实验结果','',
          '## Hint16 公开终点提示','',
          '| 提示与预算 | 五次优化 | 后精化 | 去噪内引导 | 裸扩散近似命中 |',
          '|---|---:|---:|---:|---:|']
    for arm,title in [('fixed','固定基座'),('floating_unbilled','浮动基座，未扣前端'),('floating_matched','浮动基座，总预算匹配')]:
        observed=hint['methods'][arm]
        values=[f"{observed[key]['candidate_passes']}/{observed[key]['candidates']}" for key in ('quintic','post','guided')]
        values.append(f"{observed['bare']['near_passes']}/{observed['bare']['candidates']}")
        rows.append('| '+' | '.join([title,*values])+' |')
    rows.extend(['','## 条件先验','',
                 '| 模型 | 初始消融近似命中 | 初始消融严格通过 |','|---|---:|---:|'])
    for name, values in sorted(prior['rounds'][0]['methods'].items()):
        rows.append(f"| {name} | {values['near']}/{values['requested_candidates']} | {values['strict']}/{values['requested_candidates']} |")
    rows.extend(['',f"选定 {selected['selected']}，规模决策为 {selected['scaling']['status']}。",
                 '','## 去噪内引导时机','',
                 '| 配置 | 严格通过 | 任务通过 | 拉回量中位数 |','|---|---:|---:|---:|'])
    for name, report in guidance['methods'].items():
        pullback=report['observed_directional_pullback']
        number='—' if pullback is None else f"{pullback['median']:.3f}"
        rows.append(f"| {name} | {report['candidate_passes']}/{report['candidates']} | {report['tasks_passed']}/{report['tasks']} | {number} |")
    rows.extend(['',f"独立开发集选定 {guidance['selected']}。",'','## 正式 Test96','',
                 '| 方法 | 合格候选 | 有合格计划的任务 | 原生执行通过 | 独立重放通过 |',
                 '|---|---:|---:|---:|---:|'])
    for name, report in analysis['methods'].items():
        rows.append(f"| {name} | {report['candidate_passes']}/{report['candidates']} | {report['tasks_passed']}/{report['tasks']} | "
                    f"{report['native_execution'].get('EXECUTION_VALID',0)}/{report['tasks']} | "
                    f"{report['independent_replay'].get('REPLAY_VALID',0)}/{report['tasks']} |")
    rows.extend(['','| 主要对照 | 候选通过差，百分点 | 任务整簇 95% 区间 | Holm 校正 p |','|---|---:|---:|---:|'])
    for name, effect in analysis['primary_paired_contrasts'].items():
        lo,hi=[value*100 for value in effect['ci95']]
        rows.append(f"| {name.replace('_minus_',' − ')} | {100*effect['difference']:+.2f} | {lo:+.2f} 至 {hi:+.2f} | {effect['holm_p_value']:.3f} |")
    rows.extend(['','## 预设研究目标','',
                 '| 指标 | 实测 | 目标 | 判定 |','|---|---:|---:|---|'])
    targets=analysis['research_targets']
    names={'bare_approximate_pose_rate':'纯扩散近似命中','strict_candidate_rate':'去噪内引导候选严格通过',
           'task_any_strict_rate':'去噪内引导任务成功','nonstraight_candidate_rate':'非直达候选严格通过'}
    for key,label in names.items():
        item=targets[key]
        rows.append(f"| {label} | {item['hits']}/{item['count']}（{item['observed']:.1%}） | {item['target']:.0%} | "
                    f"{'达到' if item['status']=='MET' else '低于目标'} |")
    for key in ('B4_minus_B2','B5_minus_B4'):
        item=targets[key]
        rows.append(f"| {key.replace('_minus_',' − ')} | {100*item['observed']:+.2f} 个百分点 | "
                    f"{100*item['target']:.0f} 个百分点 | {'达到' if item['status']=='MET' else '低于参考目标'} |")
    motion=targets['motion_quality_B5_minus_B2']
    if motion['effect']:
        effect=motion['effect']
        lo,hi=effect['ci95']
        rows.extend(['',f"B2 和 B5 均有合格方案的 {motion['tasks']} 个任务中，"
                     f"B5 的加权质量分减去 B2 为 {effect['difference']:+.4f}，"
                     f"任务配对 95% 区间为 {lo:+.4f} 至 {hi:+.4f}。分值越低表示质量越高。"])
    else:
        rows.extend(['','B2 和 B5 共有合格方案的任务数为 0，配对运动质量差缺少观测。'])
    rows.extend(['','全部运行分母、失败与原始输入输出见 [实验追踪](EXPERIMENT_TRACKER_V2.md)。',''])
    destination=paper/'FFGD_V2_CAMPAIGN_RESULTS.md'
    destination.write_text('\n'.join(rows),encoding='utf-8')
    return destination


def run_paper(root, output, campaign, progress):
    state=read_json(output.parent.parent/'campaign_state.json')
    evidence=stage_outputs(state,'S5')
    analysis=read_json(evidence['analysis.json'])
    check_digest(evidence['comparison.json'],analysis['comparison_sha256'])
    comparison=read_json(evidence['comparison.json'])
    protocol_file=root/'configs/ffgd/v2/test96.json'
    check_digest(protocol_file,comparison['inputs']['config_sha256'])
    reproduced=analyze_test96(comparison['cases'],read_json(protocol_file))
    saved = dict(analysis)
    saved.pop('comparison_sha256')
    if reproduced != saved:
        raise ValueError('Test96 statistics changed during paper generation')
    progress(dict(operation='AUDIT_PRODUCTION_AND_RUN_REGRESSION',tasks=len(comparison['cases'])))
    architecture,regression=_audit_architecture(root,comparison,output)
    progress(dict(operation='BUILD_PAPER_FROM_VERIFIED_RESULTS'))
    paper=root/'paper'
    figures=_make_figures(paper/'figures',analysis,comparison)
    table=paper/'figures/ffgd_v2_main_table.tex'
    table.write_text(_main_table(analysis),encoding='utf-8')
    sections=[]
    for name, content in (('method',_method_text()),('experiments',_experiment_text(analysis)),
                          ('conclusion',_conclusion_text(analysis))):
        target=paper/'sections'/f'v2_{name}.tex'
        target.write_text(content,encoding='utf-8')
        sections.append(target)
    provenance=output/'paper_evidence.json'
    sources={phase:{name:digest(path) for name,path in stage_outputs(state,phase).items()}
             for phase in ('S0','S1','S2','S3','S4','S5')}
    generated=figures+[table,*sections,_campaign_summary(paper,state,analysis)]
    atomic_json(provenance,dict(data_sources=sources, reports={path.relative_to(root).as_posix():digest(path) for path in generated},
                                figures_open_from='paper/main.tex', exact_test_denominator=1728))
    return dict(status='PASSED',outputs=[provenance,architecture,regression,*generated],budget=dict(test_tasks=96),
                summary='主结果表、预算曲线、Pareto 图、失败归因与论文增补章节已从冻结证据生成')
