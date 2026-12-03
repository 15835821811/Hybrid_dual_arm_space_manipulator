"""Software fixtures for truthful T71 publication; these are not physics results."""
from collections import Counter
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_reporting as reporting
from ffgd.v2.history import digest, read_json


ROOT = Path(__file__).resolve().parents[2]


def commit_figure_fixture(work):
    output=work.output
    audit=output/'reports/figure_audit.json'
    figures=[output/'figures'/f'{stem}.pdf' for stem,_,_ in reporting._TEST96_PAPER_FIGURES]
    atomic_json(audit,dict(inputs_sha256={str(path):digest(path) for path in reporting._report_paths(work)},
                           figure_sha256={str(path):digest(path) for path in figures}))
    path=output/'campaign_state.json'
    state=read_json(path)
    state['work_units']['T70']=dict(status='DONE',outputs=[dict(path=str(audit),sha256=digest(audit))])
    atomic_json(path,state)


def fixture_work(tmp_path, *, selected=None, transport='retain_network_noise'):
    root=tmp_path/'software_checkout'
    output=root/'artifacts/ffgd/v2'
    sections=root/'paper/sections'
    sections.mkdir(parents=True)
    shutil.copyfile(ROOT/'paper/main.tex',root/'paper/main.tex')
    shutil.copyfile(ROOT/'paper/references.bib',root/'paper/references.bib')
    shutil.copytree(ROOT/'paper/figures',root/'paper/figures')
    for source in (ROOT/'paper/sections').glob('0*.tex'):
        shutil.copyfile(source,sections/source.name)
    work=SimpleNamespace(root=root,output=output)
    selected=selected or {}
    comparison=output/'benchmarks/test96/comparison.json'
    atomic_json(comparison,dict(scope='SOFTWARE_FIXTURE_ONLY'))
    methods={f'B{i}':dict(candidates=288,candidate_passes=int(f'B{i}' in selected),tasks=96,
                           tasks_passed=int(f'B{i}' in selected)) for i in range(6)}
    for name,row in methods.items():
        outcomes=(dict(near=3,position_only=120,orientation_only=10,position_and_orientation=148,unmeasured_pose=7)
                  if name=='B3' else dict(near=row['candidate_passes'],position_only=288-row['candidate_passes']))
        row['approximate_pose']=dict(candidates=288,near=outcomes['near'],outcomes=outcomes,
                                     position_envelope_mm=20.,orientation_envelope_deg=3.5)
    effect=dict(difference=0.,ci95=[-.1,.1],holm_p_value=1.,meets_joint_advantage_criterion=False,
                practical_candidate_difference=.10)
    analysis=output/'benchmarks/test96/analysis.json'
    atomic_json(analysis,dict(comparison_sha256=digest(comparison),methods=methods,
                             research_targets=dict(bare_approximate_pose_rate=dict(
                                 hits=3,count=288,observed=3/288,target=.60,status='BELOW_TARGET')),
                             primary_paired_contrasts=dict(
                                 B4_minus_B2=dict(effect,difference=-.2,ci95=[-.3,-.1],holm_p_value=6.8433e-8),
                                 B5_minus_B4=effect,B5_minus_B2=effect)))
    audit=analysis.with_name('audit.json')
    atomic_json(audit,dict(comparison_sha256=digest(comparison),scope='SOFTWARE_FIXTURE_ONLY'))
    atomic_json(output/'reports/claim_matrix.json',dict(test96_analysis_sha256=digest(analysis),audit_sha256=digest(audit),
                                                        execution_status='PENDING_S6'))
    attempts=[]
    counts={}
    for name in methods:
        statuses=[]
        for index in range(96):
            result=(dict(plan_status='PLAN_VALID',execution_status=selected[name][0],replay_status=selected[name][1])
                    if index==0 and name in selected else
                    dict(plan_status='NO_VALID_CANDIDATE',execution_status='NOT_RUN_NO_PLAN',replay_status='NOT_RUN_NO_PLAN'))
            if result['plan_status']=='PLAN_VALID':
                native=output/'software_native'/name
                valid=result['execution_status']=='EXECUTION_VALID'
                gates=dict(world_linear_momentum=valid,world_angular_momentum=valid,task=True)
                errors=[dict(tip=0,position_m=.002 if name=='B5' else .001,rotation_rad=.005),
                        dict(tip=1,position_m=.0005,rotation_rad=.004)]
                identity=f'software_candidate_{name}'
                result.update(native_status='FINISHED',recorded_trace='execution.npz',execution_run=str(native),
                              execution_steps=1024,planned_steps=1024,selected_candidate_hash=identity,
                              execution_gates=gates,execution_task_errors=errors)
                if result['execution_status'] == 'INCOMPLETE_BUDGET':
                    result.update(execution_gates=None,execution_task_errors=None)
                else:
                    atomic_json(native/'result.json',dict(
                        execution=dict(status='FINISHED',actual_steps=1024,planned_steps=1024,candidate_hash=identity,
                                       max_joint_tracking=.001,min_clearance=.004,raw_torque_ratio=.2,
                                       linear_momentum_residual=.0005 if valid else .002,
                                       angular_momentum_residual=.0005 if valid else .002,
                                       maximum_base_translation_m=.0019,maximum_base_rotation_rad=.01),
                        acceptance=dict(status=result['execution_status'],task_errors=errors,gates=gates)))
            attempts.append(dict(id=f'task{index:03d}',method=name,selected=0 if index==0 and name in selected else None,
                                 result=result))
            statuses.append(result)
        counts[name]={key:dict(Counter(row[field] for row in statuses)) for key,field in
                      [('plan','plan_status'),('execution','execution_status'),('replay','replay_status')]}
    execution=output/'executions/test96/manifest.json'
    atomic_json(execution,dict(comparison_sha256=digest(comparison),attempts=attempts,native_requests=len(selected)))
    atomic_json(execution.with_name('replay_report.json'),dict(manifest_sha256=digest(execution),requested=len(selected),counts=counts))
    hint=output/'diagnostics/hint16/analysis.json'
    atomic_json(hint,dict(independent_tasks=16,paired_contrasts=dict(H1_minus_H0_bare=dict(near=dict(difference=.5,ci95=[.3,.7])))))
    atomic_json(output/'diagnostics/endpoint_decision.json',dict(strategy='H1',scope='SOFTWARE_FIXTURE_ONLY'))
    figure=output/'figures/ffgd_v2_hint16.pdf'
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b'%PDF SOFTWARE_FIXTURE_ONLY')
    atomic_json(figure.with_suffix('.json'),dict(figure_sha256=digest(figure),metrics={
        key:dict(strict_passes=0,unguided_candidates=48,near_passes=near) for key,near in [('H0',2),('H1',26)]}))
    atomic_json(output/'datasets/manifest.json',dict(train=dict(families=100),val=dict(families=20),accepted=600))
    atomic_json(output/'datasets/quality_report.json',dict(certified_anchor_load_coverage=dict(anchors=120,threshold=.4,
                channels={key:dict(anchors_reaching_threshold=0) for key in ('velocity','acceleration','torque')})))
    atomic_json(output/'checkpoints/main_manifest.json',dict(model='M2'))
    key={'retain_network_noise':'G2','reconstruct_noise':'G3','direct_ddim_state':'G4'}[transport]
    development_guidance=output/'ablations/guidance/comparison.json'
    atomic_json(development_guidance,dict(selected_inloop=key,methods={
        'G1':dict(tasks=12,tasks_passed=11,candidates=36,candidate_passes=30),
        key:dict(tasks=12,tasks_passed=11,candidates=36,candidate_passes=29)}))
    atomic_json(output/'ablations/freeze_manifest.json',dict(guidance=key,guidance_development_sha256=digest(development_guidance),
                configuration=dict(budget=dict(sampling=dict(guidance_transport=transport,guidance_placement='late')))))
    atomic_json(output/'ablations/conditions/comparison.json',dict(summary={
        name:dict(bare_near=0,bare_requested=48,strict_guided_candidates=0,guided_requested=48) for name in ('M0','M1','M2','M3')}))
    atomic_json(output/'ablations/guidance_contract.json',dict(verified_nonfinal_modes=['G2','G3','G4'],probes=[]))
    baseline=output/'ablations/baseline_audit.json'
    atomic_json(baseline,dict(candidates_per_method=3,tasks=[
        dict(path_diversity={
            f'B{index}': [dict(joint_path_max_rad=.1*index,tip_path_max_m=.2*index)]*3
            for index in range(1,6)}) for _ in range(4)]))
    atomic_json(output/'campaign_state.json',dict(work_units={
        'T43':dict(status='DONE',outputs=[dict(path=str(baseline),sha256=digest(baseline))])}))
    budgets={str(cap):{method:dict(candidate_passes=index+offset+2,candidates=48,tasks=16,tasks_passed=offset+3,
                                   limited_mean_first_valid_seconds=100.0+offset*15.0)
                        for index,method in enumerate(('B2','B4','B5'))}
             for offset,cap in enumerate((6,12,24))}
    atomic_json(output/'benchmarks/budget/analysis.json',dict(scope='SOFTWARE_FIXTURE_ONLY',
                failed_requests_time_limit_seconds=450,by_update_cap=budgets))
    for stem,_,_ in reporting._TEST96_PAPER_FIGURES:
        (output/'figures'/f'{stem}.pdf').write_bytes(b'%PDF SOFTWARE_FIXTURE_ONLY')
    commit_figure_fixture(work)
    return work


def claims(work):
    return read_json(work.output/'reports/claim_matrix_final.json')['claims']


def test_zero_selection_preserves_negative_results_and_t55_identity(tmp_path):
    work=fixture_work(tmp_path)
    t55=work.output/'reports/claim_matrix.json'
    old=(digest(t55),t55.stat().st_mtime_ns)
    published = reporting.render_manuscript(work)
    matrix=claims(work)
    assert matrix['learning']['status']==matrix['denoising']['status']=='UNMET'
    assert matrix['execution']['status']=='NOT_EVALUATED_NO_VALID_PLAN'
    assert matrix['execution']['methods']['B5']['not_run_no_plan']==96
    assert matrix['execution']['native_requests']==0
    assert old==(digest(t55),t55.stat().st_mtime_ns)
    assert read_json(t55)['execution_status']=='PENDING_S6'
    conclusion=(work.root/'paper/sections/v2_conclusion.tex').read_text(encoding='utf-8')
    abstract=(work.root/'paper/sections/v2_abstract.tex').read_text(encoding='utf-8')
    assert '0/288' in abstract and '0/96' in abstract and '1728' in abstract
    assert 'approximate terminal envelope for 3/288 requests' in abstract
    experiments = (work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert 'B3 & 3/288 & 120 & 10 & 148 & 7' in experiments
    assert r'Holm-adjusted $p=6.843\times 10^{-8}$' in experiments
    assert 'yielded 2, 3, 4 strict passes for B2, 3, 4, 5 for B4, and 4, 5, 6 for B5' in experiments
    assert 'a strict pass on 4/16 tasks at 12 updates and 5/16 at 24 updates' in experiments
    terminal = matrix['learning']['formal_terminal_coverage']
    assert terminal['methods']['B3']['outcomes']['unmeasured_pose']==7
    assert terminal['evidence']['sha256']==digest(work.output/'benchmarks/test96/analysis.json')
    assert 'no B5 planning-to-execution success is established' in abstract
    assert '0 of 0' not in conclusion and 'execution success rate is undefined' in conclusion
    evidence=read_json(work.output/'reports/manuscript_evidence.json')
    for path,expected in evidence['manuscript_hashes'].items():
        assert digest(path)==expected
    for name in ('02_related_work.tex','03_system_model.tex'):
        path = work.root/'paper/sections'/name
        assert path in published['outputs'] and evidence['manuscript_hashes'][str(path)] == digest(path)
    reporting.render_manuscript(work)
    assert old==(digest(t55),t55.stat().st_mtime_ns)


def test_operational_gain_with_missing_hard_verdicts_limits_attribution(tmp_path):
    work = fixture_work(tmp_path)
    output = work.output
    analysis_file = output/'benchmarks/test96/analysis.json'
    analysis = read_json(analysis_file)
    effect = analysis['primary_paired_contrasts']['B4_minus_B2']
    effect.update(difference=.2, ci95=[.1, .3], holm_p_value=.01, meets_joint_advantage_criterion=True)
    measured = dict(task_pairs_requested=96, full_physical_pair_tasks=0, evidence_scope='INFRASTRUCTURE_LIMITED')
    analysis['observation_coverage'] = dict(
        methods=dict(B2=dict(strict_verdict_candidates=0, candidate_requests=288, infrastructure_candidates=288,
                             registered_budget_limited_candidates=0)),
        primary_contrasts=dict(B4_minus_B2=measured))
    atomic_json(analysis_file, analysis)
    t55_file = output/'reports/claim_matrix.json'
    t55 = read_json(t55_file)
    t55['test96_analysis_sha256'] = digest(analysis_file)
    atomic_json(t55_file, t55)
    commit_figure_fixture(work)

    reporting.render_manuscript(work)
    finding = claims(work)['learning']
    assert finding['effect']['meets_joint_advantage_criterion']
    assert finding['status'] == 'OBSERVATION_LIMITED' and finding['observation_coverage'] == measured
    abstract = (work.root/'paper/sections/v2_abstract.tex').read_text(encoding='utf-8')
    experiments = (work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert 'operational criterion for learned initialization was met' in abstract
    assert 'complete for 0 of 96 task pairs' in abstract
    assert '288 infrastructure failures' in experiments


@pytest.mark.parametrize('selected,status,chains',[
    ({'B2':('EXECUTION_VALID','REPLAY_VALID')},'NOT_EVALUATED_NO_VALID_PLAN',0),
    ({'B2':('EXECUTION_VALID','REPLAY_VALID'),'B5':('FAILED','REPLAY_VALID')},'NO_COMPLETE_CHAIN_OBSERVED',0),
    ({'B5':('INCOMPLETE_BUDGET','REPLAY_VALID')},'NO_COMPLETE_CHAIN_OBSERVED',0),
    ({'B5':('EXECUTION_VALID','REPLAY_PARTIAL_MATCH')},'NO_COMPLETE_CHAIN_OBSERVED',0),
    ({'B5':('EXECUTION_VALID','REPLAY_VALID')},'OBSERVED_COMPLETE_CHAIN',1),
])
def test_only_same_b5_attempt_can_establish_complete_chain(tmp_path,selected,status,chains):
    work=fixture_work(tmp_path,selected=selected)
    reporting.render_manuscript(work)
    matrix=claims(work)
    assert matrix['execution']['status']==status
    execution=matrix['execution']['methods']['B5']
    assert execution['complete_chains']==chains
    assert matrix['learning']['status']=='UNMET'
    path=work.output/'reports/native_execution_quality.json'
    quality=read_json(path)
    if selected.get('B5')==('INCOMPLETE_BUDGET','REPLAY_VALID'):
        observed=quality['by_method']['B5']
        assert observed['full_recorded_horizons']==1 and observed['full_horizons']==0
        assert observed['without_full_measurements']==1 and observed['summaries']=={}
        assert observed['unmeasured_full_horizons']=={'task000':'FULL_TRACE_WITHOUT_EXECUTION_ACCEPTANCE'}
        assert execution['failed_executions_with_gate_readings']==0 and execution['replay_valid']==1
    if selected.get('B5')==('FAILED','REPLAY_VALID'):
        assert execution['execution_valid']==0 and execution['replay_valid']==1
        assert execution['execution_gate_failures']==dict(world_angular_momentum=1,world_linear_momentum=1)
        experiments=(work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
        assert 'Gate readings cover 1/1 failed execution requests.' in experiments
        assert 'B5 & 1/1 & 2.000 & 0.286 & 0.057 & 4.000 & 20.000' in experiments
        assert quality['by_method']['B5']['full_horizons']==1
        assert quality['by_method']['B5']['by_task']['task000']['execution_status']=='FAILED'
        assert quality['paired_b5_minus_b2']['median_paired_differences']['terminal_position_mm']==1.0
        assert read_json(work.output/'reports/manuscript_evidence.json')['source_hashes'][str(path)]==digest(path)


@pytest.mark.parametrize('transport,phrase',[
    ('retain_network_noise',r'\hat{\epsilon}_{network}=(x_k-a_k\hat{x}_{0})/s_k'),
    ('reconstruct_noise',r'\hat{\epsilon}_{g}=(x_k-a_k\hat{x}_{0,g})/s_k'),
    ('direct_ddim_state','apply the bounded physical update directly to that state'),
])
def test_actual_frozen_transport_is_described(tmp_path,transport,phrase):
    work=fixture_work(tmp_path,transport=transport)
    reporting.render_manuscript(work)
    assert phrase in (work.root/'paper/sections/v2_method.tex').read_text(encoding='utf-8')
    assert claims(work)['denoising']['sampling']['guidance_transport']==transport


def test_manuscript_reports_hash_bound_guidance_development_counts(tmp_path):
    work = fixture_work(tmp_path)
    reporting.render_manuscript(work)
    outcome = claims(work)['denoising']
    assert outcome['development_acceptance']['G1']['candidate_passes'] == 30
    assert outcome['development_acceptance']['G2']['candidate_passes'] == 29
    experiments = (work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert 'G2 passed 11/12 tasks and 29/36 candidates.' in experiments
    assert 'Post-sampling optimization G1 passed 11/12 tasks and 30/36 candidates' in experiments
    assert outcome['scope'] == 'REGISTERED_TEST96_B5_MINUS_B4'
    source = work.output/'ablations/guidance/comparison.json'
    edited = read_json(source)
    edited['methods']['G2']['candidate_passes'] = 36
    atomic_json(source,edited)
    with pytest.raises(ValueError,match='Digest mismatch'):
        reporting.render_manuscript(work)


def test_manuscript_reports_development_path_spread_and_binds_t43(tmp_path):
    work=fixture_work(tmp_path)
    source=work.output/'ablations/baseline_audit.json'
    baseline=read_json(source)
    baseline['tasks'][0]['path_diversity']['B3'].clear()
    atomic_json(source,baseline)
    state=work.output/'campaign_state.json'
    campaign=read_json(state)
    with pytest.raises(ValueError,match='Digest mismatch'):
        reporting.render_manuscript(work)
    campaign['work_units']['T43']['outputs'][0]['sha256']=digest(source)
    atomic_json(state,campaign)
    reporting.render_manuscript(work)
    finding=claims(work)['learning']['development_path_diversity']
    assert finding['scope']=='DEVELOPMENT_FINAL_CANDIDATES'
    assert finding['tasks']==4 and finding['includes_rejected_candidates']
    assert finding['methods']['B2']['mean_max_tip_distance_m']==pytest.approx(.4)
    assert finding['methods']['B3']['observed_pairs']==9
    assert finding['methods']['B3']['requested_pairs']==12
    assert finding['evidence']['sha256']==digest(source)
    experiments=(work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert 'B2 & 12/12 & 0.200 & 0.400' in experiments
    assert 'B3 & 9/12 & 0.300 & 0.600' in experiments
    assert 'including rejected candidates' in experiments


def test_manuscript_only_embeds_hash_bound_t70_figures(tmp_path):
    work=fixture_work(tmp_path)
    reporting.render_manuscript(work)
    experiments=(work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    evidence=read_json(work.output/'reports/manuscript_evidence.json')['source_hashes']
    for stem,label,_ in reporting._TEST96_PAPER_FIGURES:
        figure=work.output/'figures'/f'{stem}.pdf'
        assert figure.name in experiments and f'fig:{label}' in experiments
        assert evidence[str(figure)]==digest(figure)
    assert 'Tasks without a strict pass contribute 450 s' in experiments
    budget=work.output/'figures/controlled_budget_subsets.pdf'
    budget.write_bytes(b'%PDF modified software figure')
    with pytest.raises(ValueError,match='Digest mismatch'):
        reporting.render_manuscript(work)


def test_blocked_application_and_missing_applications_are_disclosed(tmp_path):
    work=fixture_work(tmp_path)
    path=work.output/'executions/applications/rigid_approach/result.json'
    atomic_json(path,dict(native_outcomes=dict(plan_status='BLOCKED_BEFORE_TRAJECTORY',execution_status='NOT_RUN_NO_PLAN',
                                              replay_status='NOT_RUN_NO_PLAN'),trajectory_evidence=dict(resource_block_before_trajectory=True),
                         trained_on_waypoint_extensions=False,contact_model='NONE'))
    reporting.render_manuscript(work)
    apps=claims(work)['execution']['applications']
    assert apps['rigid_approach']['evidence']['sha256']==digest(path)
    assert apps['continuum_waypoints']['status']=='NOT_REPORTED'
    text=(work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert 'blocked before trajectory' in text and 'no committed outcome' in text


def test_abstract_switch_is_published_last_and_resume_cannot_change_conclusions(tmp_path,monkeypatch):
    work=fixture_work(tmp_path)
    original=reporting._atomic_text
    def interrupt(path,contents):
        if path.name=='v2_conclusion.tex':
            raise RuntimeError('software interruption')
        original(path,contents)
    monkeypatch.setattr(reporting,'_atomic_text',interrupt)
    with pytest.raises(RuntimeError,match='software interruption'):
        reporting.render_manuscript(work)
    assert not (work.root/'paper/sections/v2_abstract.tex').exists()
    monkeypatch.setattr(reporting,'_atomic_text',original)
    reporting.render_manuscript(work)
    abstract=work.root/'paper/sections/v2_abstract.tex'
    saved=digest(abstract)
    analysis=work.output/'benchmarks/test96/analysis.json'
    changed=read_json(analysis)
    changed['methods']['B5']['candidate_passes']=100
    atomic_json(analysis,changed)
    with pytest.raises(ValueError,match='Digest mismatch'):
        reporting.render_manuscript(work)
    assert digest(abstract)==saved


def test_real_hint16_numbers_and_hashes_survive_manuscript_render(tmp_path):
    source=ROOT/'artifacts/ffgd/v2'
    if not (source/'figures/ffgd_v2_hint16.json').is_file():
        pytest.skip('Completed local Hint16 artifacts are not in this checkout')
    work=fixture_work(tmp_path)
    for relative in ('diagnostics/hint16/analysis.json','diagnostics/endpoint_decision.json',
                     'figures/ffgd_v2_hint16.pdf','figures/ffgd_v2_hint16.json'):
        shutil.copyfile(source/relative,work.output/relative)
    reporting.render_manuscript(work)
    row=claims(work)['hint']
    assert row['metrics']['H0']['near_passes']==1 and row['metrics']['H1']['near_passes']==45
    assert row['metrics']['H0']['strict_passes']==row['metrics']['H1']['strict_passes']==0
    assert row['paired_near']['difference']==pytest.approx(44/48)
    assert row['scope']=='HINT16_DEV_WITH_V1_CHECKPOINT'
    assert row['evidence'][0]['sha256']==digest(source/'diagnostics/hint16/analysis.json')


def test_main_keeps_v1_as_fallback_and_labels_archived_claims():
    main=(ROOT/'paper/main.tex').read_text(encoding='utf-8')
    assert r'\IfFileExists{sections/v2_abstract.tex}{\ffgdvtwotrue}{\ffgdvtwofalse}' in main
    assert r'\input{sections/00_abstract}' in main
    assert 'Historical V1 development record' in main
    assert 'not results of the registered V2 Test96 evaluation' in main


def test_generated_negative_result_manuscript_compiles_with_history_and_bibliography(tmp_path,monkeypatch):
    import ffgd_v2_plot_hint16

    source=ROOT/'artifacts/ffgd/v2/figures/ffgd_v2_hint16.pdf'
    if not all(shutil.which(tool) for tool in ('latexmk','pdflatex','bibtex')) or not source.is_file():
        pytest.skip('Local TeX and the completed Hint16 figure are required for this render check')
    matplotlib = pytest.importorskip('matplotlib',reason='Publication plots use the campaign plotting environment')
    work=fixture_work(tmp_path,transport='reconstruct_noise')
    target=work.output/'figures/ffgd_v2_hint16.pdf'
    shutil.copyfile(source,target)
    receipt=read_json(target.with_suffix('.json'))
    receipt['figure_sha256']=digest(target)
    atomic_json(target.with_suffix('.json'),receipt)
    analysis_file,comparison_file,budget_file,_=reporting._report_paths(work)
    analysis=read_json(analysis_file)
    methods=analysis['methods']
    failed=dict(status='REJECTED',failures=['geometry'])
    case=dict(arms={name:dict(run=None,records=[failed]*3,selection=None) for name in methods})
    seeds = (802541,802573,802577)
    for name,position,angle in [('B3',30.,2.),('B5',3.,.5)]:
        rows=[dict(failed,candidate_index=index,seed=seed,initial_noise_hash=f'noise-{seed}',
                   noise_levels=list(range(32)),terminal_position_mm=position,terminal_rotation_deg=angle)
              for index,seed in enumerate(seeds)]
        case['arms'][name]['records']=rows
    case['arms']['B3']['records'][-1].update(terminal_position_mm=145.,terminal_rotation_deg=8.)
    case['arms']['B5']['records'][-1].update(status='INCOMPLETE_VALIDATION',failures=[],
                                             terminal_position_mm=None,terminal_rotation_deg=None)
    cases = []
    for index in range(96):
        task_id = f'software_{index:03d}'
        problem_hash, initial_hash = f'{task_id}-problem', f'{task_id}-initial'
        tips = [dict(tip=tip,position_error_m=.004 if index<93 else .03,rotation_error_rad=.01) for tip in (0,1)]
        estimate = dict(chosen=dict(tips=tips)) if index<95 else None
        reference = comparison_file.parent/'references'/f'{task_id}.json'
        atomic_json(reference,dict(public_problem_sha256=problem_hash,public_initial_sha256=initial_hash,
                                   PRIMARY=dict(estimate=estimate)))
        cases.append(dict(case,id=task_id,sha256=problem_hash,initial_state_sha256=initial_hash,reference_sha256=digest(reference)))
    atomic_json(comparison_file,dict(cases=cases))
    analysis['comparison_sha256']=digest(comparison_file)
    methods['B3']['approximate_pose'].update(near=0,outcomes=dict(position_only=192,position_and_orientation=96))
    methods['B5']['approximate_pose'].update(near=192,outcomes=dict(near=192,unmeasured_pose=96))
    analysis['research_targets']['bare_approximate_pose_rate'].update(hits=0,observed=0.)
    for row in methods.values():
        row['fixed_physics_curve']=[dict(limit=dict(gradient_evaluations=12),tasks_passed=0)]
        row['wall_curve']=[dict(seconds=450,tasks_passed=0)]
    atomic_json(analysis_file,analysis)
    audit=analysis_file.with_name('audit.json')
    atomic_json(audit,dict(comparison_sha256=digest(comparison_file),B3_B4_B5_sampling_matches={
        'initial_noise_hash':288,'ddim_noise_levels':288}))
    claims_file=work.output/'reports/claim_matrix.json'
    atomic_json(claims_file,dict(test96_analysis_sha256=digest(analysis_file),audit_sha256=digest(audit)))
    execution_file=work.output/'executions/test96/manifest.json'
    execution=read_json(execution_file)
    execution['comparison_sha256']=digest(comparison_file)
    atomic_json(execution_file,execution)
    replay_file=execution_file.with_name('replay_report.json')
    replay=read_json(replay_file)
    replay['manifest_sha256']=digest(execution_file)
    atomic_json(replay_file,replay)
    subset=dict(tasks=16,candidates=48,candidate_passes=0,tasks_passed=0,limited_mean_first_valid_seconds=450)
    atomic_json(budget_file,dict(by_update_cap={str(cap):dict.fromkeys(methods,subset) for cap in (6,12,24)},
                                 failed_requests_time_limit_seconds=450,includes_equivalent_frontend_wall=True))
    figure_audit=work.output/'reports/figure_audit.json'
    figure_audit.unlink()
    monkeypatch.setattr(ffgd_v2_plot_hint16,'render_hint16',lambda *_:(target,target.with_suffix('.json')))
    reporting.make_figures(work)
    recorded = read_json(figure_audit)
    assert recorded['multi_budget_failure_time_cap_seconds'] == 450
    assert recorded['plotting_environment']['backend'] == matplotlib.get_backend()
    state_file=work.output/'campaign_state.json'
    state=read_json(state_file)
    state['work_units']['T70']['outputs'][0]['sha256']=digest(figure_audit)
    protocol=analysis_file.parent/'frozen/protocol.json'
    atomic_json(protocol,dict(inputs=dict(candidate_seeds=seeds),hard_tolerances=dict(position_m=.005,rotation_rad=.017453292519943295)))
    state['work_units']['T50']=dict(status='DONE',outputs=[dict(path=str(protocol),sha256=digest(protocol))])
    corpus = work.output/'datasets/manifest.json'
    atomic_json(corpus,dict(train=dict(families=1,samples=6),val=dict(families=1,samples=3),accepted=9,data_hash='software-data'))
    native = work.output/'datasets/native_audit.json'
    atomic_json(native,dict(eligible=6,sample_size=2,outcomes=dict(PLAN_VALID=1,REJECTED=1),
                           records=[dict(status='PLAN_VALID'),dict(status='REJECTED')]))
    quality_path = work.output/'datasets/quality_report.json'
    quality = read_json(quality_path)
    quality.update(split_requested=dict(TRAIN=2,VAL=1),split_completed=dict(TRAIN=2,VAL=1),split_certified=dict(TRAIN=1,VAL=1),
                   modes_per_family={'0':1,'3':1,'6':1},retained_difficult=1,validation_levels=dict(PLAN_VALID=3,SCREEN_VALID=6),
                   measured_pairwise_modes=18,diversity={key:dict(median=value) for key,value in (
                       ('joint_path_max_rad',.2),('tip_path_max_m',.15),('base_path_max_rotation_rad',.01))},
                   native_audit_sha256=digest(native),normalization_fit_split='TRAIN',normalization_fit_rows=6)
    atomic_json(quality_path,quality)
    model = work.output/'checkpoints/main_manifest.json'
    atomic_json(model,dict(model='M2',updates=42,train=6,val=3,dataset_hash='software-data'))
    calibration = work.output/'ablations/physics_calibration.json'
    atomic_json(calibration,dict(numerical_profile_sha256='software-profile',comparison='matched static-start software fixture',
                                 absolute_tolerances=dict(propagation=1e-9,actuator_nm=1e-8),
                                 records=[dict(duration_seconds=duration,qpos_difference=1e-13,qvel_difference=2e-13,
                                               max_actuator_difference_nm=3e-13,linear_momentum=1e-14,angular_momentum=2e-14,
                                               drive_channels=67,passed=True) for duration in (4.5,16.)]))
    freeze_path=work.output/'ablations/freeze_manifest.json'
    freeze=read_json(freeze_path)
    freeze.update(numerical_profile_sha256='software-profile',physics_calibration_sha256=digest(calibration))
    atomic_json(freeze_path,freeze)
    for task, paths in (('T24',[corpus]), ('T25',[quality_path,native]), ('T34',[model]), ('T44',[calibration])):
        state['work_units'][task]=dict(status='DONE',outputs=[dict(path=str(path),sha256=digest(path)) for path in paths])
    atomic_json(state_file,state)
    reporting.render_manuscript(work)
    matrix=claims(work)
    paired=matrix['denoising']['matched_terminal_correction']
    assert (paired['requested_pairs'],paired['measured_pairs'],paired['entered_strict_pose'],paired['entered_and_passed'])==(288,192,192,0)
    assert paired['unmeasured_pairs']==96 and paired['median_position_change_mm']==-27
    assert paired['rejection_gates_after_pose_alignment']=={'geometry':192}
    diagnostic=matrix['learning']['formal_terminal_coverage']['bare_diagnostic']
    assert diagnostic['public_estimate']==dict(evaluator='COARSE_FLOATING_BASE_REFERENCE',tasks=96,measured=95,near=93)
    assert [row['seed'] for row in diagnostic['by_seed']]==list(seeds)
    assert [row['median_position_mm'] for row in diagnostic['by_seed']]==[30.,30.,145.]
    assert [row['near'] for row in diagnostic['by_seed']]==[0]*3
    experiments=(work.root/'paper/sections/v2_experiments.tex').read_text(encoding='utf-8')
    assert '93/96 tasks, with 95 estimates available' in experiments and 'Seed 802577 gave 0/96' in experiments
    assert '192 remaining rejections after pose alignment include geometry (192)' in experiments
    assert 'strict native passes for 1/2 sampled paths' in experiments
    assert '18 measured within-family path pairs' in experiments and '0.150 m in tip position' in experiments
    assert 'path scaled to 4.5, 16 seconds' in experiments and 'All 2 durations' in experiments
    assert matrix['learning']['training_corpus']['updates']==42
    assert read_json(work.output/'reports/claim_matrix_final.json')['numerical_calibration']['evidence']['sha256']==digest(calibration)
    source_hashes=read_json(work.output/'reports/manuscript_evidence.json')['source_hashes']
    assert source_hashes[str(reference)]==cases[-1]['reference_sha256']
    assert source_hashes[str(native)]==digest(native) and source_hashes[str(calibration)]==digest(calibration)
    receipt=reporting._compile_manuscript(work)
    build=read_json(receipt)
    assert build['status']=='BUILT' and build['pages']>0
    pdf=Path(build['pdf'])
    assert build['artifact_sha256'][str(pdf)]==digest(pdf)
    bibliography=work.root/'paper/references.bib'
    assert build['inputs_sha256'][str(bibliography)]==digest(bibliography)
    mtimes=(receipt.stat().st_mtime_ns,pdf.stat().st_mtime_ns)
    assert reporting._compile_manuscript(work)==receipt
    assert mtimes==(receipt.stat().st_mtime_ns,pdf.stat().st_mtime_ns)
    bibliography.write_text('changed bibliography fixture',encoding='utf-8')
    with pytest.raises(ValueError,match='Digest mismatch'):
        reporting._compile_manuscript(work)
