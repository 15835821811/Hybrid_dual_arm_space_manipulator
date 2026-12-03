"""Software-only checks for audited delivery with unfinished S6 applications."""
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock
import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2.campaign import BlockedWork, DEPENDENCIES, TASKS, run_units, synchronize_docs
from ffgd.v2.history import digest, read_json
from ffgd.v2.spec_reporting import close_campaign


@pytest.fixture
def delivery(tmp_path):
    root = tmp_path/'checkout'
    output = root/'artifacts/ffgd/v2'
    config_file = root/'campaign.json'
    config = dict(campaign_id='SOFTWARE_FINALIZATION_ONLY', max_process_retries=2)
    atomic_json(config_file, config)
    evidence = output/'software_evidence.json'
    atomic_json(evidence, dict(scope='SOFTWARE_FIXTURE_ONLY'))
    records = {task: dict(status='DONE', attempts=[], outputs=[dict(path=str(evidence), sha256=digest(evidence))])
               for task in TASKS}
    records['T74'] = dict(status='NOT_STARTED', attempts=[])
    failure_log = output/'logs/T63/attempt_001/error.txt'
    failure_log.parent.mkdir(parents=True)
    failure_log.write_text('SOFTWARE_FIXTURE: recorded resource failure before trajectory generation', encoding='utf-8')
    records['T63'] = dict(status='BLOCKED', summary='Software fixture resource block before trajectory.',
                          failure_log=str(failure_log), attempts=[dict(status='BLOCKED')])
    application = output/'executions/applications/continuum_waypoints/result.json'
    atomic_json(application, dict(scope='SOFTWARE_FIXTURE_ONLY',
                                  trajectory_evidence=dict(resource_block_before_trajectory=True, complete=[]),
                                  native_outcomes=dict(plan_status='BLOCKED_BEFORE_TRAJECTORY',
                                                       execution_status='NOT_RUN_NO_PLAN', replay_status='NOT_RUN_NO_PLAN')))
    atomic_json(output/'reports/artifact_manifest.json', dict(indirect_artifact_sha256={str(application):digest(application)}))
    effects = {'B4_minus_B2':dict(difference=-.2,ci95=[-.3,-.1],holm_p_value=6.8433e-8,meets_joint_advantage_criterion=False),
               'B5_minus_B4':dict(difference=.0,ci95=[-.1,.1],holm_p_value=1.,meets_joint_advantage_criterion=False)}
    targets = {key:dict(hits=hits,count=count,observed=hits/count,target=target) for key,hits,count,target in (
        ('bare_approximate_pose_rate',3,288,.60),('strict_candidate_rate',0,288,.80),
        ('task_any_strict_rate',0,96,.95),('nonstraight_candidate_rate',0,144,.70))}
    atomic_json(output/'benchmarks/test96/analysis.json',
                dict(methods=dict(B5=dict(candidate_passes=0, candidates=288, tasks_passed=0, tasks=96)),
                     research_targets=targets,primary_paired_contrasts=effects,
                     observation_coverage=dict(primary_contrasts={
                         key:dict(full_physical_pair_tasks=91,task_pairs_requested=96) for key in effects})))
    atomic_json(output/'executions/test96/replay_report.json', dict(requested=0))
    atomic_json(output/'ablations/e2e_smoke/manifest.json', dict(scope='SOFTWARE_FIXTURE_ONLY'))
    state = dict(campaign_id=config['campaign_id'], config_hash=digest(config_file), status='ACTIVE',
                 baseline_commit='software', branch='software', current_stage='S6', next_task='T63',
                 updated_at='2026-12-01T00:00:00+00:00', work_units=records,
                 completed_tasks=[], artifact_hashes={}, events=[])
    atomic_json(output/'campaign_state.json', state)
    (root/'todo.md').write_text('\n'.join(f'- [ ] **{task}｜software fixture**' for task in TASKS)+'\n', encoding='utf-8')
    (root/'status.md').write_text('\n'.join(f'## {i}. software fixture\n'
                                          + ('\n### 已确认阻塞\n\n### 运行日志\n' if i == 5 else '')
                                          for i in range(1, 9)), encoding='utf-8')
    return SimpleNamespace(root=root, output=output, config_file=config_file, config=config,
                           supports_partial_finalization=True)


def test_t74_commits_report_with_verified_application_block_only(delivery):
    result = close_campaign(delivery)
    assert result['measurements'] == dict(core_delivery_complete=True, execution_evaluation_complete=True,
                                          blocked_applications=['T63'], all_registered_tasks_complete=False)
    text = (delivery.output/'reports/final_report.md').read_text(encoding='utf-8')
    assert 'T63 受阻' in text and '不代表整轮目标完成' in text
    assert '| 裸扩散近似末端位姿 | 3/288 | 1.0% | 60% |' in text
    assert '| B4−B2 | -20.00 | [-30.00, -10.00] | 6.843e-08 | 未达到 | 91/96 |' in text
    assert read_json(delivery.output/'campaign_state.json')['work_units']['T63']['status'] == 'BLOCKED'


@pytest.mark.parametrize('reproduced_status', ['REJECTED', 'PLAN_VALID'])
def test_t74_records_reproduced_negative_with_core_unfinished(delivery, reproduced_status):
    output = delivery.output
    smoke = output/'ablations/e2e_smoke/manifest.json'
    smoke.unlink()
    negative = smoke.with_name('formal_no_b5_strict_pass.json')
    freeze = output/'ablations/freeze_manifest.json'
    sources = {'comparison': output/'benchmarks/test96/comparison.json',
               'audit': output/'benchmarks/test96/audit.json',
               'development_receipt': smoke.with_name('development_no_strict_pass.json')}
    for file in (freeze, *sources.values()):
        atomic_json(file, dict(scope='SOFTWARE_FIXTURE_ONLY'))
    evidence = {f'{field}_{key}': value for field, path in sources.items()
                for key, value in (('path', str(path)), ('sha256', digest(path)))}
    atomic_json(negative, dict(evidence, scope='FROZEN_TEST96_SCIENTIFIC_NEGATIVE_RESULT',
                               T46_status='BLOCKED', core_PLAN_VALID_established=False, requested_candidates=1728,
                               methods=dict(B5=dict(candidate_passes=0)), freeze_sha256=digest(freeze),
                               methods_with_strict_success=['B2']))
    reproduction = output/'reports/reproduction.json'
    atomic_json(reproduction, dict(scope='FORMAL_NEGATIVE_RESULT', no_b5_evidence_sha256=digest(negative),
                                   original_status='REJECTED', reproduced_status=reproduced_status))
    index = output/'reports/artifact_manifest.json'
    indexed = read_json(index)['indirect_artifact_sha256']
    indexed[str(negative)] = digest(negative)
    atomic_json(index, dict(indirect_artifact_sha256=indexed))
    state_file = output/'campaign_state.json'
    state = read_json(state_file)
    state['work_units']['T46'] = dict(state['work_units']['T63'], summary='Software fixture with a formal no-B5 result.')
    atomic_json(state_file, state)

    if reproduced_status == 'REJECTED':
        result = close_campaign(delivery)
        assert result['measurements']['formal_negative']
        assert not result['measurements']['core_delivery_complete']
        assert not result['measurements']['all_registered_tasks_complete']
        text = (output/'reports/final_report.md').read_text(encoding='utf-8')
        assert '核心规划闭环尚未建立' in text and '出现严格通过的方式为 B2' in text
        assert read_json(state_file)['work_units']['T46']['status'] == 'BLOCKED'
    else:
        with pytest.raises(ValueError, match='pending evidence'):
            close_campaign(delivery)


@pytest.mark.parametrize('task,status', [('T46', 'BLOCKED'), ('T60', 'BLOCKED'), ('T71', 'NOT_STARTED')])
def test_t74_rejects_missing_core_or_main_execution_evidence(delivery, task, status):
    state_file = delivery.output/'campaign_state.json'
    state = read_json(state_file)
    state['work_units'][task].update(status=status, summary='Software fixture missing core evidence')
    atomic_json(state_file, state)
    with pytest.raises(ValueError, match='pending evidence'):
        close_campaign(delivery)


@pytest.mark.parametrize('damage', ['log', 'index', 'cause'])
def test_t74_rejects_unverifiable_application_block(delivery, damage):
    application = delivery.output/'executions/applications/continuum_waypoints/result.json'
    if damage == 'log':
        state_file = delivery.output/'campaign_state.json'
        state = read_json(state_file)
        state['work_units']['T63']['failure_log'] = str(delivery.output/'missing.log')
        atomic_json(state_file, state)
    elif damage == 'index':
        atomic_json(delivery.output/'reports/artifact_manifest.json', dict(indirect_artifact_sha256={}))
    else:
        row = read_json(application)
        row['trajectory_evidence']['resource_block_before_trajectory'] = False
        atomic_json(application, row)
        atomic_json(delivery.output/'reports/artifact_manifest.json',
                    dict(indirect_artifact_sha256={str(application):digest(application)}))
    with pytest.raises(ValueError, match='pending evidence'):
        close_campaign(delivery)


def test_legacy_runner_hands_back_lock_then_new_runner_commits_true_counts(delivery):
    def still_blocked(_work):
        raise BlockedWork('Software fixture resource block before trajectory.')

    def legacy_close(work):
        work.supports_partial_finalization = False
        return close_campaign(work)

    arguments = dict(root=delivery.root, output=delivery.output, config_file=delivery.config_file,
                     config=delivery.config, tasks=TASKS, dependencies=DEPENDENCIES, resume=True,
                     sync=synchronize_docs)
    assert run_units(**arguments, handlers={'T63':still_blocked, 'T74':legacy_close}) == 2
    state = read_json(delivery.output/'campaign_state.json')
    assert state['work_units']['T74']['status'] == 'BLOCKED'
    assert '--resume --wait-for-active' in state['work_units']['T74']['summary']
    assert 'T74 尚未提交' in (delivery.output/'reports/final_report.md').read_text(encoding='utf-8')
    with FileLock(str(delivery.output/'campaign.lock')).acquire(timeout=0):
        pass

    assert run_units(**arguments, handlers={'T63':still_blocked, 'T74':close_campaign}) == 2
    state = read_json(delivery.output/'campaign_state.json')
    assert state['status'] == 'BLOCKED'
    assert state['work_units']['T74']['status'] == 'DONE'
    assert state['work_units']['T63']['status'] == 'BLOCKED'
    assert len(state['completed_tasks']) == 46 and state['next_task'] == 'T63'
    status = (delivery.root/'status.md').read_text(encoding='utf-8')
    assert '46 / 47' in status and '整轮仍未完成' in status and 'T63 仍受阻' in status
    assert '47 项任务均已核验' not in status
    todo = (delivery.root/'todo.md').read_text(encoding='utf-8')
    assert '- [ ] **T63｜' in todo and '- [x] **T74｜' in todo


def test_full_delivery_preserves_all_done_path(delivery):
    state_file = delivery.output/'campaign_state.json'
    state = read_json(state_file)
    state['work_units']['T63'] = dict(state['work_units']['T62'])
    atomic_json(state_file, state)
    # A legacy runner needs no handoff when there is no unfinished application.
    delivery.supports_partial_finalization = False
    assert close_campaign(delivery)['measurements']['all_registered_tasks_complete']
    assert run_units(delivery.root, delivery.output, delivery.config_file, delivery.config, TASKS,
                     DEPENDENCIES, {'T74':close_campaign}, resume=True, sync=synchronize_docs) == 0
    assert read_json(state_file)['status'] == 'DONE'
    status = (delivery.root/'status.md').read_text(encoding='utf-8')
    assert '47 / 47' in status and '整轮仍未完成' not in status


def test_campaign_reports_blocked_when_no_remaining_dependency_is_ready(delivery):
    state_file = delivery.output/'campaign_state.json'
    state = read_json(state_file)
    state['work_units']['T63'] = dict(state['work_units']['T62'])
    for task in ('T72', 'T73', 'T74'):
        state['work_units'][task] = dict(status='NOT_STARTED', attempts=[])
    atomic_json(state_file, state)

    def no_reproducible_trace(_work):
        raise BlockedWork('Software fixture: no archived candidate trace can be replayed.')

    assert run_units(delivery.root, delivery.output, delivery.config_file, delivery.config, TASKS,
                     DEPENDENCIES, {'T72':no_reproducible_trace}, resume=True, sync=synchronize_docs) == 2
    observed = read_json(state_file)
    assert observed['status'] == 'BLOCKED' and observed['next_task'] == 'T72'
    assert observed['work_units']['T72']['status'] == 'BLOCKED'
    assert observed['work_units']['T73']['status'] == observed['work_units']['T74']['status'] == 'NOT_STARTED'
