"""Software-only scheduling checks; no planner, model or native simulation is run."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import campaign
from ffgd.v2.history import digest, read_json


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path/'checkout'
    output = root/'artifacts/ffgd/v2'
    config = dict(campaign_id='SOFTWARE_APPLICATION_RETRY_ONLY', max_process_retries=2)
    config_file = root/'campaign.json'
    atomic_json(config_file, config)
    baseline = output/'software_original_delivery.json'
    atomic_json(baseline, dict(scope='SOFTWARE_FIXTURE_ONLY'))
    original = output/'executions/applications/continuum_waypoints/result.json'
    atomic_json(original, dict(scope='SOFTWARE_FIXTURE_ONLY', resource_blocked=True))
    tasks = ('T61', 'T62', 'T63', 'T64', 'T73', 'T74')
    records = {task: dict(status='DONE', attempts=[], outputs=[dict(path=str(baseline), sha256=digest(baseline))])
               for task in tasks}
    records['T63'] = dict(status='BLOCKED', summary='Software resource block', attempts=[dict(status='BLOCKED')])
    state_file = output/'campaign_state.json'
    atomic_json(state_file, dict(campaign_id=config['campaign_id'], config_hash=digest(config_file),
                                 work_units=records, artifact_hashes={str(baseline):digest(baseline)}, events=[]))

    def resource_receipt(campaign_output, task, revision):
        name = {'T62':'rigid_approach', 'T63':'continuum_waypoints', 'T64':'cooperative'}[task]
        folder = campaign_output/'executions/applications'/name
        if revision:
            folder = folder/'retries'/f'retry_{revision:03d}'
        path = folder/'result.json'
        return path if path.is_file() and read_json(path).get('resource_blocked') else None

    monkeypatch.setattr(campaign, '_application_resource_receipt', resource_receipt)
    arguments = dict(root=root, output=output, config_file=config_file, config=config, tasks=tasks,
                     dependencies={task:('T61',) if task in campaign.APPLICATION_TASKS else () for task in tasks},
                     resume=True)
    return SimpleNamespace(arguments=arguments, state_file=state_file, original=original, baseline=baseline)


def _retry_output(work):
    assert type(work.application_retry) is int and work.application_retry >= 1
    return work.output/'executions/applications/continuum_waypoints/retries'/f'retry_{work.application_retry:03d}'


@pytest.mark.parametrize('outcome', ['EXECUTION_VALID', 'SCIENTIFIC_REJECTION'])
def test_explicit_retry_preserves_delivery_and_done_cannot_be_retried(fixture, outcome):
    before = read_json(fixture.state_file)
    stamps = {p:(digest(p), p.stat().st_mtime_ns) for p in (fixture.original, fixture.baseline)}
    calls = []

    def action(work):
        calls.append(work.application_retry)
        folder = _retry_output(work)
        result, supplement = folder/'result.json', folder/'delivery_supplement.json'
        atomic_json(result, dict(scope='SOFTWARE_FIXTURE_ONLY', outcome=outcome))
        atomic_json(supplement, dict(scope='SOFTWARE_FIXTURE_ONLY', original_sha256=digest(fixture.original)))
        return campaign.done([result, supplement], 'Software application result')

    assert campaign.run_units(**fixture.arguments, handlers={'T63':action}) == 2
    assert calls == []
    assert campaign.run_units(**fixture.arguments, handlers={'T63':action}, retry_application='T63') == 0
    state = read_json(fixture.state_file)
    record = state['work_units']['T63']
    assert calls == [1] and record['status'] == 'DONE' and record['application_retry'] == 1
    assert record['attempts'][-1]['application_retry'] == 1
    assert record['application_retry_requests'][0]['source_receipt'] == dict(path=str(fixture.original), sha256=digest(fixture.original))
    assert state['work_units']['T73'] == before['work_units']['T73']
    assert state['work_units']['T74'] == before['work_units']['T74']
    assert all(value == (digest(path), path.stat().st_mtime_ns) for path,value in stamps.items())
    with pytest.raises(ValueError, match='resource-BLOCKED'):
        campaign.run_units(**fixture.arguments, handlers={'T63':action}, retry_application='T63')
    assert calls == [1]


def test_interrupted_retry_resumes_same_number_without_another_request(fixture, monkeypatch):
    calls = []

    def interrupted(work):
        calls.append(work.application_retry)
        atomic_json(_retry_output(work)/'partial.json', dict(scope='SOFTWARE_FIXTURE_ONLY'))
        raise KeyboardInterrupt('software hard interruption')

    with pytest.raises(KeyboardInterrupt):
        campaign.run_units(**fixture.arguments, handlers={'T63':interrupted}, retry_application='T63')
    monkeypatch.setattr(campaign, '_same_worker', lambda _: False)
    running = read_json(fixture.state_file)['work_units']['T63']
    assert running['status'] == 'RUNNING' and running['application_retry'] == 1

    def resumed(work):
        calls.append(work.application_retry)
        assert (_retry_output(work)/'partial.json').is_file()
        path = _retry_output(work)/'result.json'
        atomic_json(path, dict(scope='SOFTWARE_FIXTURE_ONLY', outcome='SCIENTIFIC_REJECTION'))
        return campaign.done([path], 'Resumed software negative')

    assert campaign.run_units(**fixture.arguments, handlers={'T63':resumed}) == 0
    record = read_json(fixture.state_file)['work_units']['T63']
    assert calls == [1, 1] and record['application_retry'] == 1
    assert len(record['application_retry_requests']) == 1
    assert record['attempts'][-2]['status'] == 'INTERRUPTED'
    assert record['attempts'][-1]['application_retry'] == 1


def test_confirmed_resource_block_requires_a_new_explicit_request_and_has_a_cap(fixture):
    calls = []

    def blocked(work):
        calls.append(work.application_retry)
        atomic_json(_retry_output(work)/'result.json', dict(scope='SOFTWARE_FIXTURE_ONLY', resource_blocked=True))
        raise campaign.BlockedWork('software repeated resource block')

    for revision in (1, 2):
        assert campaign.run_units(**fixture.arguments, handlers={'T63':blocked}, retry_application='T63') == 2
        assert campaign.run_units(**fixture.arguments, handlers={'T63':blocked}) == 2
        assert calls == list(range(1, revision+1))
    before = fixture.state_file.read_bytes()
    with pytest.raises(ValueError, match='retry limit'):
        campaign.run_units(**fixture.arguments, handlers={'T63':blocked}, retry_application='T63')
    assert fixture.state_file.read_bytes() == before
    record = read_json(fixture.state_file)['work_units']['T63']
    assert len(record['application_retry_requests']) == record['application_retry'] == 2


@pytest.mark.parametrize('invalid', ['without_resume', 'through', 'dependency', 'unverified_block', 'missing_handler'])
def test_invalid_request_never_consumes_a_retry(fixture, invalid):
    arguments = dict(fixture.arguments)
    handlers = {'T63':lambda _: pytest.fail('An invalid request started work')}
    if invalid == 'without_resume':
        arguments['resume'] = False
    elif invalid == 'through':
        arguments['through'] = 'T62'
    elif invalid == 'dependency':
        state = read_json(fixture.state_file)
        state['work_units']['T61']['status'] = 'NOT_STARTED'
        atomic_json(fixture.state_file, state)
    elif invalid == 'unverified_block':
        atomic_json(fixture.original, dict(scope='SOFTWARE_FIXTURE_ONLY', resource_blocked=False))
    else:
        handlers = {}
    before = fixture.state_file.read_bytes()
    with pytest.raises(ValueError):
        campaign.run_units(**arguments, handlers=handlers, retry_application='T63')
    assert fixture.state_file.read_bytes() == before


def test_retry_source_receipt_is_locked_across_interruptions(fixture, monkeypatch):
    def interrupted(_work):
        raise KeyboardInterrupt('software hard interruption')

    with pytest.raises(KeyboardInterrupt):
        campaign.run_units(**fixture.arguments, handlers={'T63':interrupted}, retry_application='T63')
    monkeypatch.setattr(campaign, '_same_worker', lambda _: False)
    atomic_json(fixture.original, dict(scope='SOFTWARE_FIXTURE_ONLY', resource_blocked=True, changed=True))
    with pytest.raises(ValueError, match='source receipt changed'):
        campaign.run_units(**fixture.arguments, handlers={'T63':lambda _:pytest.fail('Changed evidence was used')})


def test_work_positional_compatibility_and_retry_type(fixture):
    arguments = fixture.arguments
    positional = [arguments['root'], arguments['output'], arguments['config_file'], arguments['config'],
                  'T63', 1, arguments['output'], lambda _:None]
    assert campaign.Work(*positional).application_retry == 0
    assert campaign.Work(*positional, False).supports_partial_finalization is False
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match='nonnegative integer'):
            campaign.Work(*positional, application_retry=invalid)


@pytest.mark.parametrize('extra', [
    ['--retry-application', 'T63'],
    ['--resume', '--retry-application', 'T63', '--retry-application', 'T62'],
    ['--resume', '--retry-application', 'T61'],
    ['--resume', '--validate-config', '--retry-application', 'T63'],
])
def test_cli_rejects_invalid_retry_selection(monkeypatch, extra):
    from scripts import ffgd_run_campaign

    monkeypatch.setattr(sys, 'argv', ['ffgd_run_campaign.py', '--config', 'unused.json', *extra])
    with pytest.raises(SystemExit) as raised:
        ffgd_run_campaign.main()
    assert raised.value.code == 2


def test_cli_forwards_single_resume_retry(fixture, monkeypatch):
    from scripts import ffgd_run_campaign

    monkeypatch.setattr(ffgd_run_campaign, 'ROOT', fixture.arguments['root'])
    monkeypatch.setattr(campaign, 'validate_config', lambda *_: (dict(fixture.arguments['config'], output='artifacts/ffgd/v2'), {}))
    calls = []
    monkeypatch.setattr(campaign, 'run_units', lambda *args, **kwargs: calls.append(kwargs) or 2)
    monkeypatch.setattr(sys, 'argv', ['ffgd_run_campaign.py', '--config', str(fixture.arguments['config_file']),
                                    '--resume', '--retry-application', 'T63'])
    assert ffgd_run_campaign.main() == 2
    assert len(calls) == 1 and calls[0]['retry_application'] == 'T63' and calls[0]['resume'] is True


def test_docs_link_retry_supplement_without_reopening_original_delivery(fixture):
    state = read_json(fixture.state_file)
    original = deepcopy(state['work_units'])
    state['work_units'] = {task: deepcopy(original.get(task, original['T61'])) for task in campaign.TASKS}
    state.update(baseline_commit='software', branch='software')
    atomic_json(fixture.state_file, state)
    root = fixture.arguments['root']
    (root/'todo.md').write_text('\n'.join(f'- [ ] **{task}｜software fixture**' for task in campaign.TASKS)+'\n', encoding='utf-8')
    (root/'status.md').write_text('\n'.join(f'## {i}. software fixture\n'
                                          + ('\n### 已确认阻塞\n\n### 运行日志\n' if i == 5 else '')
                                          for i in range(1, 9)), encoding='utf-8')

    def action(work):
        supplement = _retry_output(work)/'delivery_supplement.json'
        atomic_json(supplement, dict(scope='SOFTWARE_FIXTURE_ONLY'))
        return campaign.done([supplement], 'Software recovery supplement')

    arguments = dict(fixture.arguments, tasks=campaign.TASKS, dependencies=campaign.DEPENDENCIES,
                     sync=campaign.synchronize_docs)
    assert campaign.run_units(**arguments, handlers={'T63':action}, retry_application='T63') == 0
    current = read_json(fixture.state_file)
    assert current['work_units']['T73'] == original['T73']
    assert current['work_units']['T74'] == original['T74']
    status = (root/'status.md').read_text(encoding='utf-8')
    assert '既有结项报告保持原样' in status
    assert 'T63 重试 1' in status and 'retries/retry_001/delivery_supplement.json' in status
