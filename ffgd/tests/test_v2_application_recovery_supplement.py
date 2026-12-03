"""Software coverage of the application delivery addendum after S7 commits."""
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_reporting as reporting
from ffgd.v2.history import digest, read_json


@pytest.fixture
def published_study(tmp_path):
    output = tmp_path/'artifacts/ffgd/v2'
    application = output/'executions/applications/rigid_approach'
    first = application/'result.json'
    retry = application/'retries/retry_001'
    latest = retry/'result.json'
    atomic_json(first, dict(scope='SOFTWARE_FIXTURE', plan_status='BLOCKED_BEFORE_TRAJECTORY'))
    atomic_json(latest, dict(
        scope='SOFTWARE_FIXTURE',
        trajectory_evidence=dict(resource_block_before_trajectory=False),
        native_outcomes=dict(plan_status='NO_VALID_CANDIDATE', execution_status='NOT_RUN_NO_PLAN',
                             replay_status='NOT_RUN_NO_PLAN')))
    manifest, report = output/'reports/artifact_manifest.json', output/'reports/final_report.md'
    atomic_json(manifest, dict(scope='SOFTWARE_FIXTURE'))
    report.write_text('Historical publication\n', encoding='utf-8')
    t73 = dict(status='DONE', outputs=[dict(path=str(manifest), sha256=digest(manifest))])
    t74 = dict(status='DONE', outputs=[dict(path=str(report), sha256=digest(report))])
    work = SimpleNamespace(output=output, task='T62', application_retry=1)
    records = dict(T62=dict(status='RUNNING', application_retry=1), T73=t73, T74=t74)
    atomic_json(output/'campaign_state.json', dict(work_units=records))
    return work, first, retry, latest, manifest, report


def test_recovery_addendum_is_frozen_without_updating_original_delivery(published_study, monkeypatch):
    work, first, retry, latest, manifest, report = published_study
    hashes = {str(file): digest(file) for file in (first, latest, manifest, report)}

    def index(output, name, files, *, record):
        assert output == work.output and name == 'rigid_approach' and record['status'] == 'RUNNING'
        files.update({str(file): digest(file) for file in (first, latest)})
        return [first, latest]

    monkeypatch.setattr(reporting, '_application_artifacts', index)
    supplement = reporting.write_application_recovery_supplement(work, 'rigid_approach', retry)
    assert supplement == retry/'delivery_supplement.json'
    time = supplement.stat().st_mtime_ns
    assert reporting.write_application_recovery_supplement(work, 'rigid_approach', retry) == supplement
    assert supplement.stat().st_mtime_ns == time
    outcome = read_json(supplement)
    assert outcome['recorded_attempts'] == [str(first), str(latest)]
    assert outcome['current_result'] == dict(path=str(latest), sha256=hashes[str(latest)])
    assert outcome['prior_delivery']['T73'][0]['sha256'] == hashes[str(manifest)]
    assert outcome['prior_delivery']['T74'][0]['sha256'] == hashes[str(report)]
    assert outcome['native_outcomes']['execution_status'] == 'NOT_RUN_NO_PLAN'
    assert {str(file): digest(file) for file in (first, latest, manifest, report)} == hashes

    report.write_text('Changed historical publication\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Digest mismatch'):
        reporting.write_application_recovery_supplement(work, 'rigid_approach', retry)


def test_unpublished_s7_leaves_new_application_evidence_to_primary_index(published_study):
    work, _, retry, _, _, _ = published_study
    state_file = work.output/'campaign_state.json'
    state = read_json(state_file)
    state['work_units']['T73'] = dict(status='NOT_STARTED')
    atomic_json(state_file, state)
    assert reporting.write_application_recovery_supplement(work, 'rigid_approach', retry) is None
    assert not (retry/'delivery_supplement.json').exists()
