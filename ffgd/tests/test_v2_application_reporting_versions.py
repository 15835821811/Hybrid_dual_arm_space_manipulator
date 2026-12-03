"""Software-only application history and recovery-publication checks."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_reporting as reporting
from ffgd.v2.history import digest, read_json
from ffgd.tests.test_v2_finalization import delivery


NAME='continuum_waypoints'


def _version(output, number, record, *, previous=None):
    root=output/'executions/applications'/NAME
    directory=root if number==0 else root/'retries'/f'retry_{number:03d}'
    protocol=root/'protocol.json'
    public=root/'fixture/problem.json'
    if not protocol.is_file():
        atomic_json(protocol,dict(scope='SOFTWARE_APPLICATION_PROTOCOL'))
        atomic_json(public,dict(scope='SOFTWARE_PUBLIC_FIXTURE'))
    planning=directory/'planning'
    identity=sha256(planning.relative_to(output).as_posix().encode('utf-8')).hexdigest()[:20]
    terminal=output/'cli_runtime'/identity/'attempt_1/terminal_failure.json'
    attempt=dict(run=None,status='PROCESS_TIMEOUT',exit_code=124,elapsed_seconds=1.)
    atomic_json(planning/'attempt_1.json',attempt)
    (planning/'attempt_1.log').write_text('SOFTWARE_TIMEOUT',encoding='utf-8')
    atomic_json(terminal,dict(command=['SOFTWARE_REQUEST'],outcome=attempt))
    source=None if previous is None else dict(path=str(previous.resolve()),sha256=digest(previous))
    result=directory/'result.json'
    atomic_json(result,dict(application=NAME,application_retry=number,
                           application_protocol=dict(path=str(protocol),sha256=digest(protocol)),previous_result=source,
                           public_problem=str(public),problem_sha256=digest(public),
                           planning=dict(run=None,runtime_attempts=[attempt]),
                           native_outcomes=dict(plan_status='BLOCKED_BEFORE_TRAJECTORY',execution_status='NOT_RUN_NO_PLAN',
                                                replay_status='NOT_RUN_NO_PLAN'),
                           trajectory_evidence=dict(resource_block_before_trajectory=True,complete=[],incomplete=[])))
    if number:
        record.setdefault('application_retry_requests',[]).append(dict(number=number,explicit=True,source_receipt=source))
        record['application_retry']=number
    return result,terminal


def test_numeric_versions_ignore_unpublished_retry_and_accept_running_publication(tmp_path):
    record=dict(status='RUNNING',outputs=[])
    original,_=_version(tmp_path,0,record)
    first,_=_version(tmp_path,999,record,previous=original)
    latest,_=_version(tmp_path,1000,record,previous=first)
    (latest.parent.parent/'retry_1001').mkdir()
    assert reporting._application_reports(tmp_path,NAME,record)==[original,first,latest]
    files={}
    assert reporting._application_artifacts(tmp_path,NAME,files,record)==[original,first,latest]
    assert len([path for path in files if path.endswith('terminal_failure.json')])==3
    assert all(files[str(path.resolve())]==digest(path) for path in (original,first,latest))


@pytest.mark.parametrize('mutation',['protocol','previous','request','explicit','committed_hash'])
def test_untrusted_latest_version_is_rejected_instead_of_silent_fallback(tmp_path,mutation):
    record=dict(status='RUNNING',outputs=[])
    original,_=_version(tmp_path,0,record)
    latest,_=_version(tmp_path,1,record,previous=original)
    value=read_json(latest)
    if mutation=='protocol':
        value['application_protocol']['sha256']='0'*64
    elif mutation=='previous':
        value['previous_result']['sha256']='0'*64
    elif mutation=='request':
        record['application_retry_requests'][0]['source_receipt']['sha256']='0'*64
    elif mutation=='explicit':
        record['application_retry_requests'][0]['explicit']=False
    else:
        record['outputs']=[dict(path=str(latest),sha256='0'*64)]
    atomic_json(latest,value)
    with pytest.raises(ValueError):
        reporting._application_reports(tmp_path,NAME,record)


def test_index_keeps_both_original_attempts_and_reports_without_overwrite(tmp_path):
    record=dict(status='BLOCKED',outputs=[])
    original,old_terminal=_version(tmp_path,0,record)
    # Legacy reports did not have version metadata.
    legacy=read_json(original)
    for key in ('application_retry','application_protocol','previous_result'):
        legacy.pop(key)
    atomic_json(original,legacy)
    old_hash=digest(original)
    latest,new_terminal=_version(tmp_path,1,record,previous=original)
    files=reporting._indirect_artifacts(SimpleNamespace(output=tmp_path),{'T63':record})
    assert all(str(path.resolve()) in files for path in (original,latest,old_terminal,new_terminal))
    assert digest(original)==old_hash
    old_terminal.unlink()
    with pytest.raises(FileNotFoundError):
        reporting._application_artifacts(tmp_path,NAME,{},record)


def test_t71_reads_latest_registered_version_and_retains_history(tmp_path):
    from ffgd.tests.test_v2_manuscript_claims import fixture_work

    work=fixture_work(tmp_path)
    record=dict(status='RUNNING',outputs=[])
    original,_=_version(work.output,0,record)
    latest,_=_version(work.output,1,record,previous=original)
    state=work.output/'campaign_state.json'
    campaign=read_json(state)
    campaign['work_units']['T63']=record
    atomic_json(state,campaign)
    reporting.render_manuscript(work)
    app=read_json(work.output/'reports/claim_matrix_final.json')['claims']['execution']['applications'][NAME]
    assert app['application_retry']==1
    assert app['evidence']['path']==str(latest)
    assert [entry['path'] for entry in app['history']]==[str(original),str(latest)]


@pytest.mark.parametrize('supplement',['missing','valid','wrong_delivery'])
def test_t74_uses_bound_supplement_when_canonical_index_predates_retry(delivery,supplement):
    output=delivery.output
    state_file=output/'campaign_state.json'
    state=read_json(state_file)
    record=state['work_units']['T63']
    original=output/'executions/applications'/NAME/'result.json'
    latest,_=_version(output,1,record,previous=original)
    atomic_json(state_file,state)
    if supplement!='missing':
        prior=state['work_units']['T73']['outputs'] if supplement=='valid' else []
        atomic_json(latest.parent/'delivery_supplement.json',dict(
            schema='ffgd_application_recovery_delivery_v1',application=NAME,task='T63',application_retry=1,
            publication='SUPPLEMENT_TO_COMMITTED_S7',prior_delivery=dict(T73=prior),
            current_result=dict(path=str(latest.resolve()),sha256=digest(latest)),
            artifact_sha256={str(latest.resolve()):digest(latest)}))
    if supplement=='valid':
        result=reporting.close_campaign(delivery)
        assert result['measurements']['blocked_applications']==['T63']
        text=(output/'reports/final_report.md').read_text(encoding='utf-8')
        assert 'retries/retry_001/result.json' in text
        assert read_json(state_file)['work_units']['T63']['status']=='BLOCKED'
    else:
        with pytest.raises(ValueError):
            reporting.close_campaign(delivery)
