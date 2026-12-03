"""Isolated CLI reconnect fixtures; no real process is started or terminated."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    module = import_module('ffgd_verify_multimodal')
    command = ['python', '-m', 'ffgd.cli', 'plan', '--config', 'software.json']
    clock = [100.]
    processes = {}

    class Process:
        def __init__(self, pid, created, command):
            self.pid, self.created, self.command = pid, created, command
            self.killed = False
            self.waits = []
            self.descendants = []
            self.on_wait = None

        def create_time(self):
            return self.created

        def cmdline(self):
            return self.command

        def children(self, recursive):
            assert recursive
            return self.descendants

        def wait(self, timeout):
            self.waits.append(timeout)
            if self.killed:
                return -9
            if self.on_wait is not None:
                return self.on_wait(timeout)
            raise module.psutil.TimeoutExpired(timeout, self.pid)

        def kill(self):
            self.killed = True

    owner = Process(123, 80., command)
    child = Process(456, 81., ['python', 'registered-child'])
    unrelated = Process(789, 99., ['another-app'])
    owner.descendants = [child]
    processes.update({p.pid:p for p in [owner, child, unrelated]})
    folder = tmp_path/'runtime'
    launch = folder/'launch_0001.json'
    record = dict(pid=owner.pid, host=module.platform.node(), create_time=80., command=command,
                  requested_command=command, timeout_seconds=10., deadline_epoch=90.)
    atomic_json(launch, record)
    monkeypatch.setattr(module.time, 'time', lambda: clock[0])
    monkeypatch.setattr(module.psutil, 'Process', lambda pid: processes[pid])
    monkeypatch.setattr(module.psutil, 'wait_procs', lambda children, timeout: (children, []))
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *args, **kwargs: pytest.fail('Recovery must not launch another CLI'))

    def completed():
        run = folder/'runs/committed'
        atomic_json(run/'manifest.json', dict(command=command, end='completed', status='NO_VALID_CANDIDATE',
                                              exit_code=0, wall_seconds=8.))
        return run

    return SimpleNamespace(module=module, folder=folder, command=command, clock=clock,
                           owner=owner, child=child, unrelated=unrelated, processes=processes,
                           launch=launch, record=record, completed=completed)


def invoke(f, timeout=10.):
    return f.module._invoke_isolated_runtime(f.command, f.folder, f.folder, f.folder/'call.log', timeout)


def test_completed_manifest_is_recovered_before_touching_even_unverifiable_owner(runtime):
    f=runtime
    run=f.completed()
    f.owner.created=999.
    result=invoke(f)
    assert result['run']==str(run)
    assert not f.owner.waits and not f.owner.killed and not f.child.killed


def test_proven_overdue_owner_and_its_children_get_typed_terminal_once(runtime):
    f=runtime
    result=invoke(f)
    assert result['status']=='PROCESS_TIMEOUT' and result['elapsed_seconds']==20.
    assert f.owner.waits==[0.,10] and f.owner.killed and f.child.killed and not f.unrelated.killed
    receipt=f.module.read_json(f.folder/'terminal_failure.json')
    assert receipt['recovered_owner']['deadline_epoch']==90.
    assert invoke(f)==result and f.owner.waits==[0.,10]


def test_observation_timeout_does_not_consume_original_deadline_or_kill(runtime):
    f=runtime
    f.record.update(timeout_seconds=60., deadline_epoch=140.)
    atomic_json(f.launch,f.record)
    with pytest.raises(RuntimeError,match='CLI_OBSERVATION_TIMEOUT'):
        invoke(f,timeout=5.)
    assert f.owner.waits==[5.] and not f.owner.killed and not f.child.killed
    assert not (f.folder/'terminal_failure.json').exists()


def test_waits_only_until_original_deadline_and_then_rechecks(runtime):
    f=runtime
    f.record.update(timeout_seconds=25., deadline_epoch=105.)
    atomic_json(f.launch,f.record)
    def advance(timeout):
        f.clock[0]+=timeout
        raise f.module.psutil.TimeoutExpired(timeout,f.owner.pid)
    f.owner.on_wait=advance
    assert invoke(f,timeout=100.)['status']=='PROCESS_TIMEOUT'
    assert f.owner.waits==[5.,10] and f.owner.killed


@pytest.mark.parametrize('damage', ['missing_deadline','wrong_host','wrong_command','reused_pid','invalid_deadline'])
def test_ambiguous_owner_or_original_deadline_never_kills_or_restarts(runtime,damage):
    f=runtime
    if damage=='missing_deadline':
        f.record.pop('timeout_seconds');f.record.pop('deadline_epoch')
    elif damage=='wrong_host':
        f.record['host']='another-host'
    elif damage=='wrong_command':
        f.record['requested_command']=['another-command']
    elif damage=='reused_pid':
        f.owner.created=99.
    else:
        f.record['deadline_epoch']=89.
    atomic_json(f.launch,f.record)
    with pytest.raises(RuntimeError,match='AMBIGUOUS'):
        invoke(f)
    assert not f.owner.killed and not f.child.killed and not (f.folder/'terminal_failure.json').exists()


def test_completed_result_appearing_during_wait_wins_over_termination(runtime):
    f=runtime
    def finish(timeout):
        f.completed()
        raise f.module.psutil.TimeoutExpired(timeout,f.owner.pid)
    f.owner.on_wait=finish
    assert invoke(f)['run'] is not None
    assert not f.owner.killed and not f.child.killed


def test_owner_is_reverified_after_wait_before_touching_children(runtime):
    f=runtime
    def changed(timeout):
        f.owner.created=100.
        raise f.module.psutil.TimeoutExpired(timeout,f.owner.pid)
    f.owner.on_wait=changed
    with pytest.raises(RuntimeError,match='CLI_OWNER_IDENTITY_AMBIGUOUS'):
        invoke(f)
    assert not f.owner.killed and not f.child.killed


def test_registered_process_exit_without_manifest_is_not_silently_relaunched(runtime):
    f=runtime
    f.owner.on_wait=lambda timeout:-1073741819
    result=invoke(f)
    assert result['status']=='INCOMPLETE_RUN' and result['exit_code']==-1073741819
    assert not f.owner.killed and invoke(f)==result


def test_unobserved_exit_status_is_reported_as_ambiguous(runtime):
    f=runtime
    f.owner.on_wait=lambda timeout:None
    with pytest.raises(RuntimeError,match='CLI_EXIT_STATUS_AMBIGUOUS'):
        invoke(f)
    assert not (f.folder/'terminal_failure.json').exists()


def test_fresh_launch_registers_deadline_from_actual_process_creation_time(runtime,monkeypatch):
    f=runtime
    f.launch.unlink()
    class Launch:
        pid=f.owner.pid
        def __enter__(self):
            return self
        def __exit__(self,*args):
            return False
        def wait(self,timeout):
            f.completed()
            return 0
    monkeypatch.setattr(f.module.subprocess,'Popen',lambda *args,**kwargs:Launch())
    assert invoke(f,timeout=15.)['run'] is not None
    record=f.module.read_json(next(f.folder.glob('launch_*.json')))
    assert record['requested_command']==f.command
    assert record['timeout_seconds']==15. and record['deadline_epoch']==f.owner.created+15.


def test_reused_child_pid_is_never_terminated(runtime):
    f=runtime
    replacement=SimpleNamespace(pid=f.child.pid,create_time=lambda:100.,cmdline=lambda:['registered-child'])
    f.processes[f.child.pid]=replacement
    with pytest.raises(RuntimeError,match='CLI_CHILD_IDENTITY_AMBIGUOUS'):
        invoke(f)
    assert not f.child.killed and not f.owner.killed


def test_definitely_dead_owner_resumes_same_runtime_preserving_partial_archive(runtime,monkeypatch):
    f=runtime
    old=f.folder/'runs/interrupted/manifest.json'
    atomic_json(old,dict(command=f.command,status='RUNNING'))
    before=old.read_bytes()
    replacement=SimpleNamespace(pid=999,create_time=lambda:100.,cmdline=lambda:f.command)
    def lookup(pid):
        if pid==f.owner.pid:
            raise f.module.psutil.NoSuchProcess(pid)
        assert pid==replacement.pid
        return replacement
    monkeypatch.setattr(f.module.psutil,'Process',lookup)
    class Launch:
        pid=replacement.pid
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def wait(self,timeout):
            f.completed()
            return 0
    launched=[]
    def launch(*args,**kwargs):
        launched.append(args[0])
        return Launch()
    monkeypatch.setattr(f.module.subprocess,'Popen',launch)
    assert invoke(f)['run'] is not None and launched==[f.command]
    assert old.read_bytes()==before and len(list(f.folder.glob('launch_*.json')))==2
    assert not f.owner.killed and not f.child.killed


@pytest.mark.parametrize('lock_alive',[False,True])
def test_dead_launcher_requires_independent_heavy_worker_to_be_gone(runtime,monkeypatch,lock_alive):
    f=runtime
    lock=f.folder/'orchestration/heavy_worker.lock'
    atomic_json(lock,dict(pid=f.child.pid,create_time=f.child.created,host=f.module.platform.node(),
                          command=f.child.command,requested_command=f.command))
    def lookup(pid):
        if pid==f.owner.pid or not lock_alive:
            raise f.module.psutil.NoSuchProcess(pid)
        return f.child
    monkeypatch.setattr(f.module.psutil,'Process',lookup)
    if lock_alive:
        with pytest.raises(RuntimeError,match='CLI_OWNER_STILL_LIVE'):
            invoke(f)
    else:
        assert f.module._wait_for_runtime_owner(f.folder,f.command,10.) is None
    assert not f.child.killed and not f.owner.killed


def test_missing_owner_handles_allow_same_attempt_archive_recovery(runtime):
    f=runtime
    f.launch.unlink()
    atomic_json(f.folder/'runs/interrupted/manifest.json',dict(command=f.command,status='RUNNING'))
    assert f.module._wait_for_runtime_owner(f.folder,f.command,10.) is None
