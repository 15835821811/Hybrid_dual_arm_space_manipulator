"""Environment, frozen-history, configuration, and restart evidence for S0."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import psutil

from ..orchestration import atomic_json
from .campaign import BlockedWork, ProcessFailure, STAGES, done, run_units
from .history import audit_stage, check_digest, digest, git, installed_environment, read_json, require_base


def _terminal(command, root, log):
    process=subprocess.run(command,cwd=root,encoding='utf-8',errors='replace',text=True,
                           stderr=subprocess.STDOUT,stdout=subprocess.PIPE)
    log.parent.mkdir(parents=True,exist_ok=True)
    log.write_text(process.stdout,encoding='utf-8')
    return process


def record_baseline(work):
    root,config=work.root,work.config
    history=config['history']
    repo=require_base(root,config)
    pinned=git(root,'rev-parse','codex/ffgd-latest-20261201')
    if pinned!=config['base_commit']:
        raise ValueError('V1 branch reference differs from the fixed base commit')
    test=root/history['test24']
    old=(root/history['workspace']).resolve()
    requested={
        'test24_config':root/'configs/ffgd/unified/joint_pair_paper_test24.json',
        'v1_planning_config':root/'configs/ffgd/unified/plan_joint_pair_alignment.json',
        'protocol':root/'paper/EXPERIMENT_TEST24_PROTOCOL.md',
        'published_result':root/'paper/EXPERIMENT_RESULTS_JOINT_PAIR_TEST24.md',
        'holdout':test/'frozen_v1/holdout_manifest.json',
        'comparison':test/'benchmark_v1/comparison.json',
        'analysis':test/'benchmark_v1/analysis.json',
        'prior_diagnostic':test/'benchmark_v1/prior_diagnostic.json',
        'checkpoint':old/history['checkpoint'],
        'checkpoint_identity':(old/history['checkpoint']).with_suffix('.identity.json'),
        'source_prior_manifest':old/history['prior_manifest'],
        'model_urdf':root/'dual_arm_space_robot_2026/urdf/dual_arm_space_robot_2026.urdf',
        'requirements':root/'requirements-ffgd.txt',
    }
    evidence={name:dict(path=str(file.resolve()),sha256=digest(file) if file.is_file() else None,
                        state='PRESENT' if file.is_file() else 'MISSING') for name,file in requested.items()}
    for field in ('holdout','comparison','analysis','checkpoint'):
        if evidence[field]['sha256'] is not None:
            check_digest(requested[field],history[field+'_sha256'])
    untouched = ['artifacts/ffgd/paper_test24','configs/ffgd/unified/joint_pair_paper_test24.json',
                 'configs/ffgd/unified/plan_joint_pair_alignment.json','paper/EXPERIMENT_TEST24_PROTOCOL.md',
                 'paper/EXPERIMENT_RESULTS_JOINT_PAIR_TEST24.md','requirements-ffgd.txt']
    subprocess.run(['git','diff','--quiet',config['base_commit'],'--',*untouched],cwd=root,check=True)
    files=work.output/'baseline/manifest.json'
    document_hashes={name:digest(root/name) for name in ('spec.md','plan.md','todo.md','status.md')}
    historical_holdout=read_json(requested['holdout']) if requested['holdout'].is_file() else None
    witness_hashes=[]
    if historical_holdout is not None:
        holdout_v1=(old/history['test24']/'frozen_v1')
        for item in historical_holdout['problems']:
            problem=requested['holdout'].parent/item['path']
            snapshot=problem.parent/read_json(problem)['initial']['snapshot_file']
            identities=dict(id=item['id'],public=check_digest(problem,item['sha256']),
                            snapshot=check_digest(snapshot,item['initial_state_sha256']))
            original_problem=holdout_v1/item['path']
            if original_problem.is_file():
                check_digest(original_problem,identities['public'])
            witness_hashes.append(identities)
    previous_summary=work.root/'artifacts/ffgd/v2_campaign/campaign_state.json'
    paused=work.root.parent/'ffgd-core/artifacts/ffgd/core/previous_campaign_pause.json'
    archived=dict(protocol='older multi-reference Hint16',
                  state_file=str(previous_summary),state_sha256=digest(previous_summary) if previous_summary.is_file() else None,
                  stop_receipt=str(paused),stop_sha256=digest(paused) if paused.is_file() else None)
    atomic_json(files,dict(repository=repo,baseline_ref='codex/ffgd-latest-20261201',
                       working_tree=git(root,'status','--porcelain=v1','--untracked-files=all').splitlines(),
                       checked_paths=untouched,inputs=evidence,frozen_tasks=witness_hashes,
                       specification_document_hashes=document_hashes,archived_v2_run=archived))
    missing=[key for key,value in evidence.items() if value['state']=='MISSING']
    if missing:
        raise BlockedWork(f'V1 工件缺失 {" ".join(missing)}。补齐 manifest 所列路径后用 --resume 恢复 T00')
    return done([files],f"锁定 V1 {pinned[:8]}、{len(witness_hashes)} 个 Test24 公开初态和原始证据",
                historical_tasks=len(witness_hashes))


def verify_environment(work):
    import mujoco
    import numpy as np
    import torch

    from ..api import boundary_codec
    from ..data import _joint_pair_control
    from ..model_io import load_model
    from ..physics import DifferentiableTree, tensor
    from ..propagation import Propagator
    from ..robot import Robot

    torch.set_num_threads(1)
    environment=installed_environment(work.root)
    checkpoint=(work.root/work.config['history']['workspace']/work.config['history']['checkpoint']).resolve()
    check_digest(checkpoint,work.config['history']['checkpoint_sha256'])
    model,weights,identity=load_model(checkpoint)
    robot=Robot()
    initial=robot.snapshot(robot.new_data())
    tree=DifferentiableTree(robot)
    prop=Propagator(tree,initial)
    codec=boundary_codec(robot,initial,4.5,24,origin='initial_position',parameter_basis='interior_cosine')
    start=prop.initial_q
    goal=np.clip(start+np.linspace(-.01,.01,17),robot.lower+.001,robot.upper-.001)
    free=codec.encode(_joint_pair_control(start,goal,codec.n))
    with torch.no_grad():
        actual=prop.rollout(codec,tensor(free),10)
    qr,vr=prop.native_rollout(codec,free,10)
    error=max(float(abs(actual['qpos'].numpy()-qr).max()),float(abs(actual['velocity'].numpy()-vr).max()))
    physical=robot.metadata()
    if error>1.e-9 or len(free)!=323 or robot.B.shape!=(67,17) or weights['robot_physical_hash']!=robot.physical_hash:
        raise ValueError('Python/MuJoCo propagation or loaded checkpoint fails the numerical smoke contract')
    smi=shutil.which('nvidia-smi')
    log=work.log_dir/'gpu_inventory.log'
    gpu=None if smi is None else _terminal([smi,'--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],work.root,log)
    disk=shutil.disk_usage(work.root)
    memory=psutil.virtual_memory()
    report=work.output/'baseline/environment.json'
    atomic_json(report,dict(environment,torch_runtime=torch.__version__,mujoco_runtime=mujoco.__version__,
                          os=platform.platform(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),
                          cpu=platform.processor(),gpu_inventory=None if gpu is None else gpu.stdout.strip(),
                          ram_bytes=memory.total,ram_available_bytes=memory.available,disk_free_bytes=disk.free,
                          checkpoint_update=identity['update'],checkpoint_sha256=identity['sha256'],
                          network=type(model).__name__,robot_model_sha256=physical['model_hash'],
                          robot_physical_sha256=robot.physical_hash,driven=physical['nu'],
                          reduced_coordinates=robot.B.shape[1], spline_free_dimension=len(free),
                          propagated_points=len(qr),torch_to_native_max_absolute_error=error))
    return done((report,log) if gpu is not None else (report,),f'锁定依赖、V1 EMA 和 {len(qr)} 点原生传播核对通过')


def verify_regressions(work):
    root=work.root
    selected=('test_boundary.py','test_boundary_origin.py','test_robot.py','test_mass_rows.py',
              'test_momentum_optimization.py','test_diffusion_software.py','test_validation.py',
              'test_selection.py','test_baselines.py','test_problem_contract.py','test_architecture_guard.py')
    log=work.log_dir/'pytest.log'
    process=_terminal([sys.executable,'-m','pytest','-q',*[f'ffgd/tests/{name}' for name in selected]],root,log)
    if process.returncode:
        raise ValueError(f'V1 核心回归未通过，详情见 {log}')
    archive=work.log_dir/'historical'
    archive.mkdir(exist_ok=True)
    historical=audit_stage(root,archive,work.config,work.progress)
    stats=read_json(archive/'test24_recomputed.json')
    candidates=[stats['overall'][key]['candidate_passes'] for key in ('guided','quintic','post','bare')]
    tasks=[stats['overall'][key]['tasks_passed'] for key in ('guided','quintic','post','bare')]
    if candidates!=[42,39,40,0] or tasks!=[18,14,17,0] or stats['audit']['requested_candidates']!=288:
        raise ValueError('Historical Test24 counts differ from the registered result')
    report=work.output/'baseline/regression.json'
    atomic_json(report,dict(pytest_exit=process.returncode,pytest_targets=selected,
                            pytest_summary=process.stdout.splitlines()[-1],ordering=['A','B','C','D'],
                            candidate_pass=candidates,candidate_denominator=72,task_pass=tasks,task_denominator=24,
                            comparison_audit=stats['audit'],historical_analysed_candidates=288))
    return done((report,log,*historical['outputs']),f"{process.stdout.splitlines()[-1]}，Test24 的 288 条归档候选统计一致")


def verify_entry(work):
    command=[sys.executable,str(work.root/'scripts/ffgd_run_campaign.py'),'--validate-config','--config']
    yes=work.log_dir/'valid.log'
    no=work.log_dir/'invalid.log'
    invalid=work.log_dir/'invalid.json'
    atomic_json(invalid,dict(work.config,campaign_id='UNREGISTERED_FIXTURE'))
    good=_terminal([*command,str(work.config_file)],work.root,yes)
    bad=_terminal([*command,str(invalid)],work.root,no)
    if good.returncode or 'validated 47 task IDs' not in good.stdout or not bad.returncode or 'Invalid FFGD V2' not in bad.stdout:
        raise ValueError('The real campaign CLI did not accept the registered config and reject the invalid fixture')
    report=work.output/'baseline/entry_smoke.json'
    atomic_json(report,dict(task_ids=sum(map(len,STAGES.values())),valid_exit=good.returncode,invalid_exit=bad.returncode,
                           campaign_log=str(work.output/'campaign_state.json'),config_sha256=digest(work.config_file)))
    return done((report,yes,no),'统一入口接受 47 项依赖配置，并拒绝非法配置')


def _resume_fixture(directory):
    path=directory/'config.json'
    config=dict(campaign_id='SOFTWARE_RESTART_FIXTURE', max_process_retries=2)
    if not path.exists():
        atomic_json(path,config)
    ids=('F00','F01','F02')
    seeds=(817,821,823)

    def fixture(work):
        if work.task=='F01' and work.attempt==1:
            os._exit(91)
        if work.task=='F01' and work.attempt==2:
            process=_terminal([sys.executable,'-c','raise SystemExit(49)'],work.root,work.log_dir/'native_failure.log')
            if process.returncode==49:
                raise ProcessFailure('fixture child exited with 49')
        artifact=work.output/f'{work.task}.json'
        if artifact.exists():
            raise ValueError(f'Durable already committed fixture was run again: {artifact}')
        seed=seeds[ids.index(work.task)]
        outcome='REJECTED' if work.task=='F02' else 'PLAN_VALID'
        atomic_json(artifact,dict(task=work.task,seed=seed,outcome=outcome))
        return done([artifact],outcome,seed=seed,fixture=True)

    dependencies=dict(F00=(),F01=('F00',),F02=('F01',))
    return run_units(Path.cwd(),directory,path,config,ids,dependencies,dict.fromkeys(ids,fixture),resume=True)


def verify_resume(work):
    folder=work.log_dir/'resume_fixture'
    folder.mkdir(exist_ok=True)
    command=[sys.executable,'-m','ffgd.v2.spec_baseline',str(folder)]
    first_log,second_log,third_log=[work.log_dir/f'restart_{index}.log' for index in range(1,4)]
    first=_terminal(command,work.root,first_log)
    active=folder/'campaign_state.json'
    before=work.log_dir/'before_restart.json'
    shutil.copyfile(active,before)
    first_artifact=folder/'F00.json'
    stamp=digest(first_artifact),first_artifact.stat().st_mtime_ns
    second=_terminal(command,work.root,second_log)
    third=_terminal(command,work.root,third_log)
    state=read_json(active)
    calls={name:[item['status'] for item in row['attempts']] for name,row in state['work_units'].items()}
    ordered=[read_json(folder/f'{name}.json') for name in calls]
    expected={'F00':['DONE'],'F01':['INTERRUPTED','FAILED_NEEDS_FIX','DONE'],'F02':['DONE']}
    if (first.returncode,second.returncode,third.returncode)!=(91,0,0) or calls!=expected or [
            row['seed'] for row in ordered]!=[817,821,823] or ordered[-1]['outcome']!='REJECTED' or (
                digest(first_artifact),first_artifact.stat().st_mtime_ns)!=stamp:
        raise ValueError('Restart fixture lost a record, repeated a seed or exceeded retry policy')
    report=work.output/'baseline/resume_test.json'
    atomic_json(report,dict(outcomes=ordered,attempts=calls,actual_process_exit_codes=[91,0,0],
                            unchanged_first_artifact_sha256=stamp[0],unchanged_mtime_ns=stamp[1],
                            prior_snapshot=str(before),final_snapshot=str(active)))
    return done((report,before,active,first_log,second_log,third_log),'真实进程中断、一次子进程异常和合法拒绝均按原种子恢复')


def freeze_initial_protocol(work):
    config=work.config
    b=config['initial_budgets']
    matrix=(16,96,3,32,450,4096,512,1024,6)
    actual=tuple(b[key] for key in ('hint16_tasks','test96_tasks','candidates_per_task','ddim_calls',
                   'wall_seconds_per_task_and_method','train_families','val_families',
                   'ablation_train_families','goal_modes_per_family'))
    if matrix!=actual or b['physical_optimization']!=dict(gradient_evaluations=12,local_metric_refreshes=12,
                energy_evaluations=36) or b['multi_budget_updates']!=[6,12,24]:
        raise ValueError('Initial campaign counts differ from spec.md')
    family=read_json(work.root/config['dataset_config'])
    hint=read_json(work.root/config['s1_config'])
    test=read_json(work.root/config['test96_config'])
    v1=read_json(work.root/'configs/ffgd/unified/plan_joint_pair_alignment.json')['budget']
    sampling=v1['sampling']
    if (family['train_families'],family['val_families'],family['ablation_train_families'],family['target_modes'])!=(4096,512,1024,6):
        raise ValueError('Family generation size differs from the registered initial protocol')
    if (len(hint['strata'])*hint['tasks_per_stratum']!=16 or len(set(hint['candidate_seeds']))!=3 or
            4*test['tasks_per_stratum']!=96 or len(test['candidate_seeds'])!=3 or
            (sampling['steps'],sampling['guide_steps'],sampling['updates_per_step'],sampling['line_trials'])!=(32,12,1,2) or
            sampling['max_control_change']!=b['maximum_control_change_rad'] or
            test['physical_budget']!=b['physical_optimization'] or max(test['wall_seconds'])!=450 or
            v1['max_wall_seconds']!=450 or v1['cpu_threads']!=4):
        raise ValueError('Hint16/Test96/V1 budgets do not agree with spec.md')
    report=work.output/'baseline/config_audit.json'
    paths=[work.config_file,*[work.root/config[key] for key in ('dataset_config','s1_config','test96_config')]]
    locked={str(file):digest(file) for file in paths}
    atomic_json(report,dict(config_hashes=locked,registered_budgets=b,hint16_requested=384,test96_requested=1728,
                            formal_test_frozen=False))
    return done([report],'初始开发协议与 4096/512 任务族、384/1728 候选和 12/12/36 预算核对通过')


if __name__=='__main__':
    raise SystemExit(_resume_fixture(Path(sys.argv[1]).resolve()))
