"""Check the published Test24 snapshot against its local raw run archives."""
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from ..orchestration import atomic_json


def digest(path):
    with Path(path).open('rb') as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def check_digest(path, expected):
    result = digest(path)
    if result != expected:
        raise ValueError(f'Digest mismatch for {path}: {result} != {expected}')
    return result


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, encoding='utf-8').strip()


def require_base(root, config):
    branch = git(root, 'branch', '--show-current')
    head = git(root, 'rev-parse', 'HEAD')
    if branch != config['branch']:
        raise ValueError(f'Campaign requires {config["branch"]}, found {branch}')
    subprocess.run(['git', 'merge-base', '--is-ancestor', config['base_commit'], head], cwd=root, check=True)
    return dict(branch=branch, head=head, base_commit=config['base_commit'])


def installed_environment(root):
    if sys.version_info[:2] != (3, 10):
        raise ValueError(f'FFGD requires Python 3.10, found {sys.version}')
    installed = {}
    for line in (root / 'requirements-ffgd.txt').read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            package, expected = line.split('==', 1)
            actual = version(package)
            if actual.split('+', 1)[0] != expected:
                raise ValueError(f'{package} must match {expected}, found {actual}')
            installed[package] = actual
    import torch
    return dict(python=sys.version.split()[0], interpreter=sys.executable, packages=installed,
                cuda_available=torch.cuda.is_available())


def audit_stage(root, output, config, record_progress):
    from ..model_io import load_model
    from ..robot import Robot

    repo = require_base(root, config)
    environment = installed_environment(root)
    history = config['history']
    previous = (root / history['workspace']).resolve()
    test = root / history['test24']
    original = previous / history['test24']
    checkpoint = previous / history['checkpoint']
    holdout = test / 'frozen_v1/holdout_manifest.json'
    comparison = test / 'benchmark_v1/comparison.json'
    analysis = test / 'benchmark_v1/analysis.json'
    frozen_source = test / 'benchmark_v1/frozen_analysis_v1.py'
    checks = {
        holdout: history['holdout_sha256'],
        comparison: history['comparison_sha256'],
        analysis: history['analysis_sha256'],
        checkpoint: history['checkpoint_sha256'],
    }
    for file, sha in checks.items():
        check_digest(file, sha)
        if file.is_relative_to(test):
            check_digest(original / file.relative_to(test), sha)
    subprocess.run(['git', 'diff', '--quiet', repo['base_commit'], '--', str(test.relative_to(root)),
                    'requirements-ffgd.txt', 'scripts/ffgd_analyze_joint_pair_test.py',
                    'paper/EXPERIMENT_TEST24_PROTOCOL.md'], cwd=root, check=True)
    comparison_data = read_json(comparison)
    inputs = comparison_data['inputs']
    check_digest(frozen_source, inputs['analysis_sha256'])
    check_digest(root / 'paper/EXPERIMENT_TEST24_PROTOCOL.md', inputs['protocol_sha256'])
    frozen = read_json(holdout)
    items = frozen['problems']
    if len(items) != 24 or len({item['id'] for item in items}) != 24:
        raise ValueError('The frozen Test24 manifest requires 24 distinct tasks')
    for item in items:
        public = holdout.parent / item['path']
        check_digest(public, item['sha256'])
        state = public.parent / read_json(public)['initial']['snapshot_file']
        check_digest(state, item['initial_state_sha256'])
        check_digest(original / public.relative_to(test), item['sha256'])
        check_digest(original / state.relative_to(test), item['initial_state_sha256'])
    _, weights, checkpoint_identity = load_model(checkpoint, device='cpu')
    physical = Robot()
    if len(weights['mean']) != 323 or physical.physical_hash != weights['robot_physical_hash']:
        raise ValueError('The V1 checkpoint does not match the robot or the 323-coordinate task contract')
    prior = (previous / history['prior_manifest']).resolve()
    prior_meta = read_json(prior)
    prior_hash = check_digest(prior.parent / 'prior.npz', prior_meta['data_hash'])
    if prior_hash != checkpoint_identity['dataset_hash'] or prior_meta['free_dim'] != 323:
        raise ValueError('The archived V1 training data does not match the EMA checkpoint')
    record_progress(dict(operation='REPRODUCE_TEST24_STATISTICS', verified_tasks=len(items)))
    reproduced = output / 'test24_recomputed.json'
    subprocess.run([sys.executable, str(root / 'scripts/ffgd_analyze_joint_pair_test.py'),
                    '--comparison', str(comparison), '--output', str(reproduced),
                    '--frozen-analysis-source', str(frozen_source)], cwd=root, check=True)
    recomputed = read_json(reproduced)
    if recomputed != read_json(analysis):
        raise ValueError('Recomputed Test24 statistics differ from the published result')
    for file, sha in checks.items():
        check_digest(file, sha)
    source_map = {path.relative_to(root).as_posix(): digest(path)
                  for path in sorted((root / 'ffgd').rglob('*.py'))}
    atomic_json(output / 'source_index.json', source_map)
    receipt = dict(repository=repo, environment=environment, checkpoint=str(checkpoint),
                   checkpoint_sha256=checks[checkpoint], prior_manifest=str(prior), prior_sha256=prior_hash,
                   robot_physical_hash=physical.physical_hash, frozen_tasks=len(items),
                   test24_audit=recomputed['audit'], reproduced_sha256=digest(reproduced),
                   source_index_entries=len(source_map))
    atomic_json(output / 'audit.json', receipt)
    return dict(status='PASSED', outputs=[output / name for name in
                                          ('audit.json', 'test24_recomputed.json', 'source_index.json')],
                budget=dict(frozen_tasks=len(items), archived_candidates=recomputed['audit']['requested_candidates']),
                summary='Python 3.10、基线、24 个冻结任务及历史统计复现通过')
