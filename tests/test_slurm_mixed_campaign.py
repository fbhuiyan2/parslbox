"""Test the copyable mixed kit without a scheduler or GPUs."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from parslbox.api import ParslBox
from parslbox.utils.config_generator import ConfigGenerator

KIT = Path(__file__).resolve().parents[1] / 'job_test' / 'slurm_mixed'


@pytest.fixture
def kit(tmp_path, monkeypatch):
    copied = tmp_path / 'copied-kit'
    shutil.copytree(KIT, copied, ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.syspath_prepend(str(copied))
    spec = importlib.util.spec_from_file_location('mixed_campaign_test', copied / 'campaign.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_file(tmp_path, system):
    path = tmp_path / 'working.yaml'
    config = yaml.safe_load(ConfigGenerator([system], ['python', 'lammps-kk']).generate())
    config[system]['pbx_python_env_setup'] = f'export PATH={Path(sys.executable).parent}:$PATH'
    config['lammps-kk'][system]['executable_path'] = '/bin/true'
    config['lammps-kk'][system]['environment_setup'] = 'export USER_SITE_TEST=1'
    path.write_text(yaml.safe_dump(config))
    return path


def make_evidence(kit, root, batch, *, collide=False, wrong_lammps_size=False, serialize=False):
    plan = json.loads((root / 'campaign.json').read_text())
    (root / 'run').mkdir(exist_ok=True)
    kit.write_json(root / 'run' / 'slurm_grant.json', {
        'job_id': batch, 'hosts': [{'host': h, 'cpus': plan['cpus_per_node'],
                                   'gpus': plan['gpus_per_node'], 'memory_mib': 32768}
                                  for h in ('n1', 'n2')]})
    for index, job in enumerate(plan['jobs']):
        path = root / job['name']
        sub = not job['full_node']
        start = 100 if sub and not serialize else 200 + index * 100
        end = start + 20
        for node in range(job['nodes']):
            for slot in range(job['ranks_per_node']):
                rank = node * job['ranks_per_node'] + slot
                count = job['cpus_per_rank']
                base = (0 if collide else index * 32) if sub else 0
                row = {'host': f'n{node+1}', 'rank': rank, 'step': str(index), 'batch': batch,
                       'cpus': list(range(base + slot * count, base + (slot + 1) * count)),
                       'uuid': [f'gpu-{node}-{slot + (index % 2 if sub else 0)}'] if job['gpus'] else [],
                       'start': start}
                if job['workload'] == 'python':
                    row['end'] = end
                kit.write_json(path / f'rank-{rank}.json', row)
        if job['workload'] == 'lammps':
            n_ranks = 1 if wrong_lammps_size else job['ranks_per_node'] * job['nodes']
            (path / 'log.lammps').write_text(f'  {n_ranks} by 1 by 1 MPI processor grid\n'
                                           f'Loop time of 19 on {job["ranks_per_node"] * job["nodes"]} procs '
                                           'for 100 steps with 6912 atoms\n'
                                           'Total wall time: 0:00:20\n')
            (path / 'lammps-start.txt').write_text(str(start))
            (path / 'lammps-end.txt').write_text(str(end))
    return plan


def make_worker_evidence(kit, root, plan, failure):
    path = root / 'run' / '000' / 'htex_slurm_managed'
    path.mkdir(parents=True)
    registrations = []
    for node in range(1, 3):
        mid = f'manager-{node}'
        registrations.append(f"INFO Registration info for manager {mid.encode()!r}: "
                             f"{dict(hostname=f'n{node}', block_id='0', worker_count=2)!r}\n")
        directory = path / 'block-0' / mid
        directory.mkdir(parents=True)
        if failure != 'worker-missing' or node == 1:
            (directory / 'worker_0.log').write_text('INFO Worker 0 started\n')
    (path / 'interchange.log').write_text(''.join(registrations))
    for job in plan['jobs']:
        if not job['full_node']:
            continue
        for node in range(job['nodes']):
            rank_file = root / job['name'] / f'rank-{node * job["ranks_per_node"]}.json'
            rank = json.loads(rank_file.read_text())
            cpus = job['cpus_per_node'] * job['nodes']
            memory = (30 if failure == 'worker-memory' else 32) * job['nodes']
            rank['live_steps'] = {'application': {'StepId': f'1138.{rank["step"]}', 'CPUs': str(cpus),
                                                   'TRES': f'cpu={cpus},mem={memory}G,gres/gpu={job["gpus"]}'},
                                  'workers': [{'StepId': '1138.50', 'Nodes': '2', 'Tasks': '2',
                                               'TRES': ('cpu=2,gres/gpu=2' if failure == 'worker-gpu' else 'cpu=2')}]}
            rank_file.write_text(json.dumps(rank))


@pytest.mark.parametrize('site,partition,qos,simple', [
    ('kestrel', 'gpu-h100s', None, False), ('perlmutter', None, 'regular', False),
    ('kestrel-cpu', 'test-cpu', None, False), ('kestrel-cpu', 'test-cpu', None, True),
    ('perlmutter-cpu', None, 'regular', False), ('perlmutter', None, 'regular', True),
    ('perlmutter-cpu', None, 'regular', True),
])
def test_registers_fresh_both_apps_and_analysis(kit, tmp_path, site, partition, qos, simple):
    config = config_file(tmp_path, kit.SITES[site])
    old = config.read_bytes()
    root = tmp_path / 'fresh'
    plan, effective, exe = kit.make_plan(SimpleNamespace(site=site, partition=partition, qos=None,
                                                         account='proj', config=config, lammps_app=None,
                                                         simple_workers=simple))
    assert not root.exists()
    kit.register(root, plan, effective, exe)
    assert config.read_bytes() == old
    assert not (tmp_path / 'jobs.db').exists()
    assert plan['qos'] == qos
    slurm = effective['schedulers']['slurm']['template']
    assert ('--partition=' in slurm) == bool(partition)
    rows = kit.pbx(root).list_jobs()
    assert len(rows) == (9 if plan['gpus_per_node'] else 7)
    assert plan['system'] == kit.SITES[site] + ('-simple' if simple else '')
    assert plan['distributed_workers'] == (not simple and site != 'kestrel')
    assert not any('slurm_steps' in effective[p] for p in (plan['system'], kit.SITES[site]))
    assert ('--gpus-per-node' in effective[plan['system']]['sched_opts']) == bool(plan['gpus_per_node'])
    assert {r['app'] for r in rows} == {'lammps-kk', 'python'}
    analysis = rows[-1]
    assert analysis['in_file'] == 'analyze.py'
    assert list(map(int, json.loads(analysis['parents']))) == [r['job_id'] for r in rows[:-1]]
    assert sum(r['num_nodes'] == 2 and r['ngpus'] == plan['gpus_per_node'] * 2 for r in rows) == 2
    assert all((root / 'kit' / f).is_file() for f in plan['kit_sha256'])
    with pytest.raises(FileExistsError):
        kit.register(root, plan, effective, exe)


@pytest.mark.parametrize('failure', [None, 'collide', 'mpi', 'serial', 'no-analysis', 'no-grant',
                                     'distributed', 'worker-missing', 'worker-gpu', 'worker-memory',
                                     'cpu', 'cpu-serial'])
def test_one_command_one_submit_and_final_report(kit, tmp_path, monkeypatch, failure):
    root = tmp_path / 'run-mixed'
    cpu = failure in ('cpu', 'cpu-serial')
    distributed = cpu or failure == 'distributed' or (failure or '').startswith('worker-')
    profile = 'kestrel-cpu' if cpu else 'perlmutter-gpu' if distributed else 'kestrel-gpu'
    cfg = config_file(tmp_path, profile)
    monkeypatch.setattr(kit.shutil, 'which', lambda cmd: f'/fake/{cmd}')
    calls = []
    real_run = subprocess.run

    def fake_scheduler(args, **kwargs):
        if args[0] == 'sbatch':
            calls.append(args)
            script = (root / 'run' / 'submit.sh').read_text()
            for directive in ('--nodes=2', '--time=00:20:00', f'--cpus-per-task={104 if cpu else 128}',
                              '--mem=32768M', '--static', f'--config {profile}'):
                assert directive in script
            assert ('--gpus-per-node=4' in script) == (not cpu)
            assert '--slurm-step-settings' not in script
            assert '--respawn' not in script
            assert '--exclusive' not in script
            if distributed:
                effective = yaml.safe_load((root / 'config.yaml').read_text())
                assert 'slurm_steps' not in effective[profile]
                assert effective['lammps-kk'][profile]['environment_setup'] == 'export USER_SITE_TEST=1'
            return subprocess.CompletedProcess(args, 0, 'Submitted batch job 1138\n', '')
        if args[0] == 'squeue':
            return subprocess.CompletedProcess(args, 0, '', '')
        if args[0] != 'sacct':
            return real_run(args, **kwargs)
        plan = make_evidence(kit, root, '1138', collide=failure == 'collide', wrong_lammps_size=failure == 'mpi',
                             serialize=failure in ('serial', 'cpu-serial'))
        if distributed:
            make_worker_evidence(kit, root, plan, failure)
        api = kit.pbx(root)
        if failure != 'no-analysis':
            api.update_jobs([job['id'] for job in plan['jobs']], status='Done')
            final = root / 'final-analysis'
            env = {**os.environ, 'SLURM_JOB_ID': '1138', 'PYTHONDONTWRITEBYTECODE': '1'}
            real_run([sys.executable, 'analyze.py'], cwd=final, env=env, check=True)
            assert (final / 'PBX_JOB_STATUS_REPORT').read_text() == 'Done'
            api.update_jobs([plan['analysis_id']], status='Done')
        else:
            api.update_jobs([plan['jobs'][1]['id']], status='Failed')
            (root / 'run' / 'pbx_scheduler.out').write_text('srun: error: Invalid account\n')
        if failure == 'no-grant':
            (root / 'run' / 'slurm_grant.json').rename(root / 'saved-grant.json')
        return subprocess.CompletedProcess(args, 0, '1138|COMPLETED|0:0\n', '')

    monkeypatch.setattr(subprocess, 'run', fake_scheduler)
    if cpu:
        options = ['--site', 'kestrel-cpu', '--partition', 'test-cpu']
    elif distributed:
        options = ['--site', 'perlmutter', '--qos', 'holiday_gpu']
    else:
        options = ['--site', 'kestrel', '--partition', 'gpu-h100s']
    rc = kit.main(['--root', str(root), '--config', str(cfg), '--account', 'proj', '--confirm', *options])
    assert len(calls) == 1
    report = json.loads((root / 'report.json').read_text())
    assert report['batch_id'] == '1138'
    assert report['scheduler']['state'] == 'COMPLETED'
    success = failure in (None, 'distributed', 'cpu')
    assert report['ok'] == success
    assert rc == (not success)
    if cpu:
        assert len(report['jobs']) == 6
        assert report['same_host_subnode_overlap'] == {
            'cpu_cpu': failure == 'cpu', 'gpu_gpu': None, 'cpu_gpu': None}
        assert report['requested']['gpus_per_node'] == 0
        assert report['requested']['cpus_per_node'] == 104
        assert all(check['ok'] for hosts in report['distributed_workers']['full_node_checks'].values()
                   for check in hosts.values())
    elif distributed:
        assert report['distributed_workers']['full_node_checks']
        if failure == 'distributed':
            assert {m['host'] for m in report['distributed_workers']['managers']} == {'n1', 'n2'}
        else:
            assert any('worker' in error for error in report['errors'])
    elif failure is None:
        assert all(report['same_host_subnode_overlap'].values())
        assert report['analysis_job']['status'] == 'Done'
    elif failure == 'collide':
        assert any('conflict' in e for e in report['errors'])
    elif failure == 'no-analysis':
        assert 'Invalid account' in report['first_actionable_error']['message']
    elif failure == 'no-grant':
        assert any('No allocation grant' in e for e in report['errors'])
    elif failure == 'mpi':
        assert any('MPI ranks' in e for e in report['errors'])
    else:
        assert not any(report['same_host_subnode_overlap'].values())


def test_report_only_cannot_resubmit(kit, tmp_path, monkeypatch):
    root = tmp_path / 'existing'
    root.mkdir()
    kit.write_json(root / 'submission.json', {'success': True, 'job_id': '123'})
    monkeypatch.setattr(kit.shutil, 'which', lambda cmd: f'/fake/{cmd}')
    monkeypatch.setattr(kit, 'finish', lambda got_root, batch, _: 0 if (got_root, batch) == (root, '123') else 7)
    monkeypatch.setattr(kit, 'register', lambda *a: pytest.fail('registered again'))
    monkeypatch.setattr(kit, 'submit', lambda *a: pytest.fail('submitted again'))
    assert kit.main(['--root', str(root), '--report-only']) == 0


def test_pending_batch_is_not_terminal_even_if_accounting_has_old_record(kit, monkeypatch):
    monkeypatch.setattr(kit, 'query', lambda command, *_: '123|PENDING\n' if command == 'squeue' else '123|FAILED|1:0\n')
    assert kit.batch_state('123') is None


def test_rank_wrapper_execs_lammps_in_original_task(kit, tmp_path):
    case = {'workload': 'lammps', 'gpus_per_rank': 1}
    kit.write_json(tmp_path / 'case.json', case)
    command = 'import json, os, sys; print(json.dumps([os.getpid(), sys.argv[1:], os.environ["SLURM_PROCID"]]))'
    launcher = ('import os, sys, rank_probe; '
                'rank_probe.GPUOps.exercise = lambda self, n: ["gpu-fixture"] * n; '
                'print(os.getpid(), flush=True); sys.argv = sys.argv[1:]; rank_probe.main()')
    env = {**os.environ, 'PYTHONPATH': str(kit.HERE), 'PYTHONDONTWRITEBYTECODE': '1', 'SLURMD_NODENAME': 'n1',
           'SLURM_PROCID': '3', 'SLURM_STEP_ID': '4', 'SLURM_JOB_ID': '123'}
    result = subprocess.run([sys.executable, '-c', launcher, 'rank_probe.py', sys.executable,
                             '-c', command, '-sf', 'kk', '-in', 'in.lammps'], cwd=tmp_path,
                            env=env, text=True, capture_output=True, check=True)
    pid, child = result.stdout.splitlines()
    assert json.loads(child) == [int(pid), ['-sf', 'kk', '-in', 'in.lammps'], '3']
    observed = json.loads((tmp_path / 'rank-3.json').read_text())
    assert observed['step'] == '4' and observed['host'] == 'n1' and observed['uuid'] == ['gpu-fixture']
    assert observed['cpus'] and 'end' not in observed
