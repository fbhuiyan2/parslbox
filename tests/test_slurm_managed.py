from types import SimpleNamespace
import shlex

import pytest

from parslbox.resource_manager.exceptions import InsufficientResources
from parslbox.resource_manager.mpi_config import MPIBackend, MPIConfig
from parslbox.resource_manager.slurm_admission import SlurmAdmission
from parslbox.system_configs.loader import get_available_systems, get_system_config
from parslbox.resource_manager.slurm_steps import HostGrant, SlurmGrant, StepPlan, StepShape, read_grant


SYSTEM = SimpleNamespace(CORES_PER_NODE=128, GPUS_PER_NODE=4)
MPI = MPIConfig(backend=MPIBackend.SRUN)
ENV = {'SLURM_JOB_ID': '381', 'SLURM_JOB_NODELIST': 'n[1-3]', 'SLURM_JOB_CPUS_PER_NODE': '64(x2),32'}
DETAILS = '''JobId=381 BatchHost=n1 ReqTRES=cpu=160,mem=38G,gres/gpu=5,gres/gpu:h100=5
  Nodes=n[1-2] CPU_IDs=0-15,32-47,64-79,96-111 Mem=16384 GRES=gpu:h100:2(IDX:1,3)
  Nodes=n3 CPU_IDs=32-63 Mem=6144 GRES=gpu:h100:1(IDX:3)
'''


def make_query(details):
    def query(*args):
        if args[-1] == 'n[1-3]':
            return 'n1\nn2\nn3\n'
        if args[-1] == 'n[1-2]':
            return 'n1\nn2\n'
        assert args == ('scontrol', '-d', 'show', 'job', '381')
        return details
    return query


def test_reads_per_host_grants_and_keeps_counts_not_ids():
    grant = read_grant(ENV, make_query(DETAILS))
    assert grant == SlurmGrant('381', (HostGrant('n1', 64, 2, 16384, 1024),
                                       HostGrant('n2', 64, 2, 16384), HostGrant('n3', 32, 1, 6144)), 'h100')


@pytest.mark.parametrize('details', [DETAILS.replace('Mem=6144', 'Mem=0'),
                                     DETAILS.replace('GRES=gpu:h100:1(IDX:3)', 'Unknown=1'),
                                     DETAILS.replace('Nodes=n3', 'Nodes=n2')])
def test_does_not_guess_on_missing_grant(details):
    with pytest.raises(ValueError, match='Cannot establish'):
        read_grant(ENV, make_query(details))


def job(id, *, cpus=32, gpus=0, ranks=1, nodes=1):
    return dict(job_id=id, node_occupancy=cpus / 128 if not gpus else 1.0,
                ngpus=gpus, num_nodes=nodes, ranks_per_node=ranks)


@pytest.mark.parametrize(('gpus', 'ranks', 'flags'), [
    (0, 32, ['--gres=none', 'CUDA_VISIBLE_DEVICES=']),
    (1, 1, ['--gpus-per-task=h100:1']),
    (2, 1, ['--gpus-per-task=h100:2']),
    (1, 2, ['--gpus-per-node=h100:1', '--gpu-bind=single:2']),
    (4, 4, ['--gpus-per-task=h100:1']),
])
def test_slurm_commands_no_id_maps_or_overlap(gpus, ranks, flags):
    from parslbox.resource_manager.models import create_job_resource_spec

    shape = StepShape.from_job(create_job_resource_spec(job(1, gpus=gpus, ranks=ranks)), SYSTEM)
    plan = StepPlan(shape, ('n',), 8192, 'pbx-1-1', 'h100')
    argv = shlex.split(plan.command(MPI, '--mpi pmi2'))
    step = argv[argv.index('srun') + 1:]
    assert set(['--exact', '--mpi=pmi2', '--mem=8192', '--cpu-bind=threads', *flags]) <= set(step)
    assert '--overlap' not in step
    assert all('mask_cpu' not in token and 'map_gpu' not in token for token in step)
    assert 'SLURM_OVERLAP' in argv[:argv.index('srun')]
    with pytest.raises(ValueError, match='unsupported'):
        plan.command(MPI, '--overlap')
    with pytest.raises(ValueError, match='requires native'):
        plan.command(MPIConfig(backend=MPIBackend.OPENMPI))


def test_memory_holds_mixed_vector_even_when_cpus_and_gpus_fit():
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 128, 2, 1200),)), SYSTEM, None)
    gpu = ledger.assign_resources(job(1, gpus=1))
    assert gpu.memory_mib == 600  # 25% CPU, 50% GPU
    assert not ledger.consider(job(2, cpus=96), None)
    with pytest.raises(InsufficientResources):
        ledger.assign_resources(job(2, cpus=96))
    cpu = ledger.assign_resources(job(3, cpus=64))
    assert cpu.memory_mib == 600


def test_keeps_reservation_until_named_step_gone():
    live = ['pbx-1-1\n']
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 32, 1, 4096),)), SYSTEM, None,
                            query=lambda *_: live[0])
    ledger.assign_resources(job(1, gpus=1))
    ledger.free_resources_with_health_check(1, False, 'Node failure, optimistic stderr')
    assert ledger.free_node_capacity() == 0
    assert ledger.retiring == {1}
    live[0] = ''
    ledger._next_check = 0
    assert ledger.free_node_capacity() == 1
    assert not ledger.retiring


def test_multinode_default_and_exact_override():
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n1', 128, 4, 16384, 1024),
                                            HostGrant('n2', 128, 4, 16384))), SYSTEM, None)
    shape = job(1, nodes=2, gpus=8, ranks=4)
    assert not ledger.consider(shape, 16384)
    step = ledger.assign_resources(shape)
    assert step.memory_mib == 15360 and step.get_total_gpus() == 8
    assert '--ntasks=8' in step.command(MPI)
    assert '--nodes=1' in step.command(MPI, hook=True)


def test_preview_marks_unknown_ram_without_synthetic_binding(tmp_path):
    from parslbox.commands.helpers.resource_req import build_command_lines

    config = tmp_path / 'config.yaml'
    config.write_text('kestrel-gpu:\n  mpi:\n    backend: srun\n')
    result = build_command_lines([dict(job(1, gpus=2), app='python')], 'kestrel-gpu', config)
    command = result['jobs'][0]['command']
    assert '--mem=<grant-dependent>' in command
    assert '--gpus-per-task=2' in command
    assert 'mask_cpu:' not in command


def test_managed_cgroup_cap_is_not_applied_to_other_hosts(monkeypatch):
    from parslbox.resource_manager import slurm_steps

    monkeypatch.setattr(slurm_steps, '_job_memory_limit', lambda job: 10000)
    grant = read_grant(ENV, make_query(DETAILS))
    assert grant.hosts[0].usable_mib == 10000 - 1024
    assert grant.hosts[1].usable_mib == 16384


def test_managed_command_has_no_untrusted_gpu_or_cpu_flag_overrides():
    plan = StepPlan(StepShape(1, 1, 16, 0, False), ('n',), 1000, 'pbx-1-1')
    for flags in ('--cpus-per-task=64', '--mem-per-cpu=100', '--mpi=pmi2 --mpi=none'):
        with pytest.raises(ValueError, match='unsupported'):
            plan.command(MPI, flags)
    with pytest.raises(ValueError, match='single srun executable'):
        plan.command(MPIConfig(backend=MPIBackend.SRUN, mpi_cmd='mpiexec'))


def test_static_dispatch_attempts_two_subnode_jobs_on_one_host(monkeypatch):
    from parslbox.commands.helpers import schedule_helpers

    attempted = []
    jobs = [dict(job(i), status='Ready', app='python') for i in (1, 2)]
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 64, 2, 16384),)), SYSTEM,
                            SimpleNamespace(get_dependency_ready_jobs=lambda _: jobs))
    ledger._backlogged_jobs_set.update((1, 2))
    ctx = SimpleNamespace(slurm_steps=True, resource_manager=ledger, app_configs={'python': {}},
                          app_instances={'python': object()}, remaining_walltime=lambda: 100)
    monkeypatch.setattr(schedule_helpers, 'should_gate_dispatch', lambda *_: False)

    def dispatch(row, *_):
        ledger.assign_resources(row)
        attempted.append(row['job_id'])
        return 'dispatched'

    monkeypatch.setattr(schedule_helpers, '_try_dispatch', dispatch)
    assert schedule_helpers.dispatch_static(ctx) == 2
    assert attempted == [1, 2]


WORKER_PROFILES = [
    (base + suffix, suffix == '')
    for base in ('perlmutter-gpu', 'perlmutter-cpu', 'kestrel-cpu')
    for suffix in ('', '-simple')
]


@pytest.mark.parametrize('profile,distributed', WORKER_PROFILES)
def test_worker_profile_preview_and_workers_without_mode_stanza(tmp_path, profile, distributed):
    from parsl.launchers import SimpleLauncher, SrunLauncher
    from parslbox.commands.helpers.resource_req import build_command_lines
    from parslbox.resource_manager.slurm_steps import managed_worker_config
    from parslbox.system_configs.loader import get_system_config

    config = tmp_path / 'config.yaml'
    config.write_text(f'{profile}:\n  mpi:\n    backend: srun\n    cpu_bind_method: cores\n')
    system = get_system_config(profile)
    result = build_command_lines([dict(job(1, gpus=min(2, system.GPUS_PER_NODE)), app='python')], profile, config)
    command = result['jobs'][0]['command']
    assert '--exact' in command and '--overlap' not in command and '--cpu-bind=threads' in command
    assert ('SLURM_STEP_ID' in shlex.split(command)) is distributed
    assert ('SLURM_MPI_TYPE' in shlex.split(command)) is distributed
    assert ('SLURM_JOB_ID' in shlex.split(command)) is False

    hosts = tuple(HostGrant(f'n{i}', system.CORES_PER_NODE, system.GPUS_PER_NODE, 32768) for i in range(2000))
    config = managed_worker_config(system, SlurmGrant('1', hosts), 3000, tmp_path, 0)
    executor = config.executors[0]
    launcher = executor.provider.launcher
    if distributed:
        assert isinstance(launcher, SrunLauncher)
        assert executor.provider.nodes_per_block == len(hosts)
        assert executor.max_workers_per_node == 2
        flags = {'--overlap', '--exact', '--cpus-per-task=1', '--gres=none', '--mem=0', '--mpi=none'}
        line = next(line for line in launcher('echo worker', 1, len(hosts)).splitlines() if line.startswith('srun '))
        assert flags <= set(line.split())
        assert 'SLURM_GPUS_PER_NODE' in executor.provider.worker_init
        assert 'SLURM_JOB_NUM_NODES' not in executor.provider.worker_init
    else:
        assert isinstance(launcher, SimpleLauncher) and executor.provider.nodes_per_block == 1
        assert executor.max_workers_per_node == 8


@pytest.mark.parametrize('profile,apps,managed', [
    ('perlmutter-gpu', ['python'], True),
    ('perlmutter-gpu-simple', ['python'], True),
    ('perlmutter-gpu-simple', ['lammps'], False),
    ('perlmutter-gpu', ['orca'], False),
    ('perlmutter-gpu', ['python', 'lammps'], 'reject'),
    ('kestrel-gpu', ['python'], True),
    ('kestrel-cpu', ['python'], True),
    ('delta-gpu', ['python', 'lammps'], 'reject'),
])
def test_submission_auto_selects_scoped_launch_mode(tmp_path, monkeypatch, profile, apps, managed):
    import subprocess
    import yaml
    from parslbox.api import ParslBox, ValidationError
    from parslbox.utils.config_generator import ConfigGenerator

    path = tmp_path / 'config.yaml'
    config = yaml.safe_load(ConfigGenerator([profile], ['python', 'lammps', 'orca']).generate())
    config[profile]['pbx_python_env_setup'] = 'module load python'
    config['lammps'][profile]['mpi'] = {'backend': 'mpich'}
    path.write_text(yaml.safe_dump(config))
    api = ParslBox(db_path=tmp_path / 'jobs.db', config_path=path)
    for app in apps:
        work = tmp_path / app
        work.mkdir()
        (work / 'input.txt').write_text('')
        env = work / 'env.sh'
        env.touch()
        ids, errors, _ = api.add_jobs([str(work)], app=app, config=profile, input_file='input.txt',
                                     env_file=str(env), ranks_per_node=1, node_occupancy=1.0)
        assert len(ids) == 1 and not errors
    calls = []

    def submit(argv, **kwargs):
        assert argv == ['sbatch', 'submit.sh']
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, 'Submitted batch job 7\n', '')

    monkeypatch.setattr(subprocess, 'run', submit)
    args = dict(config=profile, job_name='test', queue='q', select='2', walltime=20,
                project='acct', rundir=tmp_path / 'run', apps=apps)
    if managed == 'reject':
        with pytest.raises(ValidationError, match='cannot mix native srun'):
            api.sbatch(**args)
        assert not calls
    else:
        assert api.sbatch(**args)['success']
        assert len(calls) == 1
        script = (args['rundir'] / 'submit.sh').read_text()
        assert '--slurm-step-settings' not in script


@pytest.mark.parametrize('profile,distributed', WORKER_PROFILES + [('kestrel-gpu', False), ('bridges2-h100', False)])
def test_runtime_uses_srun_with_unchanged_config(tmp_path, monkeypatch, profile, distributed):
    from parsl.launchers import SimpleLauncher, SrunLauncher
    from parslbox.commands import run
    from parslbox.resource_manager import slurm_steps
    from typer import Exit

    config = {profile: {'mpi': {'backend': 'srun'}}}
    system = get_system_config(profile)
    jobs = [dict(job(1, gpus=system.GPUS_PER_NODE, ranks=4), app='python', status='Ready')]
    grant = SlurmGrant('7', tuple(HostGrant(host, system.CORES_PER_NODE, system.GPUS_PER_NODE, 32768)
                                  for host in ('n1', 'n2')))
    monkeypatch.setattr(run, 'setup_logging', lambda **_: None)
    monkeypatch.setattr(run, 'load_full_config', lambda: config)
    monkeypatch.setattr(run.database, 'get_jobs', lambda _db, status: jobs if status == 'Ready' else [])
    monkeypatch.setattr(slurm_steps, 'read_grant', lambda: grant)

    def load(config):
        assert isinstance(config.executors[0].provider.launcher, SrunLauncher if distributed else SimpleLauncher)
        assert config.executors[0].provider.nodes_per_block == (2 if distributed else 1)
        assert (tmp_path / 'slurm_grant.json').is_file()
        raise ValueError('stop after selecting the executor')

    monkeypatch.setattr(run.parsl, 'load', load)
    with pytest.raises(Exit):
        run._run_engine(profile, tmp_path, 20 * 60)


@pytest.mark.parametrize('mode', ['static', 'dynamic', 'dynamic-late-app'])
def test_slurm_app_load_failure_only_fails_owned_jobs(tmp_path, monkeypatch, mode):
    from parslbox.api import ParslBox
    from parslbox.apps import app_registry
    from parslbox.commands import run
    from parslbox.commands.helpers import schedule_helpers
    from parslbox.resource_manager import slurm_steps

    profile = 'kestrel-gpu'
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(f'{profile}: {{mpi: {{backend: srun}}}}\n')
    api = ParslBox(db_path=tmp_path / 'jobs.db', config_path=config_path)
    env = tmp_path / 'env.sh'
    env.touch()

    def add(name, app, **kwargs):
        path = tmp_path / name
        path.mkdir()
        (path / 'input.txt').touch()
        ids, errors, _ = api.add_jobs([str(path)], app=app, config=profile, input_file='input.txt',
                                     env_file=str(env), ranks_per_node=1, node_occupancy=0.25, **kwargs)
        assert len(ids) == 1 and not errors
        return ids[0]

    healthy = add('healthy', 'python')

    def add_broken_app_jobs():
        ready = add('broken-ready', 'lammps')
        restart = add('broken-restart', 'lammps', status='Restart')
        competing = add('other-batch', 'lammps')
        child = add('dependent', 'python', parents=[ready])
        return ready, restart, competing, child

    bad_jobs = add_broken_app_jobs() if mode != 'dynamic-late-app' else None
    original_get_app = app_registry.get_app_instance

    def load_app(name):
        if name == 'lammps':
            _, _, competing, _ = bad_jobs
            run.database.claim_jobs(api.db_path, [competing], [], 'other-batch')
            raise RuntimeError('broken app constructor')
        return original_get_app(name)

    def load_parsl(_):
        nonlocal bad_jobs
        if mode == 'dynamic-late-app':
            bad_jobs = add_broken_app_jobs()

    dispatched, cleanup = [], []

    def dispatch(row, ctx, _):
        dispatched.append(row['job_id'])
        ctx.status_buffer.add_status_update(row['job_id'], status='Done')
        return 'dispatched'

    monkeypatch.setenv('SLURM_JOB_ID', '7')
    monkeypatch.setattr(run.path_utils, 'DB_FILE', api.db_path)
    monkeypatch.setattr(run.path_utils, 'PBX_CONFIG_FILE', config_path)
    monkeypatch.setattr(run, 'setup_logging', lambda **_: None)
    monkeypatch.setattr(run, 'signal', SimpleNamespace(SIGTERM=15, SIGINT=2, SIGALRM=14, signal=lambda *_: None))
    monkeypatch.setattr(run, 'atexit', SimpleNamespace(register=lambda _: None))
    monkeypatch.setattr(run.parsl, 'load', load_parsl)
    monkeypatch.setattr(run.parsl, 'dfk', lambda: SimpleNamespace(cleanup=lambda: cleanup.append(True)))
    monkeypatch.setattr(slurm_steps, 'read_grant', lambda: SlurmGrant('7', (HostGrant('n1', 128, 4, 16384),)))
    monkeypatch.setattr(app_registry, 'get_app_instance', load_app)
    monkeypatch.setattr(schedule_helpers, '_try_dispatch', dispatch)

    run._run_engine(profile, tmp_path / 'run', 20 * 60, dynamic=mode != 'static')

    ready, restart, competing, child = bad_jobs
    assert dispatched == [healthy]
    assert cleanup == [True]
    assert api.get_job(healthy)['status'] == 'Done'
    for job_id in (ready, restart):
        assert api.get_job(job_id)['status'] == 'Failed'
        assert api.get_job(job_id)['sched_job_id'] == '7'
    assert api.get_job(child)['status'] == 'Ready'
    other = api.get_job(competing)
    assert (other['status'], other['sched_job_id']) == ('Submitted', 'other-batch')


@pytest.mark.parametrize('managed,backend', [(True, 'mpich'), (False, 'srun')])
def test_dynamic_jobs_for_another_engine_remain_queued(monkeypatch, tmp_path, managed, backend):
    from parslbox.commands.helpers import schedule_helpers as sh
    from parslbox.system_configs.loader import get_system_config

    profile = 'kestrel-gpu'
    row = dict(job(7, gpus=1), app='python', status='Ready')
    ctx = sh.SchedulerContext(db_path=tmp_path / 'jobs.db', scheduler='SLURM', owner='1', config_name=profile,
                              resource_manager=SimpleNamespace(free_node_capacity=lambda: 1,
                                                               grant=SimpleNamespace(hosts=['n1'])),
                              job_tracker=None, status_buffer=None, system_config=get_system_config(profile),
                              app_instances={}, app_configs={}, mpi_configs={}, restarting_job_ids=set(),
                              fut_to_item={}, shutdown_at=None, slurm_steps=managed,
                              full_yaml_config={'python': {profile: {'mpi': {'backend': backend}}}})
    monkeypatch.setattr(sh.database, 'get_runnable_jobs', lambda *a, **kw: [row])
    monkeypatch.setattr('parslbox.utils.pbx_config_utils.load_app_config', lambda **kwargs: {})
    monkeypatch.setattr(sh, '_fail_job', lambda *a: pytest.fail('wrong-engine job must remain queued'))
    assert sh.dispatch_dynamic(ctx, None, None) == 0
    assert ctx.deferred_launcher_apps == {'python'}
    assert not ctx.app_instances


@pytest.mark.parametrize('profile', [name for name in get_available_systems()
                                     if get_system_config(name).SCHEDULER == 'SLURM'])
def test_every_slurm_profile_previews_exact_steps_without_engine_settings(tmp_path, profile):
    from parslbox.commands.helpers.resource_req import build_command_lines

    path = tmp_path / 'config.yaml'
    path.write_text(f'{profile}: {{mpi: {{backend: srun}}}}\n')
    for gpus in range(1 + min(1, get_system_config(profile).GPUS_PER_NODE)):
        row = build_command_lines([dict(job(1, gpus=gpus), app='python')], profile, path)['jobs'][0]
        assert row['error'] is None
        flags = shlex.split(row['command'])
        assert '--exact' in flags and '--overlap' not in flags
        assert ('--gpus-per-task=1' if gpus else '--gres=none') in flags


def test_old_mode_key_cannot_select_a_second_srun_engine(tmp_path):
    from parslbox.commands.helpers.resource_req import build_command_lines

    path = tmp_path / 'config.yaml'
    path.write_text('kestrel-cpu: {mpi: {backend: srun}, slurm_steps: {mode: legacy}}\n')
    row = build_command_lines([dict(job(1), app='python')], 'kestrel-cpu', path)['jobs'][0]
    assert row['error'] is None and '--exact' in shlex.split(row['command'])


def test_mpi_only_builder_does_not_implement_srun():
    from parslbox.resource_manager.mpi_command_builder import MPICommandBuilder, build_single_rank_launcher

    with pytest.raises(ValueError, match='require a Slurm step plan'):
        MPICommandBuilder(MPI, SYSTEM)
    assignment = SimpleNamespace(hostnames=['n1'], job_id=1)
    with pytest.raises(ValueError, match='Unsupported MPI backend'):
        build_single_rank_launcher(MPI, assignment)


def test_orca_preview_does_not_build_an_external_launcher(tmp_path):
    from parslbox.commands.helpers.resource_req import build_command_lines

    path = tmp_path / 'config.yaml'
    path.write_text('kestrel-cpu: {mpi: {backend: srun}}\n')
    row = build_command_lines([dict(job(1), app='orca')], 'kestrel-cpu', path)['jobs'][0]
    assert row['error'] is None and 'no external launcher' in row['command']


@pytest.mark.parametrize('profile,distributed', WORKER_PROFILES)
def test_profile_config_preserves_placement_independent_of_app_backend(tmp_path, monkeypatch, profile, distributed):
    from parsl.launchers import SimpleLauncher, SrunLauncher
    from parslbox.system_configs.loader import load_config

    monkeypatch.setenv('SLURM_JOB_NUM_NODES', '3')
    config, scheduler = load_config(profile, tmp_path, retries=0, max_workers=4)
    provider = config.executors[0].provider
    assert scheduler == 'SLURM'
    assert isinstance(provider.launcher, SrunLauncher if distributed else SimpleLauncher)
    assert provider.nodes_per_block == (3 if distributed else 1)
    assert config.executors[0].max_workers_per_node == (2 if distributed else 4)
    if distributed:
        line = next(line for line in provider.launcher('echo worker', 1, 3).splitlines()
                    if line.startswith('srun '))
        assert {'--overlap', '--gres=none', '--mpi=none'} <= set(line.split())


def test_retired_perlmutter_gpu_srun_name_is_not_registered():
    assert 'perlmutter-gpu-srun' not in get_available_systems()
