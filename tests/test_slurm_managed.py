from types import SimpleNamespace
import shlex

import pytest

from parslbox.resource_manager.exceptions import InsufficientResources
from parslbox.resource_manager.mpi_config import MPIBackend, MPIConfig
from parslbox.resource_manager.resource_manager import ResourceManager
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
    grant = SlurmGrant('1', (HostGrant('n', 128, 4, 8192),), 'h100')
    assignment = ResourceManager(SYSTEM, None, slurm_grant=grant).assign_resources(job(1, gpus=gpus, ranks=ranks), 8192)
    plan = StepPlan.from_assignment(assignment, ranks, grant)
    argv = shlex.split(plan.command(MPI, '--mpi pmi2'))
    step = argv[argv.index('srun') + 1:]
    assert set(['--exact', '--mpi=pmi2', '--mem=8192', '--cpu-bind=threads', *flags]) <= set(step)
    assert '--overlap' not in step
    assert all('mask_cpu' not in token and 'map_gpu' not in token for token in step)
    assert 'SLURM_OVERLAP' in argv[:argv.index('srun')]
    with pytest.raises(ValueError, match='unsupported'):
        plan.command(MPI, '--overlap')
    with pytest.raises(ValueError, match='require native'):
        plan.command(MPIConfig(backend=MPIBackend.OPENMPI))


def test_memory_holds_mixed_vector_even_when_cpus_and_gpus_fit():
    ledger = ResourceManager(SYSTEM, None, slurm_grant=SlurmGrant('1', (HostGrant('n', 128, 2, 1200),)))
    gpu = ledger.assign_resources(job(1, gpus=1))
    assert gpu.memory_mib == 600  # 25% CPU, 50% GPU
    assert not ledger.consider(job(2, cpus=96), None)
    with pytest.raises(InsufficientResources):
        ledger.assign_resources(job(2, cpus=96))
    cpu = ledger.assign_resources(job(3, cpus=64))
    assert cpu.memory_mib == 600


def test_uneven_grants_share_one_inventory_and_release_all_resources():
    grant = read_grant(ENV, make_query(DETAILS))
    rm = ResourceManager(SYSTEM, None, slurm_grant=grant)
    assert [(n.total_cores, n.total_gpus, n.memory_mib) for n in rm.nodes] == [
        (64, 2, 15360), (64, 2, 16384), (32, 1, 6144),
    ]
    first = rm.assign_resources(job(1, gpus=2, ranks=2))
    second = rm.assign_resources(job(2, cpus=64))
    third = rm.assign_resources(job(3, gpus=1))
    assert [a.hostnames for a in (first, second, third)] == [['n1'], ['n2'], ['n3']]
    assert [a.memory_mib for a in (first, second, third)] == [15360, 16384, 6144]
    assert rm.free_node_capacity() == 0
    with pytest.raises(InsufficientResources):
        rm.assign_resources(job(4, cpus=32))
    rm.free_resources(1)
    assert rm.free_node_capacity() == 1
    assert rm.assign_resources(job(4, cpus=32)).hostnames == ['n1']
    assert rm.nodes[0].available_memory_mib == 7680
    assert len(rm.nodes[0].available_gpu_ids) == 2


def test_keeps_reservation_until_named_step_gone(monkeypatch):
    from parslbox.commands.helpers import schedule_helpers as sh
    from parslbox.resource_manager import slurm_steps
    import subprocess

    live = {'pbx-1-1-hook'}
    grant = SlurmGrant('1', (HostGrant('n', 32, 1, 4096),))
    rm = ResourceManager(SYSTEM, None, slurm_grant=grant)
    ctx = SimpleNamespace(slurm_grant=grant, retiring_steps={}, next_step_check=0, resource_manager=rm)
    rm.assign_resources(job(1, gpus=1))

    def query(_):
        return live

    monkeypatch.setattr(slurm_steps, 'live_step_names', query)
    sh._release_assignment(ctx, 1, False, 'step exiting', 'pbx-1-1')
    assert rm.free_node_capacity() == 0
    assert ctx.retiring_steps == {1: 'pbx-1-1'}
    with monkeypatch.context() as scoped:
        def failed_query(_):
            raise subprocess.CalledProcessError(1, ['squeue'])
        scoped.setattr(slurm_steps, 'live_step_names', failed_query)
        ctx.next_step_check = 0
        sh._reconcile_slurm_steps(ctx)
        assert rm.free_node_capacity() == 0
    live.clear()
    ctx.next_step_check = 0
    sh._reconcile_slurm_steps(ctx)
    assert rm.free_node_capacity() == 1
    assert not ctx.retiring_steps
    assert rm.nodes[0].available_memory_mib == 4096


def test_multinode_default_and_exact_override():
    grant = SlurmGrant('1', (HostGrant('n1', 128, 4, 16384, 1024), HostGrant('n2', 128, 4, 16384)))
    rm = ResourceManager(SYSTEM, None, slurm_grant=grant)
    row = job(1, nodes=2, gpus=8, ranks=4)
    assert not rm.consider(row, 16384)
    assignment = rm.assign_resources(row)
    assert assignment.memory_mib == 15360 and assignment.get_total_gpus() == 8
    assert rm.free_node_capacity() == 0
    step = StepPlan.from_assignment(assignment, 4, grant)
    assert '--ntasks=8' in step.command(MPI)
    assert '--mem=15360' in step.command(MPI)
    assert '--nodes=1' in step.command(MPI, hook=True)
    assert '--mem=15360' in step.command(MPI, hook=True)


@pytest.mark.parametrize('override_mib', [None, 4096])
def test_preview_only_renders_explicit_memory_without_synthetic_binding(tmp_path, override_mib):
    from parslbox.commands.helpers.resource_req import build_command_lines

    config = tmp_path / 'config.yaml'
    yaml = 'kestrel-gpu:\n  mpi:\n    backend: srun\n'
    if override_mib is not None:
        yaml += f'python:\n  kestrel-gpu:\n    slurm_step_memory_mib: {override_mib}\n'
    config.write_text(yaml)
    result = build_command_lines([dict(job(1, gpus=2), app='python')], 'kestrel-gpu', config)
    command = result['jobs'][0]['command']
    assert 'grant-dependent' not in command
    if override_mib is None:
        assert '--mem=' not in command
        assert result['notes'] == ['Without an override, step memory is calculated from the actual Slurm allocation.']
    else:
        assert f'--mem={override_mib}' in command
        assert 'notes' not in result
    assert '--gpus-per-task=2' in command
    assert 'mask_cpu:' not in command


def test_managed_cgroup_cap_is_not_applied_to_other_hosts(monkeypatch):
    from parslbox.resource_manager import slurm_steps

    monkeypatch.setattr(slurm_steps, '_job_memory_limit', lambda job: 10000)
    grant = read_grant(ENV, make_query(DETAILS))
    assert grant.hosts[0].usable_mib == 10000 - 1024
    assert grant.hosts[1].usable_mib == 16384


def test_managed_command_has_no_untrusted_gpu_or_cpu_flag_overrides():
    plan = StepPlan(StepShape(1, 1, 16, 0), ('n',), 1000, 'pbx-1-1')
    for flags in ('--cpus-per-task=64', '--mem-per-cpu=100', '--mpi=pmi2 --mpi=none'):
        with pytest.raises(ValueError, match='unsupported'):
            plan.command(MPI, flags)
    with pytest.raises(ValueError, match='single srun executable'):
        plan.command(MPIConfig(backend=MPIBackend.SRUN, mpi_cmd='mpiexec'))


def test_static_dispatch_attempts_two_subnode_jobs_on_one_host(monkeypatch):
    from parslbox.commands.helpers import schedule_helpers

    attempted = []
    jobs = [dict(job(i), status='Ready', app='python') for i in (1, 2)]
    grant = SlurmGrant('1', (HostGrant('n', 64, 2, 16384),))
    tracker = SimpleNamespace(get_dependency_ready_jobs=lambda _: jobs)
    ledger = ResourceManager(SYSTEM, tracker, slurm_grant=grant)
    ledger._backlogged_jobs_set.update((1, 2))
    ctx = SimpleNamespace(slurm_grant=grant, retiring_steps={}, resource_manager=ledger, app_configs={'python': {}},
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
    from parslbox.resource_manager.slurm_steps import slurm_worker_config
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
    config = slurm_worker_config(system, SlurmGrant('1', hosts), 3000, tmp_path, 0)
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


@pytest.mark.parametrize('profile,apps', [
    ('perlmutter-gpu', ['python']),
    ('perlmutter-gpu-simple', ['python']),
    ('perlmutter-gpu-simple', ['lammps']),
    ('perlmutter-gpu', ['orca']),
    ('perlmutter-gpu', ['python', 'lammps', 'orca']),
    ('kestrel-gpu', ['python']),
    ('kestrel-cpu', ['python']),
    ('delta-gpu', ['python', 'lammps', 'orca']),
])
def test_submission_accepts_mixed_launchers_in_one_batch(tmp_path, monkeypatch, profile, apps):
    import subprocess
    import yaml
    from parslbox.api import ParslBox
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
    assert api.sbatch(**args)['success']
    assert len(calls) == 1
    script = (args['rundir'] / 'submit.sh').read_text()
    assert '--slurm-step-settings' not in script
    assert f"--apps {','.join(apps)}" in script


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


@pytest.mark.parametrize('mode', ['static', 'dynamic', 'dynamic-late-app'])
def test_mixed_launchers_share_one_slurm_allocation(tmp_path, monkeypatch, mode):
    from concurrent.futures import Future
    import yaml
    from parslbox.api import ParslBox
    from parslbox.apps.appbase import AppBase
    from parslbox.commands import run
    from parslbox.resource_manager import slurm_steps

    profile = 'kestrel-cpu'
    config_path = tmp_path / 'config.yaml'
    app_file = tmp_path / 'private_mpi.py'
    app_file.write_text('from parslbox.apps.appbase import AppBase\n'
                        'class PrivateMPI(AppBase):\n'
                        '    INPUT_REQUIRED = True\n'
                        '    DFLT_INPUT = "input.txt"\n'
                        '    SELF_LAUNCHES_MPI = True\n'
                        '    def get_command_template(self, **kwargs):\n'
                        '        return "private-mpi --hosts " + kwargs["mpi_commands"]["PBX_HOSTNAMES"]\n')
    config = {profile: {'mpi': {'backend': 'srun'}},
              'lammps': {profile: {'mpi': {'backend': 'openmpi'}}},
              'qe': {profile: {'mpi': {'backend': 'mpich'}}},
              'custom_apps': {'private-mpi': {'module': str(app_file), 'class': 'PrivateMPI'}}}
    config_path.write_text(yaml.safe_dump(config))
    api = ParslBox(db_path=tmp_path / 'jobs.db', config_path=config_path)
    env = tmp_path / 'env.sh'
    env.touch()

    def add(app, name=None, parents=None):
        folder = tmp_path / (name or app)
        folder.mkdir()
        (folder / 'input.txt').touch()
        ids, failures, _ = api.add_jobs([str(folder)], app=app, config=profile, input_file='input.txt',
                                       env_file=str(env), ranks_per_node=1, node_occupancy=0.25, parents=parents)
        assert len(ids) == 1 and not failures
        return ids[0]

    first = add('python')

    def add_other_apps():
        add('lammps')
        add('qe')
        add('private-mpi')
        add('orca', parents=[first])

    if mode != 'dynamic-late-app':
        add_other_apps()

    calls = []
    grant = SlurmGrant('7', (HostGrant('n1', 104, 0, 16384), HostGrant('n2', 52, 0, 8192)))

    def run_app(self, *, assignment, mpi_commands, in_file, **kwargs):
        prefix = mpi_commands.get('PBX_MPI_PREFIX', '')
        cmd = self._render_command(profile, kwargs['app_config'], mpi_commands, in_file, 0,
                                   kwargs['mpi_opts'] or '')
        calls.append((type(self).__name__, assignment, prefix, cmd))
        fut = Future()
        fut.set_result(0)
        return fut

    def load_parsl(_):
        if mode == 'dynamic-late-app':
            add_other_apps()

    monkeypatch.setenv('SLURM_JOB_ID', '7')
    monkeypatch.setenv('PBX_RUN_DELAY', '0')
    monkeypatch.setattr(run.path_utils, 'DB_FILE', api.db_path)
    monkeypatch.setattr(run.path_utils, 'PBX_CONFIG_FILE', config_path)
    monkeypatch.setattr(run, 'setup_logging', lambda **_: None)
    monkeypatch.setattr(run, 'signal', SimpleNamespace(SIGTERM=15, SIGINT=2, SIGALRM=14, signal=lambda *_: None))
    monkeypatch.setattr(run, 'atexit', SimpleNamespace(register=lambda _: None))
    monkeypatch.setattr(run.parsl, 'load', load_parsl)
    monkeypatch.setattr(run.parsl, 'dfk', lambda: SimpleNamespace(cleanup=lambda: None))
    monkeypatch.setattr(slurm_steps, 'read_grant', lambda: grant)
    monkeypatch.setattr(slurm_steps, 'live_step_names', lambda _: set())
    monkeypatch.setattr(AppBase, 'parsl_app', run_app)
    monkeypatch.setattr(AppBase, 'check_success', lambda *a, **kw: 'Done')
    from parslbox.apps.app_registry import APP_FACTORY
    for name in ('orca', 'qe', 'lammps', 'python'):
        monkeypatch.setattr(APP_FACTORY[name], 'check_success', lambda *a, **kw: 'Done')

    run._run_engine(profile, tmp_path / 'run', 1200, dynamic=mode != 'static')

    assert len(calls) == 5
    assert {row['status'] for row in api.list_jobs()} == {'Done'}
    launch = {name: (assignment, prefix, cmd) for name, assignment, prefix, cmd in calls}
    first_wave = [assignment for name, assignment, _, _ in calls if name != 'OrcaApp']
    assert all(item.hostnames == ['n1'] and item.cpu_count(0) == 26 and item.memory_mib == 4096
               for item in first_wave)
    core_sets = [{core for cores in item.cpu_assignments[0].values() for core in cores} for item in first_wave]
    assert len(set.union(*core_sets)) == 104
    assert '--exact' in launch['PythonApp'][1]
    assert '--nodelist=n1' in launch['PythonApp'][1]
    assert launch['LammpsApp'][1].startswith('mpirun ') and '-H n1' in launch['LammpsApp'][1]
    assert launch['QeApp'][1].startswith('mpiexec ') and '-hosts n1' in launch['QeApp'][1]
    assert launch['PrivateMPI'][1:] == ('', 'private-mpi --hosts n1')
    assert launch['OrcaApp'][1] == '' and 'n1 slots=26' in launch['OrcaApp'][2]
    assert calls[-1][0] == 'OrcaApp'  # Cross-app dependency waited for Python.

    from parslbox.commands.helpers.resource_req import build_command_lines
    rows = build_command_lines(api.list_jobs(), profile, config_path)['jobs']
    assert all(row['error'] is None for row in rows)
    commands = {row['app']: row['command'] for row in rows}
    assert '--exact' in commands['python']
    assert commands['lammps'].startswith('mpirun ')
    assert commands['qe'].startswith('mpiexec ')
    assert all('no external launcher' in commands[name] for name in ('orca', 'private-mpi'))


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
