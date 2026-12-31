from types import SimpleNamespace
import shlex

import pytest

from parslbox.resource_manager.exceptions import InsufficientResources
from parslbox.resource_manager.mpi_config import MPIBackend, MPIConfig
from parslbox.resource_manager.slurm_admission import SlurmAdmission
from parslbox.resource_manager.slurm_steps import HostGrant, SlurmGrant, StepPlan, StepSettings, StepShape, read_grant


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
    grant = read_grant(StepSettings(), ENV, make_query(DETAILS))
    assert grant == SlurmGrant('381', (HostGrant('n1', 64, 2, 16384, 2048),
                                       HostGrant('n2', 64, 2, 16384), HostGrant('n3', 32, 1, 6144)), 'h100')


@pytest.mark.parametrize('details', [DETAILS.replace('Mem=6144', 'Mem=0'),
                                     DETAILS.replace('GRES=gpu:h100:1(IDX:3)', 'Unknown=1'),
                                     DETAILS.replace('Nodes=n3', 'Nodes=n2')])
def test_does_not_guess_on_missing_grant(details):
    with pytest.raises(ValueError, match='Cannot establish'):
        read_grant(StepSettings(), ENV, make_query(details))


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
    argv = shlex.split(plan.command(StepSettings(), MPI, '--mpi pmi2'))
    step = argv[argv.index('srun') + 1:]
    assert set(['--exact', '--mpi=pmi2', '--mem=8192', '--cpu-bind=threads', *flags]) <= set(step)
    assert '--overlap' not in step
    assert all('mask_cpu' not in token and 'map_gpu' not in token for token in step)
    assert 'SLURM_OVERLAP' in argv[:argv.index('srun')]
    with pytest.raises(ValueError, match='unsupported'):
        plan.command(StepSettings(), MPI, '--overlap')
    with pytest.raises(ValueError, match='requires native'):
        plan.command(StepSettings(), MPIConfig(backend=MPIBackend.OPENMPI))


def test_memory_holds_mixed_vector_even_when_cpus_and_gpus_fit():
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 128, 2, 1200),)), StepSettings(), SYSTEM, None)
    gpu = ledger.assign_resources(job(1, gpus=1))
    assert gpu.memory_mib == 600  # 25% CPU, 50% GPU
    assert not ledger.consider(job(2, cpus=96), None)
    with pytest.raises(InsufficientResources):
        ledger.assign_resources(job(2, cpus=96))
    cpu = ledger.assign_resources(job(3, cpus=64))
    assert cpu.memory_mib == 600


def test_keeps_reservation_until_named_step_gone():
    live = ['pbx-1-1\n']
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 32, 1, 4096),)), StepSettings(), SYSTEM, None,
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
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n1', 128, 4, 16384, 2048),
                                            HostGrant('n2', 128, 4, 16384))), StepSettings(), SYSTEM, None)
    shape = job(1, nodes=2, gpus=8, ranks=4)
    assert not ledger.consider(shape, 16384)
    step = ledger.assign_resources(shape)
    assert step.memory_mib == 14336 and step.get_total_gpus() == 8
    assert '--ntasks=8' in step.command(StepSettings(), MPI)
    assert '--nodes=1' in step.command(StepSettings(), MPI, hook=True)


def test_pinned_configuration_roundtrip():
    settings = StepSettings(step_memory_mib=8000, cpu_bind='cores')
    assert StepSettings.deserialize(settings.serialize()) == settings
    assert StepSettings.from_config({}) is None
    assert StepSettings.from_config({'slurm_steps': {'mode': 'legacy'}}) is None
    with pytest.raises(ValueError, match='positive integer'):
        StepSettings(step_memory_mib=True)


def test_preview_marks_unknown_ram_without_synthetic_binding(tmp_path):
    from parslbox.commands.helpers.resource_req import build_command_lines

    config = tmp_path / 'config.yaml'
    config.write_text('kestrel-gpu:\n  slurm_steps:\n    mode: managed-v1\n')
    result = build_command_lines([dict(job(1, gpus=2), app='python')], 'kestrel-gpu', config)
    command = result['jobs'][0]['command']
    assert '--mem=<grant-dependent>' in command
    assert '--gpus-per-task=2' in command
    assert 'mask_cpu:' not in command


def test_managed_cgroup_cap_is_not_applied_to_other_hosts(monkeypatch):
    from parslbox.resource_manager import slurm_steps

    monkeypatch.setattr(slurm_steps, '_job_memory_limit', lambda job: 10000)
    grant = read_grant(StepSettings(), ENV, make_query(DETAILS))
    assert grant.hosts[0].usable_mib == 10000 - 2048
    assert grant.hosts[1].usable_mib == 16384


def test_managed_command_has_no_untrusted_gpu_or_cpu_flag_overrides():
    settings = StepSettings()
    plan = StepPlan(StepShape(1, 1, 16, 0, False), ('n',), 1000, 'pbx-1-1')
    for flags in ('--cpus-per-task=64', '--mem-per-cpu=100', '--mpi=pmi2 --mpi=none'):
        with pytest.raises(ValueError, match='unsupported'):
            plan.command(settings, MPI, flags)
    with pytest.raises(ValueError, match='single srun executable'):
        plan.command(settings, MPIConfig(backend=MPIBackend.SRUN, mpi_cmd='mpiexec'))


def test_static_dispatch_attempts_two_subnode_jobs_on_one_host(monkeypatch):
    from parslbox.commands.helpers import schedule_helpers

    attempted = []
    jobs = [dict(job(i), status='Ready', app='python') for i in (1, 2)]
    ledger = SlurmAdmission(SlurmGrant('1', (HostGrant('n', 64, 2, 16384),)), StepSettings(), SYSTEM,
                            SimpleNamespace(get_dependency_ready_jobs=lambda _: jobs))
    ledger._backlogged_jobs_set.update((1, 2))
    ctx = SimpleNamespace(slurm_steps=StepSettings(), resource_manager=ledger, app_configs={'python': {}},
                          app_instances={'python': object()}, remaining_walltime=lambda: 100)
    monkeypatch.setattr(schedule_helpers, 'should_gate_dispatch', lambda *_: False)

    def dispatch(row, *_):
        ledger.assign_resources(row)
        attempted.append(row['job_id'])
        return 'dispatched'

    monkeypatch.setattr(schedule_helpers, '_try_dispatch', dispatch)
    assert schedule_helpers.dispatch_static(ctx) == 2
    assert attempted == [1, 2]
