"""Native Slurm step planning. The ledger never assigns Linux CPU or GPU IDs."""

import json
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path


MODE = 'managed-v1'
# srun reads these from the batch shell as defaults. Retain allocation identity,
# site MPI selection, and the user's application environment.
_STEP_DEFAULTS = '''SLURM_OVERLAP SLURM_EXCLUSIVE SLURM_EXACT SLURM_NTASKS SLURM_EXTERNAL_LAUNCHER
SLURM_CORE_SPEC SLURM_THREAD_SPEC SLURM_NCORES_PER_SOCKET SLURM_NSOCKETS_PER_NODE
SLURM_SRUN_MULTI SLURM_WORKING_DIR SLURM_REMOTE_CWD
SLURM_NPROCS SLURM_NNODES SLURM_NTASKS_PER_NODE SLURM_NTASKS_PER_CORE
SLURM_NTASKS_PER_SOCKET SLURM_NTASKS_PER_GPU SLURM_NTASKS_PER_TRES SLURM_OVERCOMMIT SLURM_CPUS_PER_TASK SLURM_CPUS_PER_GPU SLURM_CPU_BIND
SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE SLURM_THREADS_PER_CORE
SLURM_HINT SLURM_DISTRIBUTION SLURM_HOSTFILE SLURM_NODELIST SLURM_GRES SLURM_GRES_FLAGS SLURM_STEP_GRES
SLURM_GPUS SLURM_GPUS_PER_TASK SLURM_GPUS_PER_NODE SLURM_GPUS_PER_SOCKET
SLURM_GPU_BIND SLURM_TRES_BIND SLURM_TRES_PER_TASK SLURM_TRES_PER_NODE SLURM_TRES_PER_SOCKET
SLURM_MEM_BIND SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
SRUN_CPUS_PER_TASK SRUN_OVERLAP SRUN_EXCLUSIVE SRUN_EXPORT_ENV'''.split()
_GPU_ENV = ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
            'ZE_AFFINITY_MASK', 'GPU_DEVICE_ORDINAL', 'ONEAPI_DEVICE_SELECTOR')
_NAME = r'[A-Za-z0-9_.-]+'
_OUTER_STEP_STATE = '''SLURM_STEP_ID SLURM_STEPID SLURM_STEP_NODELIST SLURM_STEP_NUM_NODES
SLURM_STEP_NUM_TASKS SLURM_STEP_TASKS_PER_NODE SLURM_STEP_GPUS SLURM_PROCID SLURM_LOCALID
SLURM_NODEID SLURM_GTIDS SLURM_MPI_TYPE SLINGSHOT_SVC_IDS SLINGSHOT_VNIS SLINGSHOT_DEVICES
SLINGSHOT_TCS PMI_RANK PMI_SIZE PMI_FD PMI_PORT PMIX_RANK PMIX_NAMESPACE'''.split()


def managed_worker_config(system, settings, grant, njobs, run_dir, retries):
    from parsl.config import Config
    from parsl.executors import HighThroughputExecutor
    from parsl.launchers import SimpleLauncher, SrunLauncher
    from parsl.providers import LocalProvider

    distributed = getattr(system, 'MANAGED_SLURM_DISTRIBUTED_WORKERS', False)
    nodes = len(grant.hosts) if distributed else 1
    if distributed:
        # Only the outer manager step overlaps. Slurm does not debit an overlap
        # step from the CPU/RAM available to exact application steps.
        launcher = SrunLauncher(overrides='--overlap --exact --ntasks-per-node=1 --cpus-per-task=1 '
                                           '--cpu-bind=none --gres=none --mem=0 --mpi=none --export=ALL '
                                           '--kill-on-bad-exit=1 --job-name=pbx-workers')
        # Parsl's launcher itself reads the allocation-wide SLURM_JOB_NUM_NODES.
        worker_init = 'unset ' + ' '.join([*_STEP_DEFAULTS, *_GPU_ENV])
        worker_cap = min(settings.worker_limit, (njobs + nodes - 1) // nodes, min(h.cpus for h in grant.hosts))
    else:
        launcher = SimpleLauncher()
        worker_init = ''
        worker_cap = min(njobs, settings.worker_limit, sum(h.cpus for h in grant.hosts))
    return Config(executors=[HighThroughputExecutor(
        label='htex_slurm_managed', max_workers_per_node=worker_cap,
        cores_per_worker=0.01, prefetch_capacity=0,
        provider=LocalProvider(init_blocks=1, max_blocks=1, nodes_per_block=nodes,
                               launcher=launcher, worker_init=worker_init),
    )], run_dir=str(run_dir), retries=retries)


@dataclass(frozen=True)
class StepSettings:
    mode: str = MODE
    runner_memory_mib: int = 2048
    step_memory_mib: int | None = None
    cpu_bind: str = 'threads'
    worker_limit: int = 8

    def __post_init__(self):
        if self.mode != MODE:
            raise ValueError(f'Unknown Slurm step mode: {self.mode!r}')
        if type(self.runner_memory_mib) is not int or self.runner_memory_mib < 0:
            raise ValueError('runner_memory_mib must be a non-negative integer')
        if self.step_memory_mib is not None and (type(self.step_memory_mib) is not int or self.step_memory_mib < 1):
            raise ValueError('step_memory_mib must be a positive integer')
        if type(self.worker_limit) is not int or self.worker_limit < 1:
            raise ValueError('worker_limit must be a positive integer')
        if self.cpu_bind not in ('cores', 'threads'):
            raise ValueError('managed Slurm cpu_bind must be cores or threads')

    @classmethod
    def from_config(cls, system):
        data = system.get('slurm_steps')
        if data is None or data == {'mode': 'legacy'}:
            return None
        if not isinstance(data, dict) or 'mode' not in data:
            raise ValueError('slurm_steps must have mode: managed-v1 or mode: legacy')
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f'Invalid slurm_steps settings: {exc}') from exc

    @classmethod
    def deserialize(cls, value):
        settings = cls.from_config({'slurm_steps': json.loads(value)})
        if settings is None:
            raise ValueError('Expected pinned managed Slurm settings')
        return settings

    def serialize(self):
        return json.dumps(asdict(self), separators=(',', ':'))


LEGACY = 'legacy'


def select_step_settings(system, config, mpi_configs):
    """Choose one application engine for the selected Slurm batch or preview."""
    if system.SCHEDULER != 'SLURM':
        return None
    profile = config.get(system.SYSTEM_NAME, {})
    settings = StepSettings.from_config(profile)
    automatic = 'slurm_steps' not in profile and getattr(system, 'MANAGED_SLURM_DEFAULT', False)
    if not settings and not automatic:
        return None
    native = {app for app, mpi in mpi_configs.items() if native_slurm_app(app, mpi)}
    other = set(mpi_configs) - native
    if other and (settings or native):
        names = ', '.join(sorted(other))
        raise ValueError(f'Managed Slurm cannot mix native srun with other launchers or ORCA ({names}). '
                         'Submit or preview the apps separately using the app filter.')
    return settings or (StepSettings() if native else None)


def native_slurm_app(app, mpi):
    return mpi.backend.value == 'srun' and app != 'orca'


@dataclass(frozen=True)
class HostGrant:
    host: str
    cpus: int
    gpus: int
    memory_mib: int
    runner_memory_mib: int = 0
    job_cgroup_memory_mib: int | None = None

    @property
    def usable_mib(self):
        limit = self.memory_mib
        if self.job_cgroup_memory_mib is not None:
            limit = min(limit, self.job_cgroup_memory_mib)
        return max(0, limit - self.runner_memory_mib)


@dataclass(frozen=True)
class SlurmGrant:
    job_id: str
    hosts: tuple[HostGrant, ...]
    gpu_type: str = ''


def query_slurm(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=10).stdout


def _detail_fields(text):
    return dict(re.findall(r'(?:^|\s)([\w/:]+)=([^\s]*)', text))


def _cpu_counts(value):
    cpus = []
    for group in value.split(','):
        match = re.fullmatch(r'(\d+)(?:\(x(\d+)\))?', group)
        if not match or not int(match[1]) or not int(match[2] or 1):
            raise ValueError(f'Invalid SLURM_JOB_CPUS_PER_NODE: {value!r}')
        cpus.extend([int(match[1])] * int(match[2] or 1))
    return cpus


def _gpu_count(gres):
    # IDX lists can themselves contain commas. Count GRES, never infer IDs.
    values = re.sub(r'\([^)]*\)', '', gres).split(',')
    count = 0
    for item in values:
        if item == 'gpu' or item.startswith('gpu:'):
            match = re.fullmatch(r'gpu(?::(?:[\w.-]+:)?(\d+))?', item)
            if not match:
                raise ValueError(f'Unrecognized Slurm GPU allocation: {item!r}')
            count += int(match[1] or 1)
    return count


def _job_memory_limit(job_id):
    """Return a local cgroup-v2 job cap, never an outer step/task cap."""
    try:
        relative = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                        if line.startswith('0::'))
        path = Path('/sys/fs/cgroup') / relative.lstrip('/')
        job = next(parent for parent in (path, *path.parents) if parent.name == f'job_{job_id}')
        value = (job / 'memory.max').read_text().strip()
        return None if value == 'max' else int(value) // (1 << 20)
    except (OSError, StopIteration, ValueError):
        return None


def read_grant(settings, env=None, query=query_slurm):
    """Read a live allocation, refusing to substitute installed resources."""
    env = os.environ if env is None else env
    try:
        job_id = env['SLURM_JOB_ID']
        if not re.fullmatch(r'\d+', job_id):
            raise ValueError('expected a plain Slurm job ID')
        if env.get('SLURM_STEP_ID') not in (None, '', 'batch'):
            raise ValueError('run managed Slurm from the batch shell, not an outer srun step')
        names = query('scontrol', 'show', 'hostnames', env['SLURM_JOB_NODELIST']).split()
        counts = _cpu_counts(env['SLURM_JOB_CPUS_PER_NODE'])
        if (not names or any(not re.fullmatch(_NAME, n) for n in names)
                or len(set(names)) != len(names) or len(names) != len(counts)):
            raise ValueError('Slurm hostname and CPU-count lists disagree')
        details = query('scontrol', '-d', 'show', 'job', job_id)
        fields = _detail_fields(details)
        batch_host = fields.get('BatchHost')
        if batch_host not in names:
            raise ValueError('could not identify the batch host')
        requested = fields.get('ReqTRES', '')
        types = re.findall(r'(?:^|,)gres/gpu:([\w.-]+)=\d+', requested)
        if len(set(types)) > 1:
            raise ValueError('multiple requested GPU types are not supported in one managed batch')
        per_host = {}
        for line in details.splitlines():
            node = _detail_fields(line)
            if 'Nodes' not in node or 'CPU_IDs' not in node:
                continue
            memory = int(node['Mem'])
            if memory < 1 or ('GRES' not in node and 'GRES_IDX' not in node):
                raise ValueError('Slurm did not report per-node memory and GPU grants')
            if node.get('GRES_IDX') and 'GRES' not in node:
                raise ValueError('Cannot establish GPU count from this Slurm GRES detail format')
            gpu_count = _gpu_count(node.get('GRES', ''))
            group = node['Nodes']
            hosts = [group] if group in names else query('scontrol', 'show', 'hostnames', group).split()
            for host in hosts:
                if host in per_host:
                    raise ValueError(f'duplicate allocation details for {host}')
                per_host[host] = memory, gpu_count
        if set(names) != set(per_host):
            raise ValueError('Slurm did not report grants for exactly the allocated hosts')
        cap = _job_memory_limit(job_id)
        grants = tuple(HostGrant(host, cpus, per_host[host][1], per_host[host][0],
                                 settings.runner_memory_mib if host == batch_host else 0,
                                 cap if host == batch_host else None)
                       for host, cpus in zip(names, counts, strict=True))
        return SlurmGrant(job_id, grants, types[0] if types else '')
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f'Cannot establish the managed Slurm batch grant: {exc}') from exc


@dataclass(frozen=True)
class StepShape:
    nodes: int
    ranks: int
    cpus_per_rank: int
    gpus_per_node: int
    full_node: bool

    @property
    def cpus(self):
        return self.ranks * self.cpus_per_rank

    @property
    def gpus_per_rank(self):
        return max(1, self.gpus_per_node // self.ranks) if self.gpus_per_node else 0

    @classmethod
    def from_job(cls, spec, system):
        capacity = system.CORES_PER_NODE - len(getattr(system, 'EXCLUDE_CORES', None) or [])
        gpu_capacity = system.GPUS_PER_NODE
        gpu, remainder = divmod(spec.ngpus, spec.num_nodes)
        if remainder or gpu > gpu_capacity or (gpu and spec.num_nodes > 1 and gpu != gpu_capacity):
            raise ValueError('Managed Slurm requires whole-node GPU counts for multi-node jobs')
        if gpu and spec.ranks_per_node % gpu and gpu % spec.ranks_per_node:
            raise ValueError('Managed Slurm requires a uniform rank/GPU ratio on each node')
        budget = gpu * max(1, capacity // gpu_capacity) if gpu else int(capacity * spec.node_occupancy)
        if budget < spec.ranks_per_node:
            raise ValueError(f'{spec.ranks_per_node} ranks exceed the job CPU budget ({budget}); '
                             'managed Slurm does not oversubscribe CPUs')
        full = spec.num_nodes > 1 or (gpu == gpu_capacity if gpu else spec.node_occupancy == 1)
        return cls(spec.num_nodes, spec.ranks_per_node, budget // spec.ranks_per_node, gpu, full)

    def memory(self, grant, override=None):
        if override is not None:
            return override
        share = Fraction(self.cpus, grant.cpus)
        if self.gpus_per_node:
            share = max(share, Fraction(self.gpus_per_node, grant.gpus))
        # Round down so two complementary fractional requests do not exceed RAM.
        return max(1, int(share * grant.usable_mib))


@dataclass(frozen=True)
class StepPlan:
    shape: StepShape
    hosts: tuple[str, ...]
    memory_mib: int | None
    name: str
    gpu_type: str = ''

    def get_env_vars(self, **kwargs):
        return {}  # Visibility is set by Slurm and the native step.

    def get_total_gpus(self):
        return self.shape.nodes * self.shape.gpus_per_node

    def get_summary(self):
        return (f'{", ".join(self.hosts)}: {self.shape.cpus} CPUs, '
                f'{self.shape.gpus_per_node} GPUs, {self.memory_mib} MiB per host')

    def command(self, settings, mpi, job_options='', *, hook=False, from_worker_step=False):
        """Render the same request for previews and runtime (without guessing live RAM)."""
        if mpi.backend.value != 'srun' or mpi.use_gpu_wrapper or mpi.disable:
            raise ValueError('Managed Slurm requires native srun, without MPI wrappers or disable rules')
        command = mpi.get_mpi_command()
        if not re.fullmatch(r'[/A-Za-z0-9_.-]+', command) or Path(command).name != 'srun':
            raise ValueError('Managed Slurm requires a single srun executable')
        options = _site_options(shlex.split(' '.join([*mpi.add, job_options or ''])))
        unset = (*_STEP_DEFAULTS, *_GPU_ENV, *(_OUTER_STEP_STATE if from_worker_step else ()))
        args = ['env', *(item for key in unset for item in ('-u', key)),
                command, '--exact', '--immediate=30', '--export=ALL', '--job-name=' + (self.name + '-hook' if hook else self.name),
                f'--nodes={1 if hook else self.shape.nodes}', '--nodelist=' + ','.join(self.hosts[:1] if hook else self.hosts),
                f'--ntasks={1 if hook else self.shape.ranks * self.shape.nodes}',
                f'--ntasks-per-node={1 if hook else self.shape.ranks}',
                f'--cpus-per-task={1 if hook else self.shape.cpus_per_rank}', f'--cpu-bind={settings.cpu_bind}',
                f'--mem={self.memory_mib if self.memory_mib is not None else "<grant-dependent>"}']
        if hook or not self.shape.gpus_per_node:
            args.append('--gres=none')
            # Hide even inherited batch devices when task/cgroup is not active.
            args.extend(['--mpi=none'] if hook else options)
            args.extend(['env', 'CUDA_VISIBLE_DEVICES=', 'ROCR_VISIBLE_DEVICES=', 'HIP_VISIBLE_DEVICES=',
                         'ZE_AFFINITY_MASK=-1', 'GPU_DEVICE_ORDINAL='])
        else:
            prefix = f'{self.gpu_type}:' if self.gpu_type else ''
            if self.shape.ranks > self.shape.gpus_per_node:
                args.extend([f'--gpus-per-node={prefix}{self.shape.gpus_per_node}',
                             f'--gpu-bind=single:{self.shape.ranks // self.shape.gpus_per_node}'])
            else:
                args.append(f'--gpus-per-task={prefix}{self.shape.gpus_per_rank}')
            args.extend(options)
        return shlex.join(args)


def _site_options(options):
    result = []
    while options:
        flag, *options = options
        if flag == '--mpi' and options:
            flag = '--mpi=' + options.pop(0)
        if not re.fullmatch(r'--mpi=' + _NAME, flag) or result:
            raise ValueError(f'Managed Slurm accepts only one --mpi option; unsupported: {flag}')
        result.append(flag)
    return result
