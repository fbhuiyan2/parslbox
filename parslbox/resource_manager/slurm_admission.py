"""Per-host admission for managed Slurm steps; Slurm owns physical placement."""

import logging
import time
from collections import defaultdict

from .exceptions import InsufficientResources
from .models import create_job_resource_spec
from .slurm_steps import StepPlan, StepShape, query_slurm

logger = logging.getLogger(__name__)


class SlurmAdmission:
    def __init__(self, grant, settings, system, job_tracker, *, query=query_slurm):
        self.grant = grant
        self.settings = settings
        self.system = system
        self.job_tracker = job_tracker
        self.query = query
        self.plans = {}
        self.retiring = set()
        self._backlogged_jobs_set = set()
        self._reported = set()
        self._next_check = 0.0

    def add_to_backlog(self, job_id):
        self._backlogged_jobs_set.add(job_id)

    def get_dependency_ready_jobs_from_backlog(self):
        return self.job_tracker.get_dependency_ready_jobs(list(self._backlogged_jobs_set))

    def _usage(self, host):
        plans = [plan for plan in self.plans.values() if host in plan.hosts]
        return (sum(p.shape.cpus for p in plans), sum(p.shape.gpus_per_node for p in plans),
                sum(p.memory_mib for p in plans), any(p.shape.full_node for p in plans))

    def _plan(self, job, override, *, idle=False):
        spec = create_job_resource_spec(job)
        shape = StepShape.from_job(spec, self.system)
        candidates = []
        for grant in self.grant.hosts:
            cpus, gpus, mem, locked = (0, 0, 0, False) if idle else self._usage(grant.host)
            if locked or (shape.full_node and cpus):
                continue
            if shape.cpus > grant.cpus - cpus or shape.gpus_per_node > grant.gpus - gpus:
                continue
            available = grant.usable_mib - mem
            required = shape.memory(grant, override)
            if required <= available:
                candidates.append((grant.host, required))
        if len(candidates) >= shape.nodes:
            # Multi-node jobs own each selected host against other PBX steps.
            # Slurm accepts one --mem per node: use the smallest default of
            # those hosts, or honor the exact override on all of them.
            selected = candidates[:shape.nodes]
            return StepPlan(shape, tuple(host for host, _ in selected),
                            min(amount for _, amount in selected),
                            f'pbx-{self.grant.job_id}-{spec.job_id}', self.grant.gpu_type)
        return None

    def _availability(self, job, override):
        job_id = job['job_id']
        if override is not None and (type(override) is not int or override < 1):
            raise ValueError('slurm_step_memory_mib must be a positive integer')
        override = self.settings.step_memory_mib if override is None else override
        plan = self._plan(job, override)
        if plan is None:
            if job_id not in self._reported and self._plan(job, override, idle=True) is None:
                shape = StepShape.from_job(create_job_resource_spec(job), self.system)
                logger.warning('Job %s cannot fit even an idle Slurm grant: needs %s hosts, %s CPUs, '
                               '%s GPUs per host and %s RAM; grants (host/CPU/GPU/usable MiB): %s',
                               job_id, shape.nodes, shape.cpus, shape.gpus_per_node,
                               f'{override} MiB' if override is not None else 'proportional',
                               [(g.host, g.cpus, g.gpus, g.usable_mib) for g in self.grant.hosts])
                self._reported.add(job_id)
        return plan

    def consider(self, job, override):
        try:
            return self._availability(job, override) is not None
        except ValueError:
            return True  # Dispatch surfaces the invalid job via the normal Failed path.

    def assign_resources(self, job, override=None):
        job_id = job['job_id']
        if job_id in self.plans:
            raise ValueError(f'Job {job_id} already has a step reservation')
        plan = self._availability(job, override)
        if plan is None:
            raise InsufficientResources('No matching Slurm CPU/GPU/RAM capacity is currently free')
        self.plans[job_id] = plan
        logger.info('Job %s: reserved Slurm step %s (%s)', job_id, plan.name, plan.get_summary())
        return plan

    def get_job_assignment(self, job_id):
        return self.plans.get(job_id)

    def free_resources_with_health_check(self, job_id, job_succeeded=True, error_message=None):
        # App/launcher exit status is not node health evidence. Do not reuse a
        # reservation until the controller no longer reports its named steps.
        if job_id in self.plans:
            self.retiring.add(job_id)
            self.reconcile()

    def reconcile(self):
        now = time.monotonic()
        if not self.retiring or now < self._next_check:
            return
        self._next_check = now + 1
        try:
            active = self.query('squeue', '--steps', f'--jobs={self.grant.job_id}', '--noheader', '--format=%j')
        except Exception as exc:
            logger.warning('Could not verify managed Slurm step cleanup; keeping reservations: %s', exc)
            return
        names = set(active.split())
        for job_id in list(self.retiring):
            name = self.plans[job_id].name
            if name not in names and f'{name}-hook' not in names:
                self.retiring.remove(job_id)
                del self.plans[job_id]

    def free_node_capacity(self):
        self.reconcile()
        # A CPU is needed even for GPU-only application work.
        return sum((not locked and cpus < g.cpus and mem < g.usable_mib)
                   for g in self.grant.hosts for cpus, _, mem, locked in [self._usage(g.host)])

    def get_resource_status(self):
        return {'available_nodes': self.free_node_capacity(),
                'available_gpus': sum(g.gpus - self._usage(g.host)[1] for g in self.grant.hosts),
                'backlogged_jobs': len(self._backlogged_jobs_set)}

    def attempt_node_recovery(self):
        return []
