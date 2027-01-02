"""Resource-requirement and command-line analysis, with no printing in it.

The arithmetic used to sit inside `info.py`'s console.print calls, so only
the CLI could reach it: the API had no equivalent and an MCP caller could not
compute it either, because the system constants are not exposed over MCP.
These functions return plain dicts. `info.py` renders them with Rich, and the
API and MCP layers hand them back as data.
"""
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from parslbox.system_configs.loader import get_available_systems, get_system_config
from parslbox.system_configs.local import LOCAL_PROFILE, LocalSystemConfig

SCHEDULABLE_STATUSES = ("Ready", "Restart")


class ResourceAnalysisError(ValueError):
    """The requested analysis cannot be performed for this profile."""


class UnknownSystemError(ResourceAnalysisError):
    """Named system is not one parslbox knows about."""

    def __init__(self, system_name: str):
        self.system_name = system_name
        self.available = get_available_systems()
        super().__init__(
            f"Unknown system '{system_name}'. Available: {', '.join(self.available)}"
        )


def _require_system(system_name: str):
    if system_name not in get_available_systems():
        raise UnknownSystemError(system_name)
    return get_system_config(system_name)


def _gpu_nodes(gpu_jobs: List[dict], gpus_per_node: int) -> tuple:
    """(simultaneous, optimal) node counts for GPU jobs."""
    if gpus_per_node == 0:
        return (0, 0)

    multinode_nodes = sum(j['num_nodes'] for j in gpu_jobs if j['num_nodes'] > 1)
    singlenode_gpus = sum(j['ngpus'] for j in gpu_jobs
                          if j['num_nodes'] == 1 and j['ngpus'] <= gpus_per_node)

    sim = multinode_nodes + math.ceil(singlenode_gpus / gpus_per_node) if singlenode_gpus else multinode_nodes
    opt = multinode_nodes + (singlenode_gpus // gpus_per_node) if singlenode_gpus else multinode_nodes

    if singlenode_gpus % gpus_per_node > 0 and opt == multinode_nodes:
        opt += 1

    return (sim, opt)


def _cpu_nodes(cpu_jobs: List[dict]) -> tuple:
    """(simultaneous, optimal) node counts for CPU jobs.

    Equal by construction: occupancy is already the tightest packing.
    """
    total_occupancy = sum(j['node_occupancy'] for j in cpu_jobs if j['num_nodes'] == 1)
    multinode_nodes = sum(j['num_nodes'] for j in cpu_jobs if j['num_nodes'] > 1)
    nodes = multinode_nodes + math.ceil(total_occupancy)
    return (nodes, nodes)


def _local_requirements(jobs: List[dict], profile: LocalSystemConfig) -> Dict[str, Any]:
    try:
        hardware = profile.hardware
    except (OSError, ValueError) as exc:
        raise ResourceAnalysisError(str(exc)) from exc

    backends = hardware.gpu_backends
    gpu_count = profile.GPUS_PER_NODE if len(backends) <= 1 else None
    skipped: Dict[str, int] = {}
    fits = 0
    incompatible = []
    for job in jobs:
        status = job["status"]
        if status not in SCHEDULABLE_STATUSES:
            skipped[status] = skipped.get(status, 0) + 1
            continue
        reason = None
        if job["num_nodes"] != 1:
            reason = "local supports exactly one node"
        elif job["ngpus"] and gpu_count is None:
            reason = "multiple GPU backends; backend selection is not available yet"
        elif gpu_count is not None and job["ngpus"] > gpu_count:
            reason = f"requests {job['ngpus']} GPUs; {gpu_count} available"
        elif job.get("ranks_per_node", 1) > hardware.logical_cpus:
            reason = f"requests {job['ranks_per_node']} ranks; {hardware.logical_cpus} logical CPUs available"
        if reason:
            incompatible.append({"job_id": job["job_id"], "reason": reason})
        else:
            fits += 1

    return {
        "system": LOCAL_PROFILE,
        "cores_per_node": hardware.logical_cpus,
        "gpus_per_node": gpu_count,
        "schedulable": fits + len(incompatible),
        "skipped": skipped,
        "gpu": None,
        "cpu": None,
        "total": None,
        "local_hardware": hardware.to_dict(),
        "fits": fits,
        "incompatible": incompatible,
    }


def local_requirement_lines(req: Dict[str, Any]) -> list[str]:
    hardware = req["local_hardware"]
    lines = [f"local ({hardware['platform']}, this process): {hardware['logical_cpus']} logical CPUs"]
    for probe in hardware["gpu_probes"]:
        names = ", ".join(device["name"] for device in probe["devices"])
        if names:
            binding = "runtime mask supported" if probe["binding_supported"] else "budget only; no device binding"
            lines.append(f"{probe['backend']}: {len(probe['devices'])} GPU(s) ({names}); {binding}")
        else:
            lines.append(f"{probe['backend']}: {probe['status']}")
    lines.append(f"Fit individually: {req['fits']}/{req['schedulable']} Ready/Restart jobs")
    if req["skipped"]:
        lines.append("Skipped: " + ", ".join(f"{count} {status}" for status, count in req["skipped"].items()))
    lines.extend(f"Job {job['job_id']}: {job['reason']}" for job in req["incompatible"])
    return lines


def compute_requirements(jobs: List[dict], system_name: str) -> Dict[str, Any]:
    """How many nodes of `system_name` these jobs need.

    Only Ready/Restart jobs count; the rest are reported under 'skipped' so a
    caller can say why a total looks small.

    Raises:
        UnknownSystemError: `system_name` is not a configured system.
    """
    sys_config = _require_system(system_name)
    if isinstance(sys_config, LocalSystemConfig):
        return _local_requirements(jobs, sys_config)
    gpus_per_node = sys_config.GPUS_PER_NODE
    cores_per_node = sys_config.CORES_PER_NODE

    schedulable = [j for j in jobs if j['status'] in SCHEDULABLE_STATUSES]
    skipped: Dict[str, int] = {}
    for j in jobs:
        if j['status'] not in SCHEDULABLE_STATUSES:
            skipped[j['status']] = skipped.get(j['status'], 0) + 1

    out: Dict[str, Any] = {
        "system": system_name,
        "gpus_per_node": gpus_per_node,
        "cores_per_node": cores_per_node,
        "schedulable": len(schedulable),
        "skipped": skipped,
        "gpu": None,
        "cpu": None,
        "total": None,
    }
    if not schedulable:
        return out

    gpu_jobs = [j for j in schedulable if j['ngpus'] > 0]
    cpu_jobs = [j for j in schedulable if j['ngpus'] == 0]

    if gpu_jobs:
        total_gpus = sum(j['ngpus'] for j in gpu_jobs)
        oversized = [{"job_id": j['job_id'], "ngpus": j['ngpus']} for j in gpu_jobs
                     if j['num_nodes'] == 1 and j['ngpus'] > gpus_per_node]
        block: Dict[str, Any] = {
            "jobs": len(gpu_jobs),
            "total_gpus": total_gpus,
            "gpus_per_node": gpus_per_node,
            "system_has_gpus": gpus_per_node > 0,
            "oversized": oversized,
        }
        if gpus_per_node > 0:
            multinode = [j for j in gpu_jobs if j['num_nodes'] > 1]
            sim, opt = _gpu_nodes(gpu_jobs, gpus_per_node)
            block.update({
                "multinode_jobs": len(multinode),
                "multinode_nodes": sum(j['num_nodes'] for j in multinode),
                "simultaneous": sim,
                "optimal": opt,
                "idle_slots": max(0, sim * gpus_per_node - total_gpus),
                "queued_gpus": (total_gpus - opt * gpus_per_node) if opt < sim else 0,
                "min_viable_nodes": max((j['num_nodes'] for j in gpu_jobs), default=1),
            })
        out["gpu"] = block

    if cpu_jobs:
        singlenode_occupancy = sum(j['node_occupancy'] for j in cpu_jobs
                                   if j['num_nodes'] == 1)
        multinode = [j for j in cpu_jobs if j['num_nodes'] > 1]
        sim, opt = _cpu_nodes(cpu_jobs)
        full = int(singlenode_occupancy)
        out["cpu"] = {
            "jobs": len(cpu_jobs),
            "total_occupancy": singlenode_occupancy,
            "multinode_nodes": sum(j['num_nodes'] for j in multinode),
            "simultaneous": sim,
            "optimal": opt,
            "full_nodes": full,
            "fraction": singlenode_occupancy - full,
            "gpus_would_idle": gpus_per_node > 0,
        }

    if gpu_jobs and cpu_jobs and gpus_per_node > 0:
        gpu_sim, gpu_opt = _gpu_nodes(gpu_jobs, gpus_per_node)
        cpu_sim, cpu_opt = _cpu_nodes(cpu_jobs)
        out["total"] = {"simultaneous": gpu_sim + cpu_sim,
                        "optimal": gpu_opt + cpu_opt}
    elif gpu_jobs and cpu_jobs:
        cpu_sim, cpu_opt = _cpu_nodes(cpu_jobs)
        out["total"] = {"simultaneous": cpu_sim, "optimal": cpu_opt}

    return out


def _synthetic_assignment(job_spec, gpus_per_node: int, effective_cores: int):
    """A ResourceAssignment with placeholder hostnames, for previewing only."""
    from parslbox.resource_manager.models import ResourceAssignment

    from parslbox.resource_manager.rank_distribution import (
        distribute_cores,
        distribute_gpus,
    )

    num_nodes = job_spec.num_nodes
    ranks_per_node = job_spec.ranks_per_node

    # Mirror the scheduler exactly: same helpers, same shapes, so a previewed
    # command cannot describe a placement that would never be produced.
    if job_spec.is_gpu_job():
        gpus_on_node = gpus_per_node if num_nodes > 1 else job_spec.ngpus
        node_gpu_ids = list(range(gpus_on_node))
        rank_gpus = distribute_gpus(node_gpu_ids, ranks_per_node)
        cores_per_gpu = effective_cores // gpus_per_node if gpus_per_node else effective_cores
        cores_by_gpu = {
            gpu: list(range(gpu * cores_per_gpu, (gpu + 1) * cores_per_gpu))
            for gpu in node_gpu_ids
        }
        rank_cores = [[c for g in gpus for c in cores_by_gpu[g]] for gpus in rank_gpus]
    else:
        owned = max(1, int(effective_cores * job_spec.node_occupancy))
        rank_gpus = [[] for _ in range(ranks_per_node)]
        rank_cores = distribute_cores(list(range(owned)), ranks_per_node)

    # Ranks are numbered globally, as the scheduler numbers them. Restarting
    # at 0 on every node made the same rank key exist in several nodes, and
    # the per-rank accessors concatenate across nodes -- so on a 2-node job
    # every rank read back with its GPU list doubled.
    gpu_assignments, cpu_assignments = [], []
    global_rank = 0
    for _ in range(num_nodes):
        node_gpus, node_cpus = {}, {}
        for local_rank in range(ranks_per_node):
            node_gpus[global_rank] = list(rank_gpus[local_rank])
            node_cpus[global_rank] = list(rank_cores[local_rank])
            global_rank += 1
        gpu_assignments.append(node_gpus)
        cpu_assignments.append(node_cpus)

    return ResourceAssignment(
        job_id=job_spec.job_id,
        node_ids=[f"node-{i}" for i in range(num_nodes)],
        hostnames=[f"host-{i}" for i in range(num_nodes)],
        gpu_assignments=gpu_assignments,
        cpu_assignments=cpu_assignments,
        node_occupancy=job_spec.node_occupancy,
    )


def _build_local_command_lines(jobs, profile, config_path):
    from parslbox.apps.app_registry import get_app_instance
    from parslbox.commands.helpers.local_launch import LocalLaunch, shell_exports
    from parslbox.resource_manager.models import create_job_resource_spec
    from parslbox.utils.pbx_config_utils import load_full_config, load_app_config

    try:
        full_config = load_full_config(config_path)
        launch = LocalLaunch(profile)
        profile.hardware  # Share and validate the snapshot, even for an empty preview.
    except (OSError, ValueError) as exc:
        raise ResourceAnalysisError(str(exc)) from exc

    rows = []
    for job in jobs:
        row = {"job_id": job["job_id"], "app": job["app"], "resources": None, "command": None, "error": None}
        try:
            spec = create_job_resource_spec(job)
            if spec.num_nodes != 1:
                raise ValueError("Local launch requires exactly one node.")
            if spec.ngpus > profile.GPUS_PER_NODE:
                if len(profile.hardware.gpu_backends) > 1:
                    raise ValueError("Local GPU launch requires one usable GPU backend.")
                raise ValueError(f"Requests {spec.ngpus} GPUs; {profile.GPUS_PER_NODE} available.")
            app = get_app_instance(job["app"], config_path=config_path)
            app_config = load_app_config(job["app"], LOCAL_PROFILE, config_path=config_path)
            # Assign as if the job starts on an idle host. No claims or files.
            assignment = profile.create_resource_manager(None).assign_resources(job)
            commands = launch.prepare(app, app_config, job, assignment, full_config)
            command = app._render_command(LOCAL_PROFILE, app_config, commands, job.get("in_file"),
                                          assignment.get_total_gpus(), commands["PBX_LOCAL_MPI_OPTS"])
            # Preview only the launch and visibility, not environment files or hooks.
            row["command"] = "\n".join(filter(None, (shell_exports(commands["PBX_LOCAL_GPU_ENV"]), command.strip())))
            row["resources"] = f"1N/{spec.ngpus}G" if spec.ngpus else f"1N/{spec.node_occupancy:g}occ"
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    return {"system": LOCAL_PROFILE, "jobs": rows}


def build_command_lines(jobs: List[dict], system_name: str,
                        config_path: Optional[Path] = None) -> Dict[str, Any]:
    """The MPI/srun line each job would be launched with on `system_name`.

    Nothing is run and nothing is scheduled; hostnames are placeholders. Any
    rankfiles or wrapper scripts the command refers to are generated into a
    temporary directory that is removed before returning, so the paths in the
    returned commands do not outlive the call.

    `config_path` picks the config.yaml whose per-app MPI settings are used.
    Omit it only from a single-shot CLI process: a server rebound by
    use_database must pass its own, or it previews another project's settings.

    Raises:
        UnknownSystemError: `system_name` is not a configured system.
    """
    from parslbox.resource_manager.mpi_command_builder import MPICommandBuilder
    from parslbox.resource_manager.mpi_config import load_mpi_config
    from parslbox.resource_manager.models import create_job_resource_spec
    from parslbox.utils.pbx_config_utils import load_full_config

    sys_config = _require_system(system_name)
    if system_name == LOCAL_PROFILE:
        return _build_local_command_lines(jobs, sys_config, config_path)
    gpus_per_node = sys_config.GPUS_PER_NODE
    excluded = getattr(sys_config, 'EXCLUDE_CORES', None) or []
    effective_cores = sys_config.CORES_PER_NODE - len(excluded)

    full_config = load_full_config(config_path)
    from parslbox.apps.app_registry import get_app_class
    from parslbox.resource_manager.slurm_steps import HostGrant, SlurmGrant, StepPlan
    from parslbox.resource_manager.resource_manager import ResourceManager

    mpi_configs: Dict[str, Any] = {}
    mpi_errors = {}
    self_launching = set()
    for app in dict.fromkeys(job['app'] for job in jobs):
        # Preserve previews for app names not installed in this environment.
        try:
            if getattr(get_app_class(app, config_path), 'SELF_LAUNCHES_MPI', False):
                self_launching.add(app)
        except ValueError:
            pass
        try:
            mpi_configs[app] = load_mpi_config(system_name=system_name, app_name=app,
                                              system_config_class=sys_config, yaml_config=full_config)
        except Exception as exc:
            mpi_errors[app] = f"Error loading MPI config for app '{app}': {exc}"
    rows = []
    missing_step_memory = False

    tmp_dir = tempfile.mkdtemp(prefix="pbx_cmdline_preview_")
    try:
        for job in jobs:
            job_spec = create_job_resource_spec(job)
            app_name = job['app']
            mpi_cfg = mpi_configs.get(app_name)
            if mpi_cfg is None:
                rows.append({"job_id": job['job_id'], "app": app_name,
                             "resources": None, "command": None,
                             "error": mpi_errors[app_name]})
                continue

            if job_spec.ngpus > 0:
                res_str = f"{job_spec.num_nodes}N/{job_spec.ngpus}G"
            elif job_spec.node_occupancy < 1.0:
                res_str = f"{job_spec.num_nodes}N/{job_spec.node_occupancy}occ"
            else:
                res_str = f"{job_spec.num_nodes}N/CPU"

            try:
                slurm = sys_config.SCHEDULER == 'SLURM'
                if slurm:
                    app = full_config.get(app_name, {}).get(system_name, {})
                    mem = (app or {}).get('slurm_step_memory_mib')
                    if mem is not None and (type(mem) is not int or mem < 1):
                        raise ValueError('slurm_step_memory_mib must be a positive integer')
                    # Preview against an idle profile grant, not the live allocation.
                    hosts = tuple(HostGrant(f'host-{i}', effective_cores, gpus_per_node, mem or 1)
                                  for i in range(job_spec.num_nodes))
                    manager = ResourceManager(sys_config, None, slurm_grant=SlurmGrant('0', hosts))
                    assignment = manager.assign_resources(job, mem)
                    assignment.memory_mib = mem  # Unknown until grant unless overridden.
                if app_name in self_launching:
                    command = '(App launches its own MPI; no external launcher)'
                elif mpi_cfg.backend.value == 'srun':
                    if not slurm:
                        raise ValueError('The srun backend requires a Slurm allocation')
                    plan = StepPlan.from_assignment(assignment, job_spec.ranks_per_node)
                    command = plan.command(
                        mpi_cfg, job.get('mpi_opts'),
                        from_worker_step=getattr(sys_config, 'SLURM_DISTRIBUTED_WORKERS', False),
                    )
                    missing_step_memory |= plan.memory_mib is None
                else:
                    if not slurm:
                        assignment = _synthetic_assignment(job_spec, gpus_per_node, effective_cores)
                    builder = MPICommandBuilder(mpi_cfg, sys_config)
                    command = builder.build_command(assignment, job_spec, job_path=tmp_dir,
                                                    require_hostlist=slurm)
                error = None
            except Exception as e:
                command, error = None, str(e)

            rows.append({"job_id": job['job_id'], "app": app_name,
                         "resources": res_str, "command": command, "error": error})
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    preview = {"system": system_name, "jobs": rows}
    if missing_step_memory:
        preview["notes"] = ["Without an override, step memory is calculated from the actual Slurm allocation."]
    return preview
