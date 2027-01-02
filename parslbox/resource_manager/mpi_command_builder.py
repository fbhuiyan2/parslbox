"""
MPI Command Builder for ParslBox

Generates MPI launch commands for OpenMPI (mpirun) and MPICH (mpiexec).

Command Structure:
    {mpi_cmd} {mpi_args} {mpi_extra} {wrapper} {exe} {exe_args}

Where:
    - mpi_cmd: The launcher command (mpirun, mpiexec)
    - mpi_args: Core MPI flags (ranks, ranks per node)
    - mpi_extra: Optional advanced flags (CPU binding, hostlist, GPU flags)
    - wrapper: Optional GPU wrapper script (openmpi/mpich only)
    - exe: The executable
    - exe_args: Application arguments

Native Slurm steps are built by slurm_steps.py.
"""

import logging
import os
from typing import Dict, Optional, TYPE_CHECKING

from parslbox.resource_manager.mpi_config import MPIConfig, MPIBackend
from parslbox.resource_manager.helpers.mpi_launcher_helpers import (
    generate_openmpi_rankfile,
    generate_mpich_rankfile,
    generate_openmpi_gpu_wrapper,
    generate_mpich_gpu_wrapper,
)

if TYPE_CHECKING:
    from parslbox.resource_manager.models import ResourceAssignment, JobResourceSpec
    from parslbox.system_configs.base_sysconf import SystemConfig

logger = logging.getLogger(__name__)


class MPICommandBuilder:
    """
    Simplified MPI command builder that starts with minimal commands
    and adds complexity only when explicitly configured.
    """
    
    def __init__(self, mpi_config: MPIConfig, system_config: 'SystemConfig'):
        """
        Initialize the builder.
        
        Args:
            mpi_config: MPI configuration object
            system_config: System configuration for resource info
        """
        if mpi_config.backend == MPIBackend.SRUN:
            raise ValueError('Native srun commands require a Slurm step plan')
        self.config = mpi_config
        self.system_config = system_config
    
    def build_command(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str] = None,
        *, require_hostlist: bool = False,
    ) -> str:
        """
        Build the MPI command.
        
        Args:
            assignment: Resource assignment for the job
            job_spec: Job resource specification
            job_path: Optional job directory for generated files
            
        Returns:
            Complete MPI command string (without executable)
        """
        # Get basic info
        total_ranks = job_spec.get_total_ranks()
        ranks_per_node = self._calculate_ranks_per_node(job_spec, assignment)
        hostlist = self._get_hostlist(assignment, ranks_per_node)
        
        # Build context for template substitution
        context = self._build_context(assignment, job_spec, job_path, hostlist, ranks_per_node)
        
        # Build command parts
        mpi_cmd = self.config.get_mpi_command()
        mpi_args = self._build_mpi_args(total_ranks, ranks_per_node)
        mpi_extra = self._build_mpi_extra(assignment, job_spec, job_path, context)
        if require_hostlist and not self.config.use_hostlist:
            mpi_extra[0:0] = ["-H" if self.config.backend == MPIBackend.OPENMPI else "-hosts", hostlist]

        # Apply disable/add to ALL flags so users can override core args too
        all_flags = mpi_args + mpi_extra
        all_flags = self._apply_disable(all_flags)
        all_flags = self._apply_add(all_flags, context)

        # Add GPU wrapper if enabled
        wrapper = ""
        if self.config.use_gpu_wrapper and job_spec.is_gpu_job():
            wrapper = self._generate_gpu_wrapper(assignment, job_spec, job_path)
            if "gpu-wrapper" in " ".join(self.config.disable):
                wrapper = ""  # Disabled via config

        # Build final command
        parts = [mpi_cmd] + all_flags
        if wrapper:
            parts.append(wrapper)
        
        command = " ".join(parts)
        logger.debug(f"Built MPI command: {command}")
        return command
    
    def _calculate_ranks_per_node(
        self,
        job_spec: 'JobResourceSpec',
        assignment: 'ResourceAssignment'
    ) -> int:
        """Calculate ranks per node."""
        return job_spec.ranks_per_node
    
    def _get_hostlist(self, assignment: 'ResourceAssignment', ranks_per_node: int = 0) -> str:
        """
        Get hostlist, optionally using short hostnames and slot counts.

        When use_hostlist_slots is enabled (OpenMPI only), appends :slots to
        each hostname (e.g., node01:4). This prevents OpenMPI's "not enough
        slots" error, which occurs when OpenMPI's detected slot count is lower
        than the requested ranks per node.
        """
        hostnames = list(assignment.hostnames)
        if self.config.use_short_hostnames:
            hostnames = [h.split('.')[0] for h in hostnames]
        if self.config.use_hostlist_slots and self.config.backend == MPIBackend.OPENMPI and ranks_per_node > 0:
            hostnames = [f"{h}:{ranks_per_node}" for h in hostnames]
        return ",".join(hostnames)
    
    def _build_context(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str],
        hostlist: str,
        ranks_per_node: int
    ) -> Dict[str, str]:
        """Build template context for substitution."""
        total_ranks = job_spec.get_total_ranks()
        
        # Calculate cores per rank.
        # Prefer the actual per-rank CPU assignment from the resource manager,
        # which correctly handles sub-node GPU jobs (e.g., 1 GPU on a 2-GPU node
        # gets 32 cores, not 64). Fall back to a simple calculation when no
        # per-rank assignment exists.
        # Count DISTINCT cores on the node: ranks sharing a GPU are each given
        # that GPU's whole core block, so per-rank lengths overlap and summing
        # them (or reading rank 0's) would claim more cores than exist. Flags
        # like --depth and --cpus-per-task mean exclusive cores per rank.
        # An uneven split also leaves ranks with different block sizes, and the
        # flag is one number for all of them, so it must not exceed the
        # smallest block or the shortest rank is told it owns cores it does not.
        node_rank_cores = [
            assignment.get_cpu_assignments_for_rank(rank)
            for rank in assignment.get_ranks_for_node(0)
        ]
        node_cores = {core for cores in node_rank_cores for core in cores}
        if node_cores:
            if ranks_per_node > 0:
                smallest_block = min(len(cores) for cores in node_rank_cores if cores)
                cores_per_rank = max(1, min(len(node_cores) // ranks_per_node, smallest_block))
            else:
                cores_per_rank = len(node_cores)
        else:
            excluded_cores = getattr(self.system_config, 'EXCLUDE_CORES', None) or []
            effective_cores = self.system_config.CORES_PER_NODE - len(excluded_cores)
            cores_per_rank = effective_cores // ranks_per_node if ranks_per_node > 0 else effective_cores
        
        context = {
            "total_ranks": str(total_ranks),
            "ranks_per_node": str(ranks_per_node),
            "cores_per_rank": str(cores_per_rank),
            "hostlist": hostlist,
            "rankfile_path": None,
            "wrapper_path": None,
        }
        
        # Generate rankfile on-demand (will be populated if needed)
        # We defer actual generation until template is used
        self._deferred_rankfile_path = None
        self._deferred_wrapper_path = None
        self._deferred_context = {
            "assignment": assignment,
            "job_spec": job_spec,
            "job_path": job_path,
        }
        
        return context
    
    def _generate_rankfile_if_needed(self, context: Dict[str, str]) -> str:
        """Generate rankfile and return path."""
        if self._deferred_rankfile_path:
            return self._deferred_rankfile_path
        
        deferred = self._deferred_context
        assignment = deferred["assignment"]
        job_spec = deferred["job_spec"]
        job_path = deferred["job_path"]
        
        if self.config.backend == MPIBackend.OPENMPI:
            path = generate_openmpi_rankfile(assignment, self.system_config, job_spec, job_path)
        else:
            path = generate_mpich_rankfile(assignment, self.system_config, job_spec, job_path)
        
        self._deferred_rankfile_path = path
        return path
    
    def _generate_gpu_wrapper(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str]
    ) -> str:
        """Generate GPU wrapper script."""
        if self.config.backend == MPIBackend.OPENMPI:
            return generate_openmpi_gpu_wrapper(assignment, self.system_config, job_spec, job_path)
        else:
            return generate_mpich_gpu_wrapper(assignment, self.system_config, job_spec, job_path)
    
    def _build_mpi_args(self, total_ranks: int, ranks_per_node: int) -> list:
        """
        Build minimal MPI arguments based on backend.
        
        These are the essential flags that every job needs.
        
        Note: For OpenMPI, we skip --map-by if cpu_bind_method will add its own
        mapping (rankfile, list, or depth), to avoid duplicate --map-by flags.
        """
        backend = self.config.backend
        cpu_bind = self.config.cpu_bind_method
        
        if backend == MPIBackend.OPENMPI:
            # OpenMPI minimal: -np N
            args = ["-np", str(total_ranks)]
            
            # Only add default --map-by if cpu_bind_method won't add its own
            # rankfile, list, and depth all add their own --map-by flags
            if cpu_bind == "none":
                args.extend(["--map-by", f"ppr:{ranks_per_node}:node"])
            
            return args
        
        elif backend == MPIBackend.MPICH:
            # MPICH minimal: -n N --ppn M
            return [
                "-n", str(total_ranks),
                "--ppn", str(ranks_per_node)
            ]
        
        return []
    
    def _build_mpi_extra(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str],
        context: Dict[str, str]
    ) -> list:
        """
        Build optional MPI flags based on configuration.
        
        These are only added when explicitly enabled.
        """
        extra = []
        backend = self.config.backend
        
        # Hostlist (if enabled)
        if self.config.use_hostlist:
            hostlist = context["hostlist"]
            if backend == MPIBackend.OPENMPI:
                extra.extend(["-H", hostlist])
            elif backend == MPIBackend.MPICH:
                extra.extend(["-hosts", hostlist])
        extra.extend(self._build_cpu_bind_flags(assignment, job_spec, job_path, context))
        return extra

    def _build_cpu_bind_flags(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str],
        context: Dict[str, str]
    ) -> list:
        """Build CPU binding flags based on cpu_bind_method."""
        method = self.config.cpu_bind_method
        backend = self.config.backend
        
        if method == "none":
            return []
        
        if method == "rankfile":
            return self._build_rankfile_binding(assignment, job_spec, job_path)
        
        if method == "list":
            return self._build_list_binding(assignment, job_spec, job_path)
        
        if method.startswith("depth"):
            return self._build_depth_binding(context)

        if method in ("cores", "threads"):
            return ["--cpus-per-task", context["cores_per_rank"], f"--cpu-bind={method}"]

        logger.warning(f"Unknown cpu_bind_method: {method}, ignoring")
        return []
    
    def _build_rankfile_binding(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str]
    ) -> list:
        """Build rankfile-based CPU binding flags."""
        backend = self.config.backend
        
        if backend == MPIBackend.OPENMPI:
            rankfile_path = self._generate_rankfile_if_needed({})
            return ["--map-by", f"rankfile:file={rankfile_path}"]
        
        elif backend == MPIBackend.MPICH:
            rankfile_path = self._generate_rankfile_if_needed({})
            return ["--rankfile", rankfile_path]
        
        return []
    
    def _build_list_binding(
        self,
        assignment: 'ResourceAssignment',
        job_spec: 'JobResourceSpec',
        job_path: Optional[str]
    ) -> list:
        """Build list-based CPU binding flags."""
        backend = self.config.backend
        
        if backend == MPIBackend.OPENMPI:
            # OpenMPI has no inline per-rank CPU binding flag (unlike MPICH's
            # --cpu-bind list:...). The only
            # way to bind specific cores to specific ranks in OpenMPI is via a
            # rankfile. So for OpenMPI, "list" produces the same output as
            # "rankfile" — both generate a rankfile with per-rank slot entries.
            rankfile_path = self._generate_rankfile_if_needed({})
            return ["--map-by", f"rankfile:file={rankfile_path}"]

        elif backend == MPIBackend.MPICH:
            # Build cpu-bind list from assignment
            cpu_bind_list = []
            for node_idx in range(len(assignment.node_ids)):
                node_ranks = assignment.get_ranks_for_node(node_idx)
                for rank in node_ranks:
                    cpu_cores = assignment.get_cpu_assignments_for_rank(rank)
                    if cpu_cores:
                        cpu_bind_list.append(",".join(map(str, cpu_cores)))
                    else:
                        cpu_bind_list.append("0")
            
            if cpu_bind_list:
                return ["--cpu-bind", f"list:{':'.join(cpu_bind_list)}"]
            return []
        
        return []
    
    def _build_depth_binding(self, context: Dict[str, str]) -> list:
        """Build depth-based CPU binding flags."""
        backend = self.config.backend
        
        # Get depth value (user-specified or auto-calculated)
        depth = self.config.get_cpu_bind_depth()
        if depth is None:
            depth = int(context["cores_per_rank"])
        
        if backend == MPIBackend.OPENMPI:
            # OpenMPI: use --map-by core:PE=N
            return ["--map-by", f"core:PE={depth}", "--bind-to", "core"]
        
        elif backend == MPIBackend.MPICH:
            # MPICH: use --cpu-bind depth --depth N
            return ["--cpu-bind", "depth", "--depth", str(depth)]
        
        return []

    def _apply_disable(self, flags: list) -> list:
        """Apply disable rules to remove flags."""
        if not self.config.disable:
            return flags
        
        result = []
        i = 0
        
        while i < len(flags):
            flag = flags[i]
            should_skip = False
            skip_next = False
            
            for disable_rule in self.config.disable:
                # Skip special "gpu-wrapper" rule (handled separately)
                if disable_rule == "gpu-wrapper":
                    continue
                
                if disable_rule.startswith('--') or disable_rule.startswith('-'):
                    # Exact flag match
                    if flag == disable_rule:
                        should_skip = True
                        if i + 1 < len(flags) and not flags[i + 1].startswith('-'):
                            skip_next = True
                        break
                else:
                    # Substring match
                    if disable_rule in flag:
                        should_skip = True
                        if i + 1 < len(flags) and not flags[i + 1].startswith('-'):
                            skip_next = True
                        break
                    elif i + 1 < len(flags) and disable_rule in flags[i + 1]:
                        should_skip = True
                        skip_next = True
                        break
            
            if not should_skip:
                result.append(flag)
            
            i += 1
            if skip_next and i < len(flags):
                i += 1
        
        return result
    
    def _apply_add(self, flags: list, context: Dict[str, str]) -> list:
        """Apply add rules with template substitution."""
        if not self.config.add:
            return flags
        
        result = list(flags)
        
        for add_item in self.config.add:
            # Substitute templates
            substituted = add_item
            
            for key, value in context.items():
                placeholder = "{" + key + "}"
                if placeholder in substituted:
                    # Generate rankfile/wrapper on-demand
                    if key == "rankfile_path" and value is None:
                        value = self._generate_rankfile_if_needed(context)
                    elif key == "wrapper_path" and value is None:
                        deferred = self._deferred_context
                        value = self._generate_gpu_wrapper(
                            deferred["assignment"],
                            deferred["job_spec"],
                            deferred["job_path"]
                        )
                    
                    if value is not None:
                        substituted = substituted.replace(placeholder, str(value))
            
            # Split on spaces and add to result
            result.extend(substituted.split())
        
        return result


def build_mpi_command(
    mpi_config: MPIConfig,
    system_config: 'SystemConfig',
    assignment: 'ResourceAssignment',
    job_spec: 'JobResourceSpec',
    job_path: Optional[str] = None,
    *, require_hostlist: bool = False,
) -> Dict[str, str]:
    """
    Convenience function to build MPI command.

    Args:
        mpi_config: MPI configuration
        system_config: System configuration
        assignment: Resource assignment
        job_spec: Job resource specification
        job_path: Optional job directory

    Returns:
        Dictionary with MPI command prefix
    """
    builder = MPICommandBuilder(mpi_config, system_config)
    prefix = builder.build_command(assignment, job_spec, job_path, require_hostlist=True) if require_hostlist else (
        builder.build_command(assignment, job_spec, job_path)
    )

    return {
        "PBX_MPI_PREFIX": prefix,
        f"PBX_{mpi_config.get_mpi_command().upper()}_PREFIX": prefix,
    }


def build_single_rank_launcher(
    mpi_config: MPIConfig,
    assignment: 'ResourceAssignment',
) -> str:
    """
    Build a minimal 1-rank launcher that lands a subprocess on the FIRST
    assigned compute node. No rankfile, no CPU binding, no GPU wrapper.

    Used by dispatch_hook_on_compute() to run preprocess/postprocess hooks
    on the assigned node. The hook has access to the whole node's CPUs;
    GPU isolation is the caller's responsibility (handled in hook_dispatch.py
    via explicit `unset` + `export` of CUDA_VISIBLE_DEVICES / ZE_AFFINITY_MASK
    in the bash inner command). Hooks are assumed to be light (file staging,
    validation, post-analysis) — full-node CPU access is acceptable.

    Per-backend command shape:
      MPICH   : mpiexec -n 1 --ppn 1 -hosts <host>
      OpenMPI : mpirun -np 1 -H <host>
    Args:
        mpi_config: MPI configuration (backend + use_short_hostnames consulted).
        assignment: Resource assignment from the resource manager (only the
            first hostname is used).

    Returns:
        Launcher command string (no trailing space; caller composes with the
        rest of the bash inner command).
    """
    hostnames = list(assignment.hostnames)
    if mpi_config.use_short_hostnames:
        hostnames = [h.split('.')[0] for h in hostnames]
    first_host = hostnames[0]
    mpi_cmd = mpi_config.get_mpi_command()

    if mpi_config.backend == MPIBackend.MPICH:
        prefix = f"{mpi_cmd} -n 1 --ppn 1 -hosts {first_host}"
    elif mpi_config.backend == MPIBackend.OPENMPI:
        prefix = f"{mpi_cmd} -np 1 -H {first_host}"
    else:
        raise ValueError(
            f"Unsupported MPI backend for single-rank launcher: {mpi_config.backend}"
        )

    logger.info(f"Job {assignment.job_id}: Single-rank launcher: {prefix}")
    return prefix
