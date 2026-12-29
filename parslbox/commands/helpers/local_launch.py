"""Convert one workstation assignment into app, hook and preview commands."""

from functools import cached_property
import os
import re
import shlex
from uuid import UUID

from parslbox.apps.orca import OrcaApp
from parslbox.resource_manager.models import create_job_resource_spec
from parslbox.utils import local_hardware


# Linux HIP applies its own ordinal filters after ROCr, including the CUDA
# compatibility name. Remove those filters when using a verified ROCr mask.
_ROCM_ALIASES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
_ZE_ORDER = ("ZE_FLAT_DEVICE_HIERARCHY", "ZE_ENABLE_PCI_ID_DEVICE_ORDER")
_MPI_PREFLIGHT = """if ! command -v mpirun >/dev/null 2>&1 || ! mpirun --version 2>/dev/null | grep -qi 'Open MPI'; then
    echo 'launcher: mpirun requires OpenMPI mpirun on PATH after job environment setup.' >&2
    exit 127
fi"""


def shell_exports(env: dict) -> str:
    return "\n".join(f"unset {key}" if value is None else f"export {key}={shlex.quote(value)}"
                     for key, value in env.items())


def local_launcher(app_config, app):
    launcher = app_config.get("launcher", "direct")
    if launcher not in ("direct", "mpirun"):
        raise ValueError(f"Invalid local launcher {launcher!r}; use direct or mpirun.")
    return "direct" if isinstance(app, OrcaApp) else launcher


class LocalLaunch:
    def __init__(self, profile):
        self.profile = profile
        self.probe_env = os.environ.copy()
        self.verified_masks = {}

    @cached_property
    def backend(self):
        backends = self.profile.hardware.gpu_backends
        return backends[0] if len(backends) == 1 else None

    @cached_property
    def selectors(self):
        probe = self.backend
        if probe.backend == "cuda":
            # A CUDA UUID is stable under ordinal renumbering. Validate the
            # actual selector below (e.g. a MIG UUID might need a different form).
            return [f"GPU-{UUID(hex=d.identity)}" for d in probe.devices]

        if probe.backend == "rocm":
            mask = "ROCR_VISIBLE_DEVICES"
            clean = {key: None for key in _ROCM_ALIASES}
        else:
            mask = "ZE_AFFINITY_MASK"
            clean = {key: self.probe_env.get(key) for key in _ZE_ORDER}
        unmasked = self._probe(probe.backend, {**clean, mask: None})
        candidates = [str(i) for i in range(len(unmasked.devices))]
        if probe.backend == "level-zero":
            prior_mask = self.probe_env.get(mask, "")
            if prior_mask:
                candidates.extend(x for x in prior_mask.split(",") if re.fullmatch(r"\d+(\.\d+)?", x))

        wanted = {device.identity for device in probe.devices}
        mapped = {}
        for token in dict.fromkeys(candidates):
            response = self._probe(probe.backend, {**clean, mask: token})
            if len(response.devices) == 1 and response.devices[0].identity in wanted:
                mapped.setdefault(response.devices[0].identity, token)
                if wanted <= mapped.keys():
                    break
        if len(wanted) != len(probe.devices) or not wanted <= mapped.keys():
            raise ValueError(f"Could not safely map the visible {probe.backend} GPU identities to runtime selectors.")
        return [mapped[d.identity] for d in probe.devices]

    def _probe(self, backend, updates):
        env = self.probe_env.copy()
        for key, value in updates.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        return local_hardware._probe_gpu(backend, env=env)

    def gpu_environment(self, gpu_ids):
        if self.profile.hardware.platform == "macos":
            return {}  # Metal visibility is not controlled by ParslBox.
        ids = tuple(gpu_ids)
        if ids in self.verified_masks:
            return self.verified_masks[ids]
        masks = {"CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "ZE_AFFINITY_MASK": "2147483647"}
        if ids:
            if self.backend is None:
                raise ValueError("Local GPU launch requires one usable GPU backend.")
            backend = self.backend.backend
            key = {"cuda": "CUDA_VISIBLE_DEVICES", "rocm": "ROCR_VISIBLE_DEVICES",
                   "level-zero": "ZE_AFFINITY_MASK"}[backend]
            masks[key] = ",".join(self.selectors[i] for i in ids)
            if backend == "rocm":
                masks.update(dict.fromkeys(_ROCM_ALIASES))
            if backend == "level-zero":
                masks.update({name: self.probe_env.get(name) for name in _ZE_ORDER})
            result = self._probe(backend, masks)
            expected = sorted(self.backend.devices[i].identity for i in ids)
            if sorted(d.identity for d in result.devices) != expected:
                raise ValueError(f"Local {backend} mask did not expose exactly the assigned GPUs.")
        self.verified_masks[ids] = masks
        return masks

    def prepare(self, app, app_config, job, assignment, full_config):
        launcher = local_launcher(app_config, app)
        spec = create_job_resource_spec(job)
        cores = len({core for ranks in assignment.cpu_assignments for group in ranks.values() for core in group})
        gpu_ids = sorted({gpu for ranks in assignment.gpu_assignments for group in ranks.values() for gpu in group})
        commands = {
            "PBX_LOCAL_GPU_ENV": self.gpu_environment(gpu_ids),
            "PBX_LOCAL_GPU_CAPACITY": self.profile.GPUS_PER_NODE,
            "PBX_HOSTNAMES": assignment.hostnames[0],
            "PBX_CORES_PER_NODE": str(cores),
            "PBX_RANKS_PER_NODE": str(spec.ranks_per_node if launcher == "mpirun" else 1),
        }
        if launcher == "direct":
            commands["PBX_LOCAL_MPI_OPTS"] = ""
            return commands

        from parslbox.resource_manager.mpi_config import load_mpi_config

        mpi = load_mpi_config("local", job["app"], self.profile, full_config)
        if mpi.backend.value != "openmpi":
            raise ValueError("Local launcher: mpirun requires the OpenMPI backend.")
        if not 1 <= spec.ranks_per_node <= self.profile.CORES_PER_NODE:
            raise ValueError(f"Local mpirun needs 1–{self.profile.CORES_PER_NODE} ranks.")
        commands.update(PBX_MPI_PREFIX=f"mpirun --host localhost --bind-to none --oversubscribe -n {spec.ranks_per_node}",
                        PBX_MPI_ENV_SETUP=mpi.env_setup or "", PBX_LOCAL_PREFLIGHT=_MPI_PREFLIGHT)
        opts = job.get("mpi_opts") or ""
        if gpu_ids and mpi.use_gpu_wrapper and self.profile.hardware.platform != "macos":
            choices = [assignment.get_gpu_assignments_for_rank(rank) for rank in range(spec.ranks_per_node)]
            commands["PBX_LOCAL_GPUS_PER_RANK"] = min(map(len, choices))
            cases = "\n".join(f'{rank})\n{shell_exports(self.gpu_environment(sorted(ids)))}\n;;'
                              for rank, ids in enumerate(choices))
            wrapper = ('case "${OMPI_COMM_WORLD_LOCAL_RANK:-}" in\n' + cases
                       + '\n*) echo "No local OpenMPI rank for GPU assignment" >&2; exit 1;;\nesac\nexec "$@"')
            # This comes after the user's MPI flags but before the executable.
            opts += f" bash -c {shlex.quote(wrapper)} pbx-rank"
        commands["PBX_LOCAL_MPI_OPTS"] = opts
        return commands
