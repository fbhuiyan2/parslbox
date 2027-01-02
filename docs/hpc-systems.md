# Supported systems

ParslBox ships 28 HPC system configs plus the `local` profile. HPC names work with `pbx add`, `pbx qsub`, `pbx sbatch`, and `pbx run`. The `local` profile works with config generation, registration, `pbx info`, and direct `pbx run --config local` execution on the current Linux, WSL, or macOS host. `ParslBox.available_systems()` and the MCP discovery tool return registry attributes without runtime resource detection.

| System | Scheduler | GPUs/Node | GPU Type | Cores/Node | MPI Backend |
|---|---|---:|---|---:|---|
| **polaris** | PBS | 4 | NVIDIA A100 | 64 | MPICH |
| **aurora-gpu** | PBS | 6 | Intel Max 1550 | 208 | MPICH |
| **aurora-tile** | PBS | 12 (6x2 tiles) | Intel Max 1550 | 208 | MPICH |
| **sophia** | PBS | 8 | NVIDIA A100 (DGX) | 128 | OpenMPI |
| **crux** | PBS | 0 | CPU-only | 256 | MPICH |
| **lcrc-swing** | PBS | 8 | NVIDIA A100 | 64 | OpenMPI |
| **lcrc-improv** | PBS | 0 | CPU-only | 128 | OpenMPI |
| **pinnacles-cenvalarc** | SLURM | 2 (registry) | NVIDIA L40S / H200 NVL | 64 | srun |
| **perlmutter-gpu** | SLURM | 4 | NVIDIA A100 | 128 | srun |
| **perlmutter-gpu-simple** | SLURM | 4 | NVIDIA A100 | 128 | srun |
| **perlmutter-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **perlmutter-cpu-simple** | SLURM | 0 | CPU-only | 128 | srun |
| **kestrel-cpu** | SLURM | 0 | CPU-only | 104 | srun |
| **kestrel-cpu-simple** | SLURM | 0 | CPU-only | 104 | srun |
| **kestrel-gpu** | SLURM | 4 | NVIDIA H100 | 128 | srun |
| **delta-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **delta-gpu** | SLURM | 4 | NVIDIA A100 / A40 | 64 | srun |
| **delta-h200** | SLURM | 8 | NVIDIA H200 | 96 | srun |
| **anvil-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **anvil-gpu** | SLURM | 4 | NVIDIA A100 | 128 | srun |
| **anvil-ai** | SLURM | 4 | NVIDIA H100 | 96 | srun |
| **expanse-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **expanse-gpu** | SLURM | 4 | NVIDIA V100 | 40 | srun |
| **midway3-cpu** | SLURM | 0 | CPU-only | 48 | srun |
| **midway3-gpu** | SLURM | 4 | NVIDIA V100 / RTX 6000 / A100 | 48 | srun |
| **bridges2-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **bridges2-v100** | SLURM | 8 | NVIDIA V100 | 40 | srun |
| **bridges2-h100** | SLURM | 8 | NVIDIA H100 | 104 | srun |

`kestrel-cpu`, `perlmutter-cpu`, and `perlmutter-gpu` use distributed `SrunLauncher` workers, with one manager per allocated node. `kestrel-cpu-simple`, `perlmutter-cpu-simple`, and `perlmutter-gpu-simple` select batch-local `SimpleLauncher` placement. Other profiles, including `kestrel-gpu`, are unchanged. For distributed workers, the outer worker step is GPU-free and uses `--overlap`, while application and hook steps use `--exact` without `--overlap`. The resolved `mpi.backend: srun` always selects the same native exact application engine, with no YAML selector or mode stanza.

`perlmutter-gpu-srun` is retired. Migrate its system and app YAML keys to `perlmutter-gpu` without overwriting existing entries. To retain the former batch-local `perlmutter-gpu` configuration, move its system and app keys to `perlmutter-gpu-simple` instead.

HPC registry values are static class attributes. For Pinnacles, the registry reports 2 GPUs/node, while runtime `detect_resources()` counts `nvidia-smi -L` entries and can return 0 on CPU partitions or when detection fails. API and MCP discovery expose the HPC registry value and do not run this autodetection.

## Local profile

`local` supports native Linux, WSL, and macOS. Discovery reports `scheduler=None` and `cores_per_node`, `gpus_per_node`, and `gpu_type` as `None`. Local capacities are dynamic. Listing profiles and generating config do not probe hardware.

Registration, sizing, previews, and execution detect the calling host. CLI commands measure the current process. API calls use the instance process. MCP sizing and previews measure the server, not the client. CPU capacity is the process-visible logical CPU count. Local sizing checks individual compatibility and is not proof that a job can run.

GPU probes cover CUDA, Intel Level Zero, and AMD HIP/ROCm on Linux and WSL, and Metal on macOS. The inventory reports each backend separately. With neither `--ngpus` nor `--nocc`, no usable backend means full CPU and one usable backend requests all its GPUs. Mixed backends require explicit CPU selection such as `--nocc 1`, with no GPU backend selection. Positive `--ngpus` and `--nocc` conflict.

Fractional CPU occupancy controls admission, not CPU affinity. A job requesting all GPUs reserves the full node and runs alone in the ParslBox queue. Linux and WSL runtime masks expose assigned devices. CUDA uses checked UUIDs. Level Zero and ROCm selectors are verified against the hardware snapshot before GPU launch, and unsupported or ambiguous mappings fail rather than guess. CPU jobs receive masks that hide supported runtime devices. The controls are not security isolation, and drivers and apps must honor them.

On macOS, Metal GPU requests are budgets only. ParslBox provides no device selection, pinning, or isolation. The app chooses the device and may see GPUs even for CPU-budget jobs. Local previews assume an idle host, may not predict the GPU free at dispatch, and do not reproduce environment-file or hook orchestration.

`qsub` and `sbatch` remain HPC-only scheduler interfaces. See the [local PC workflow](local-pc-workflow.md) for direct execution and [runtime details](pbx-run-details.md#local-workstation-runs) for lifecycle limits.

Real Parsl static and dynamic CPU dependency runs completed. WSL2 direct CPU and CUDA Python smoke jobs reported `Done` without walltime. Runtime probes checked masks. No GPU kernel ran. WSL2 signal tests checked Ctrl-C and SIGTERM shutdown during local CPU execution. Native Linux and macOS machines, Intel and AMD GPUs, live OpenMPI, and live Aurora were not verified here. Platform names describe implemented paths, not tested hardware support.

## Validation status

Delta, Anvil, Expanse, Midway3, and Bridges-2 still need live validation. On Kestrel, two concurrent Python GPU steps passed inside a full CPU/GPU grant, but the mixed Python/LAMMPS GPU launch issue remains open. The new CPU profiles have not been live-tested. Treat the defaults for these profiles as starting points and adjust them through `config.yaml` and `--sched-opts`. Several sites share nodes, so GPU counts and types are requested in scheduler options rather than fixed for every job.

Two earlier two-node Perlmutter GPU smoke tests passed with distributed workers (formerly `perlmutter-gpu-srun`) and batch-local workers (formerly `perlmutter-gpu`). The passes correspond to the layouts now selected by `perlmutter-gpu` and `perlmutter-gpu-simple`, respectively. The Perlmutter runs and the Kestrel Python GPU test exercised sub-node application steps inside full CPU/GPU batch grants, not fractional batch grants. The Perlmutter passes do not live-validate the new CPU profiles or establish universal resource enforcement and scaling. Verify the target site and grant shape before relying on these results. See the [resource-manager reference](../parslbox/resource_manager/README.md).

## Add a system

The following steps apply to HPC profiles.

1. **Create a config module** in `parslbox/system_configs/`. Copy the closest example, such as `perlmutter_cpu.py`, `perlmutter_gpu.py`, or `polaris.py`. Set `SYSTEM_NAME`, `CORES_PER_NODE`, `GPUS_PER_NODE`, `SCHEDULER`, `MPI_BACKEND`, `MAX_WORKERS_PER_NODE`, and `GPU_TYPE`. Set `WORKER_CPU_AFFINITY` and `EXCLUDE_CORES` when needed.
2. **Implement the `SystemConfig` methods** in `base_sysconf.py`: `detect_resources()`, `get_config()`, `get_default_sched_opts()`, and `get_default_mpi_config_yaml()`.
3. **Register the class** in `parslbox/system_configs/loader.py` by importing it and adding a `CONFIG_FACTORIES` entry. CLI choices, the config wizard, API discovery, and MCP schemas use this registry.
4. **Fill the generated config** with `<system>.pbx_python_env_setup` and each app's `<app>.<system>.executable_path` and `environment_setup`. See [config-file.md](config-file.md).

Start with a whole-node job on the target system before trying shared-node or large multi-node runs. A registered config is not evidence that the site settings have been validated.
