# Supported systems

ParslBox ships 26 HPC system configs plus the `local` profile. HPC names work with `pbx add`, `pbx qsub`, `pbx sbatch`, and `pbx run`. The `local` profile works with config generation, registration, `pbx info`, and direct `pbx run --config local` execution on the current Linux, WSL, or macOS host. `ParslBox.available_systems()` and the MCP discovery tool return registry attributes without runtime resource detection.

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
| **perlmutter-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **perlmutter-gpu-srun** | SLURM | 4 | NVIDIA A100 | 128 | srun |
| **kestrel-cpu** | SLURM | 0 | CPU-only | 104 | srun |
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

The Kestrel, Delta, Anvil, Expanse, Midway3, and Bridges-2 configs were written from site documentation and have not been run on those systems. Treat their defaults as starting points and adjust them through `config.yaml` and `--sched-opts`. Several sites share nodes, so GPU counts and types are requested in scheduler options rather than fixed for every job.

SLURM sub-node allocations are untested. Use whole-node allocations until the target system has been checked. The assumptions are listed in [the resource-manager reference](../parslbox/resource_manager/README.md#slurm-sub-node-allocations-untested).

## Add a system

The following steps apply to HPC profiles.

1. **Create a config module** in `parslbox/system_configs/`. Copy the closest example, such as `perlmutter_cpu.py`, `perlmutter_gpu.py`, or `polaris.py`. Set `SYSTEM_NAME`, `CORES_PER_NODE`, `GPUS_PER_NODE`, `SCHEDULER`, `MPI_BACKEND`, `MAX_WORKERS_PER_NODE`, and `GPU_TYPE`. Set `WORKER_CPU_AFFINITY` and `EXCLUDE_CORES` when needed.
2. **Implement the `SystemConfig` methods** in `base_sysconf.py`: `detect_resources()`, `get_config()`, `get_default_sched_opts()`, and `get_default_mpi_config_yaml()`.
3. **Register the class** in `parslbox/system_configs/loader.py` by importing it and adding a `CONFIG_FACTORIES` entry. CLI choices, the config wizard, API discovery, and MCP schemas use this registry.
4. **Fill the generated config** with `<system>.pbx_python_env_setup` and each app's `<app>.<system>.executable_path` and `environment_setup`. See [config-file.md](config-file.md).

Start with a whole-node job on the target system before trying shared-node or large multi-node runs. A registered config is not evidence that the site settings have been validated.
