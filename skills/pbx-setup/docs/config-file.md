# The ParslBox config file

`config.yaml` holds scheduler templates, system and app environments, executable paths, and MPI defaults. Shell variables such as `PBX_CONFIG_PATH`, `PBX_DB_PATH`, and `PBX_RUN_DELAY` do not belong in this file.

Create a config with `pbx config` or `ParslBox.create_config(...)`. Both use the same generator.

## Local profile

`pbx config` and `ParslBox.create_config(...)` accept `local` alone or in a mixed `systems` list with HPC profiles. The profile targets native Linux, WSL, and macOS. It supports job registration, read-only sizing and launch previews, and direct one-node execution.

Use an ordinary workstation DB without remote-project markers. Listing profiles and generating a config do not probe local hardware. Local system and app blocks omit HPC scheduler and batch templates, `pbx_python_env_setup`, and module purge/reset setup blocks. Mixed configs retain the existing HPC blocks unchanged.

Activate the Python environment on the workstation before running `pbx`. Local blocks intentionally have no scheduler activation placeholder. Compiled apps need an absolute `executable_path`. Python and Julia use the active interpreter. Normal `environment_setup` and job environment files supply application settings.

A local system and Python app block have this form.

```yaml
local:
  mpi:
    backend: openmpi

python:
  local:
    launcher: direct
    environment_setup: ""
```

`launcher` defaults to `direct` when omitted, including older YAML. Direct execution does not use MPI even when the job stores multiple ranks. Set `launcher: mpirun` per app to opt in. The app and job environment setup must leave OpenMPI `mpirun` on `PATH`. MPI ranks remain unpinned. Linux and WSL can use a per-rank GPU wrapper when `mpi.use_gpu_wrapper` is set. ORCA preserves its own launching behavior. See the [local PC workflow](local-pc-workflow.md) for setup and execution.

## Config and database locations

| Setting | Config | Database |
|---|---|---|
| Default | `~/.parslbox/config.yaml` | `~/.parslbox/job_database_pbx.db` |
| Override | `PBX_CONFIG_PATH`, directory or file | `PBX_DB_PATH`, directory or file |

The database does not follow the config. Creating `/scratch/myproject/config.yaml` still initializes the database at `PBX_DB_PATH`, or under `~/.parslbox` when that variable is unset. Set both for a project-local pair:

```bash
export PBX_CONFIG_PATH=/scratch/myproject
export PBX_DB_PATH=/scratch/myproject
```

Both paths must be absolute. Python reads the environment defaults at import time. Later environment changes do not rebind an existing `ParslBox` instance, so pass `config_path=` and `db_path=` explicitly when one process uses multiple projects.

## Fill the generated placeholders

A fresh config is a scaffold. Three settings need attention for HPC systems. Local app entries still use the normal executable and environment keys.

### 1. `<system>.pbx_python_env_setup`

The `<system>.pbx_python_env_setup` block applies to HPC systems. Generated `local` blocks omit it. The block makes `pbx` available on the HPC compute node. The generated `submit.sh` places it before the exported `PBX_*` variables and the final `exec pbx run`.

The generator writes only a module reset and comments:

```yaml
polaris:
  pbx_python_env_setup: |
    module purge
    module reset
    # Add your module load and conda activate commands here
```

Leaving it unchanged can leave `pbx` off `PATH` at `exec pbx run`, causing `pbx: command not found` unless the allocation already provides `pbx` another way. Add the target machine's activation commands or otherwise ensure `pbx` is on `PATH`:

```yaml
polaris:
  pbx_python_env_setup: |
    module purge
    module reset
    module load conda
    conda activate parslbox
```

After successful direct submission, `qsub` and `sbatch` warn when this block has no activation command and print the cancellation command. Globus authoring submission instead advises checking app executables and environment blocks in the HPC `config.yaml`. The warning does not refuse submission and cannot be silenced with a flag.

Do not rely on PBS `-V` or SLURM `--export=ALL` to preserve the login environment. Site shell initialization can change modules and `PATH` after inheritance. The block runs later, immediately before `exec pbx run`.

Configure each target system separately. A config written on a laptop for Polaris needs Polaris activation commands, not the laptop's.

### 2. `<app>.<system>.executable_path`

Compiled apps need the absolute binary path on each target system:

```yaml
vasp:
  polaris:
    executable_path: "/path/to/your/vasp/executable/on/polaris"
```

`python` and `julia` have no `executable_path`. They use the interpreter from the activated environment.

### 3. `<app>.<system>.environment_setup`

For HPC app blocks, the `environment_setup` commands run on the compute node before the application. Keep the generated module reset and add app-specific commands below it. Local app blocks keep the same environment key without the HPC module reset. The HPC example follows:

```yaml
vasp:
  polaris:
    environment_setup: |
      module purge
      module reset
      module load your_vasp_module
```

For HPC workers, the reset gives subprocesses a consistent module environment. App setup runs before the app-specific setup returned by `get_additional_setup()`, so apps that force variables such as `OMP_NUM_THREADS=1` can override values set here.

## Find unfilled values

Every generated executable placeholder contains `/path/to/your/`. Anchor the search to a live key because the commented example-app template contains the same string:

```bash
grep -nE '^[[:space:]]*executable_path: "/path/to/your/' ~/.parslbox/config.yaml
```

An unfilled HPC `pbx_python_env_setup` block has no live activation command beyond `module purge` and `module reset`. The direct-submit warning checks for an unfilled HPC block. Local blocks do not contain this key.

## Slurm batch memory and native `srun` steps

For routine Slurm submissions, add batch memory to the selected system's existing YAML block. Add `sched_opts` without replacing the system's other keys or directives:

```yaml
kestrel-gpu:
  sched_opts: |
    #SBATCH --mem=64G
```

The example requests 64 GiB per node. It is not a built-in PBX default. For a per-submission override, append `--sched-opts '#SBATCH --mem=64G'` to `pbx sbatch`, or use a different value appropriate for the allocation. The 32 GiB requests in the getting-started guides are explicit example requests, not universal defaults.

A custom Slurm template and code-shipped profile defaults from `get_default_sched_opts()` can also supply directives. Generated configs may include those defaults. PBX uses the profile fallback when YAML `sched_opts` is empty or absent. For the same directive, precedence is `CLI/API > selected system YAML sched_opts or profile fallback > template`. If the final batch script has no memory directive, Slurm chooses the site or partition default. PBX has no built-in universal 32 or 64 GiB default.

For every Slurm batch, `ResourceManager` reads actual per-host CPU, GPU, and memory grants, regardless of launch backend. It does not guess memory from `DRAM_PER_NODE`. Slurm must report enough memory for admission. An explicit batch `--mem` is not required when the site default is usable and reported. Batch `--mem` is per node, not an application-step limit.

For every Slurm job, the shared allocator tracks a fractional memory budget by applying the larger of the reserved CPU and GPU fractions to usable per-host RAM. `<app>.<system>.slurm_step_memory_mib` optionally replaces that budget with a positive integer in MiB per node. Only the exact `srun` renderer passes the budget to Slurm as a step `--mem` request. For self-launching apps and apps using OpenMPI or MPICH prefixes, the tracked budget is not a hard launcher limit.

## Other keys

| Key | Scope | Purpose |
|---|---|---|
| `schedulers.pbs.template` / `schedulers.slurm.template` | Global | Batch script skeleton. Braced fields are filled at submission. |
| `<system>.sched_opts` | System | Additional scheduler directives. `--sched-opts` overrides them per run. |
| `<system>.mpi` | System | MPI defaults, including `backend`, `cpu_bind_method`, `use_gpu_wrapper`, `disable`, `add`, and `env_setup`. |
| `<app>.<system>.mpi` | App and system | Overrides the system MPI mapping. App values take precedence. |
| `<app>.<system>.slurm_step_memory_mib` | App and system | Optional positive integer memory budget in MiB per node, tracked by the shared Slurm allocator. The exact `srun` renderer also uses it as the step `--mem` request. |
| `custom_apps` | Global | Register custom app classes. See [apps.md](apps.md#custom-apps). |

When upgrading the Slurm branch, keep the resolved `mpi.backend: srun`. Remove the obsolete development-only `<system>.slurm_steps` stanza, which is ignored. Regenerate batch scripts containing the old `--slurm-step-settings` flag. For native `srun`, remove effective `use_gpu_wrapper: true` settings, nonempty `disable` lists, and custom MPI `add` flags except for a single optional `--mpi=<site plugin>`. `cpu_bind_method` and `use_hostlist` do not control native steps, which use Slurm thread binding and ParslBox-selected hostnames. Batch `sched_opts` remain independent. See [profile and key migration](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/hpc-systems.md) for moving retired `perlmutter-gpu-srun` keys to `perlmutter-gpu` and using `-simple` profiles to preserve batch-local workers.

HPC config files include commented MPI and scheduler examples. For OpenMPI and MPICH, see [the resource-manager reference](https://github.com/fbhuiyan2/parslbox/blob/develop/parslbox/resource_manager/README.md#overrides) for `disable`, `add`, and their template variables.
