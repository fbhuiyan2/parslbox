# The ParslBox config file

`config.yaml` holds scheduler templates, system and app environments, executable paths, and MPI defaults. Shell variables such as `PBX_CONFIG_PATH`, `PBX_DB_PATH`, and `PBX_RUN_DELAY` do not belong in this file.

Create a config with `pbx config` or `ParslBox.create_config(...)`. Both use the same generator.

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

A fresh config is a scaffold. Three settings need attention.

### 1. `<system>.pbx_python_env_setup`

The block makes `pbx` available on the compute node. The generated `submit.sh` places it before the exported `PBX_*` variables and the final `exec pbx run`.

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

The `environment_setup` commands run on the compute node before the application. Keep the generated module reset and add app-specific commands below it:

```yaml
vasp:
  polaris:
    environment_setup: |
      module purge
      module reset
      module load your_vasp_module
```

The reset gives worker subprocesses a consistent module environment. App setup runs before the app-specific setup returned by `get_additional_setup()`, so apps that force variables such as `OMP_NUM_THREADS=1` can override values set here.

## Find unfilled values

Every generated executable placeholder contains `/path/to/your/`. Anchor the search to a live key because the commented example-app template contains the same string:

```bash
grep -nE '^[[:space:]]*executable_path: "/path/to/your/' ~/.parslbox/config.yaml
```

An unfilled `pbx_python_env_setup` block has no live activation command beyond `module purge` and `module reset`. The direct-submit warning checks for an unfilled block.

## Other keys

| Key | Scope | Purpose |
|---|---|---|
| `schedulers.pbs.template` / `schedulers.slurm.template` | Global | Batch script skeleton. Braced fields are filled at submission. |
| `<system>.sched_opts` | System | Additional scheduler directives. `--sched-opts` overrides them per run. |
| `<system>.mpi` | System | MPI defaults, including `backend`, `cpu_bind_method`, `use_gpu_wrapper`, `disable`, `add`, and `env_setup`. |
| `<app>.<system>.mpi` | App and system | Overrides the system MPI mapping. App values take precedence. |
| `custom_apps` | Global | Register custom app classes. See [apps.md](apps.md#custom-apps). |

The generated file includes commented MPI and scheduler examples. See [the resource-manager reference](https://github.com/fbhuiyan2/parslbox/blob/develop/parslbox/resource_manager/README.md#overrides) for `disable`, `add`, and their template variables.
