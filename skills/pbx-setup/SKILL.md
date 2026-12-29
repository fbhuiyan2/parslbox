---
name: pbx-setup
description: Set up ParslBox from scratch in a Python environment, then create and complete config.yaml for chosen high-performance computing (HPC) systems and apps or the `local` workstation profile on native Linux, WSL, and macOS. Covers first-time setup, project-local configs, reconfiguration, local execution, and writing a config on a laptop for remote HPC. Use for installation or configuration requests, missing pbx, or incomplete placeholder paths.
---

# Setting up ParslBox

Read [docs/config-file.md](docs/config-file.md) for config keys and [docs/commands.md](docs/commands.md) for later command-line interface (CLI) work. See [docs/apps.md](docs/apps.md) for app behavior and custom-app registration. For a workstation, follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md).

A generated config is a **scaffold, not a working setup**. Do not report completion while required placeholders remain.

## Rules

- Identify the machine from evidence and ask for confirmation. ParslBox does not map hostnames to system names.
- Ask before writing outside the directory named by the user or changing an existing file.
- Do not pass `force=True` to `create_config` on your own initiative. Show an existing config and let the user choose whether to keep it, move elsewhere, or replace it.
- Keep `module purge` and `module reset` at the start of generated HPC environment blocks. Add site-specific commands below them. Do not add these blocks to `local`.
- Let the user run site-specific commands and choose shell persistence. Offer export lines without editing shell startup files or agent configuration.

## Local and mixed setup boundary

For a local-only request on native Linux, WSL, or macOS, select `local` and follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md). Use independent absolute config and DB paths and an ordinary workstation DB without remote-project markers. Skip the HPC-only phases 4 through 7 and all HPC submission steps. Validate the active environment, local app executable and environment settings, and safe config and DB bindings before reporting completion. Offer a smoke run only with explicit user permission. Do not run one automatically.

For a mixed `local` and HPC config, perform the local steps and still complete phases 4 through 7 for every HPC profile. Local presence does not configure HPC activation, modules, compiled-app paths, or scheduler access. Mixed configs preserve the existing HPC blocks and module setup instructions.

Local registration allows one node. Positive `--ngpus` requests a GPU budget, and any `--nocc` selects CPU mode. Do not combine them. With both omitted, no usable backend means full CPU and one usable backend requests all its GPUs. Mixed backends require explicit CPU selection, with no GPU backend selection. Local `pbx info --req` sizing and `--cmdline` previews use the calling host. MCP equivalents use the server host.

## Phase 0 - Establish the target

Resolve three questions before writing anything.

**0a. Which machine will run jobs?** Gather HPC evidence when an HPC profile is being considered:

```bash
hostname
command -v qstat sbatch squeue 2>/dev/null
env | grep -E '^(PBS|SLURM)_' | head
ls -d /lus /eagle /grand /pscratch /scratch 2>/dev/null
```

Scheduler binaries and hostnames provide evidence, not proof. State the inference and supporting evidence, then ask for confirmation.

For a local-only request on native Linux, WSL, or macOS, select `local`. Scheduler evidence is not needed. For a mixed request, select `local` plus each confirmed HPC system and continue with the HPC evidence and phases below.

**0b. If jobs will run elsewhere, which route does the user want?**

- **A config to copy:** write `config.yaml` locally for the user to copy to `~/.parslbox/` on HPC. Ask for every machine-specific value rather than detecting it locally.
- **`pbx remote`:** author jobs locally and submit through a Globus Compute endpoint on HPC. Optional Globus Transfer copies job directories. The route is not a config-copy mechanism. Follow [docs/remote-workflow.md](docs/remote-workflow.md) and stop using this skill for transfer steps.

The remote command is `pbx remote` only. Removed `--no-local` and `no_local` arguments are not alternatives. Direct submission from an HPC login node needs an updated ParslBox installation, the HPC config and database, and scheduler access.

**0c. Where should the config and database go?**

The default pair is `~/.parslbox/config.yaml` and `~/.parslbox/job_database_pbx.db`. A project-local config requires an absolute `PBX_CONFIG_PATH`. Setting it does not move the database. The database independently uses `PBX_DB_PATH` or the home default. Ask whether the user also wants a project-local database.

Check existing settings and files before proposing changes:

```bash
echo "PBX_CONFIG_PATH=${PBX_CONFIG_PATH:-unset} PBX_DB_PATH=${PBX_DB_PATH:-unset}"
ls -l ~/.parslbox/config.yaml ./config.yaml 2>/dev/null
```

## Phase 1 - Make pbx usable here

Check the current environment before installing:

```bash
command -v pbx || echo "pbx not on PATH"
cd /tmp && python -c "import parslbox; print(parslbox.__file__)" 2>/dev/null || echo "not importable"
```

No `pbx --version` flag exists. Run the import from `/tmp`, because importing inside the checkout can resolve to the source tree even when nothing is installed.

If pbx works, continue to Phase 2. Otherwise ask whether an existing environment is inactive and how to activate it. Prefix each later shell invocation with that activation command because fresh shells do not inherit earlier activation:

```bash
source /path/to/parslbox/.uvenv/bin/activate && python -c "import parslbox"
```

Record the exact activation command for later local shells and for Phase 4 when HPC systems are selected.

If no environment exists, ask permission to install and confirm the checkout path. The [repository README](https://github.com/fbhuiyan2/parslbox/blob/develop/README.md) gives the clone URL and alternatives. Check available tools and conda state:

```bash
command -v uv conda python3 2>/dev/null
echo "CONDA_PREFIX=${CONDA_PREFIX:-unset}"
```

An active conda environment, including `base`, can make Poetry install into `~/.cache/pypoetry/virtualenvs/` instead of a new uv or venv environment. The misplaced install leaves `pbx` off `PATH`. For a uv or venv install, clear `CONDA_PREFIX` and `CONDA_DEFAULT_ENV` only for the install commands with `env -u`. Do not rely on `conda deactivate` in a non-interactive shell. It may be undefined and leave both variables set. A conda installation can keep the active environment.

For uv, replace the example checkout path and run these steps in one shell:

```bash
cd /path/to/parslbox
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV uv venv -p 3.11.9 .uvenv
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV sh -c '. .uvenv/bin/activate && uv pip install poetry && poetry install'
```

Omit the `env -u` prefixes when both variables are already unset. For conda, use:

```bash
conda create -y -n parslbox python=3.11.9
cd /path/to/parslbox && conda run -n parslbox pip install poetry
cd /path/to/parslbox && conda run -n parslbox poetry install
```

Add extras to `poetry install` when needed: `--extras "agentic"` for Model Context Protocol (MCP) tools, `--extras "remote"` for Globus, `--extras "simulation"` for ase and pymatgen in user scripts, or `--all-extras`. The core install is sufficient when the user is unsure. Extras can be added later.

Verify from outside the checkout with the chosen activation. For uv:

```bash
cd /tmp
source /path/to/parslbox/.uvenv/bin/activate
command -v pbx
python -c "import parslbox; print(parslbox.__file__)"
```

For conda, run the same checks from `/tmp` with `conda run -n parslbox`. If `pbx` is missing after the uv install, repeat it with the `env -u` prefixes rather than searching the Poetry cache.

When the target is another HPC machine, a local install only generates the config. ParslBox must also be installed on the target before HPC jobs run. Ask the user to run this skill in a target shell or supply confirmed target activation commands. Do not invent them.

## Phase 2 - Choose systems and apps

The public static methods work before a config exists:

```bash
python -c "from parslbox.api import ParslBox; print(ParslBox.available_systems()); print(ParslBox.builtin_apps())"
```

Present scheduler, CPU cores, registry GPU count and type, and MPI backend, not just names. Registry values are static class attributes, not runtime detection. Ask which systems have user accounts and which apps will run on HPC. For `local`, report no scheduler and unknown dynamic capacities instead. Discovery and config generation do not probe hardware. Registration, sizing, previews, and execution detect the calling host. Local apps can be registered, previewed, and run on that host.

`ParslBox.create_config` accepts built-in apps. Custom apps are registered later through `custom_apps` in the config.

## Phase 3 - Write the base config

Use interactive `pbx config` or the public static `ParslBox.create_config(path, systems, apps=None, force=False)` application programming interface (API). If a config exists at the target, show it and ask whether to keep it, write elsewhere, or replace it. Only an explicit replacement choice permits `force=True`. It renames the old file to `config.yaml.backup.<timestamp>` and reports `backed_up`. It does not delete the old file or change the database.

`systems` accepts `local` alone or mixed with HPC names. Local blocks omit scheduler, batch, and module setup boilerplate. Mixed configs preserve the existing HPC blocks. Normal app executable and environment settings still apply.

```python
from parslbox.api import ParslBox

result = ParslBox.create_config(
    "/scratch/myproject",
    systems=["polaris"],
    apps=["lammps-kk", "vasp"],
)
print(result)
```

Confirm the example values before using them. `path` is a directory. `.` and `~` have special meanings, while a confirmed absolute custom path avoids ambiguity. `apps=None` or an empty list selects `["python"]`.

Report `config_path` and `db_path` from the result. Database creation is independent of the config directory and uses `PBX_DB_PATH` or the home default. An existing database remains unchanged.

For local-only setup, fill required local compiled-app executable paths and environment settings, then follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md) to register and preview one-node jobs. Skip the HPC-only phases 4 through 7. Validate the active environment and ordinary DB binding, and offer a smoke run only with explicit user permission.

For a mixed config, perform those local steps and continue with phases 4 through 7 for every selected HPC profile. Do not report the HPC setup as configured until its own activation, app, and verification checks pass.

## Phase 4 - Fill HPC pbx_python_env_setup

Fill `pbx_python_env_setup` for every selected HPC system. Generated HPC `submit.sh` inserts this block before `exec pbx run`. An unfilled block can leave `pbx` off `PATH` and fail with `pbx: command not found` unless the allocation already provides `pbx` another way.

The generator emits two live module lines and comments:

```yaml
polaris:
  pbx_python_env_setup: |
    module purge
    module reset
    # Add confirmed activation commands here
```

Keep both module lines and add the confirmed target commands below them:

```yaml
polaris:
  pbx_python_env_setup: |
    module purge
    module reset
    module load conda
    conda activate parslbox
```

The conda lines are an example, not a universal site default. A uv or venv environment instead needs a confirmed absolute command such as `source /absolute/path/.uvenv/bin/activate`. Ask the user to confirm paths and test activation on the target.

Do not rely on PBS `-V` or SLURM `--export=ALL` to preserve the login environment. Site shell initialization can change modules and `PATH` after inheritance. The config block runs immediately before `exec pbx run`.

For a config written for another machine, ask for the exact HPC activation commands. Local inspection cannot establish them. If ParslBox is absent on the target, installation is a prerequisite. The user can run this skill there or install it and return the confirmed activation lines. Never guess module names or paths.

## Phase 5 - Checkpoint before HPC app configs

Stop and report that the base config and pbx environment are set, while compiled-app configs remain unfinished. Show the remaining work with the reported `config_path`:

```bash
CONFIG_PATH="/scratch/myproject/config.yaml"
grep -nE '^[[:space:]]*executable_path: "/path/to/your/' "$CONFIG_PATH"
```

Replace the example `CONFIG_PATH` with the reported value. The anchored pattern finds live compiled-app entries. A commented example-app template also contains `/path/to/your/`, so an unanchored search overreports placeholders.

Ask whether to configure the apps now. If the user declines, stop and name the affected apps and systems. Jobs needing those executable paths will fail until the paths are filled.

## Phase 6 - Fill HPC app configs

Work one system at a time. For each compiled app and system pair found by the scan, first ask for a working submission script on the target. Extract and confirm:

- the absolute binary path for `executable_path`;
- the required `module load` and `export` lines for `environment_setup`.

Show the extracted values before writing them. If no script exists, ask directly for the absolute binary path and required modules. If the user cannot find them, offer these checks for the user to run on the target:

```bash
command -v vasp_std lmp orca gmx_mpi pw.x
module avail 2>&1 | grep -i vasp
ls /soft /opt/software /usr/local/apps 2>/dev/null
```

Do not run target-machine checks against the local machine or guess a remote path. A wrong `executable_path` fails at run time.

Edit the existing app block and preserve the two module lines:

```yaml
vasp:
  polaris:
    executable_path: "/confirmed/absolute/path/to/vasp_std"
    environment_setup: |
      module purge
      module reset
      module load confirmed_module
```

Replace every example value with confirmed site values. `python` and `julia` have no `executable_path`. They use the interpreter from the activated environment and can still have `environment_setup` for modules or project settings.

## Phase 7 - Verify and report HPC setup

On the target, work outside the checkout with the chosen environment active. Set `CONFIG_PATH` to the reported config path and repeat the anchored scan:

```bash
cd /tmp
CONFIG_PATH="/scratch/myproject/config.yaml"
grep -cE '^[[:space:]]*executable_path: "/path/to/your/' "$CONFIG_PATH"  # expect 0
```

Zero is expected for compiled apps. `python` and `julia` intentionally have no executable placeholder.

Verify the selected config, apps, and activation states with the reported paths. Replace the example paths before running this Python:

```python
import yaml
from parslbox.api import ParslBox
from parslbox.commands.helpers.submit_helpers import summarize_python_env_setup

config_path = "/scratch/myproject/config.yaml"
db_path = "/scratch/myproject/job_database_pbx.db"
pbx = ParslBox(config_path=config_path, db_path=db_path)
print(pbx.available_apps())

with open(config_path) as handle:
    cfg = yaml.safe_load(handle)
known = {s['name'] for s in ParslBox.available_systems() if s['scheduler'] is not None}
for name in sorted(known & set(cfg)):
    block = cfg[name].get("pbx_python_env_setup")
    print(name, summarize_python_env_setup(block, name)["state"])
```

The constructor requires an existing config and can initialize a missing database. Confirm both reported paths before running it. `available_apps()` reports built-in and custom apps from the selected config. Every selected HPC system should print `configured`. The filter excludes `local`, which intentionally has no `pbx_python_env_setup`. An `unconfigured` HPC result returns to Phase 4.

Run `pbx ls` with `PBX_DB_PATH` and `PBX_CONFIG_PATH` set to the reported database and config files to confirm access. After successful direct submission, `pbx qsub` and `pbx sbatch` warn about an unconfigured block only after the job is queued. Globus authoring submission instead advises checking the HPC config.

Checks on the authoring machine cannot validate a config written for another HPC machine. Give the user their chosen copy method and ask them to run the checks on HPC. Before copying, confirm the destination directory exists and the user approves replacing any config there. An optional user-run example is:

```bash
CONFIG_PATH="/scratch/myproject/config.yaml"
REMOTE_USER="user"
REMOTE_HOST="hpc.example.org"
scp "$CONFIG_PATH" "${REMOTE_USER}@${REMOTE_HOST}:~/.parslbox/config.yaml"
```

Report the config and database paths and name every unfilled value. For a confirmed project-local pair, show:

```bash
export PBX_CONFIG_PATH=/scratch/myproject
export PBX_DB_PATH=/scratch/myproject
```

Omit the block when default paths need no overrides. The user can choose to add these lines to their own shell profile for persistence. Do not edit that file.

Offer the next commands as a placeholder-only synopsis, not a runnable command:

```text
pbx add JOB_DIR --app APP --config SYSTEM
pbx qsub --config SYSTEM --job-name JOB --queue QUEUE --select SELECT --walltime WALLTIME
pbx sbatch --config SYSTEM --job-name JOB --queue PARTITION --select NODES --walltime WALLTIME
```

`--project/-A` is optional when the site does not require an account. The other shown submission flags are required. See [docs/commands.md](docs/commands.md) for resource forms and routing. For local jobs, use `pbx run --config local` and [docs/local-pc-workflow.md](docs/local-pc-workflow.md), not `qsub` or `sbatch`.

## Install the agent skills

Reading this file directly needs no skill installation. The `/pbx-setup` slash command exists only after the harness discovers the installed skill and completes its documented restart or reload.

The [skill installer](https://github.com/fbhuiyan2/parslbox/blob/develop/scripts/install-skills.sh) symlinks by default and supports `--list`, `--copy`, `--check`, `--uninstall`, `--harness claude,opencode`, and `--all`. It maps Claude to `~/.claude/skills/` and OpenCode to `~/.config/opencode/skills/`, and warns about possible duplicate loading from `~/.agents/skills/`. Confirm the directories scanned by the installed harness and keep skill names unique.
