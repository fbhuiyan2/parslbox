```
 ███████████                              ████  ███████████
▒▒███▒▒▒▒▒███                            ▒▒███ ▒▒███▒▒▒▒▒███
 ▒███    ▒███  ██████   ████████   █████  ▒███  ▒███    ▒███  ██████  █████ █████
 ▒██████████  ▒▒▒▒▒███ ▒▒███▒▒███ ███▒▒   ▒███  ▒██████████  ███▒▒███▒▒███ ▒▒███
 ▒███▒▒▒▒▒▒    ███████  ▒███ ▒▒▒ ▒▒█████  ▒███  ▒███▒▒▒▒▒███▒███ ▒███ ▒▒▒█████▒
 ▒███         ███▒▒███  ▒███      ▒▒▒▒███ ▒███  ▒███    ▒███▒███ ▒███  ███▒▒▒███
 █████       ▒▒████████ █████     ██████  █████ ███████████ ▒▒██████  █████ █████
▒▒▒▒▒         ▒▒▒▒▒▒▒▒ ▒▒▒▒▒     ▒▒▒▒▒▒  ▒▒▒▒▒ ▒▒▒▒▒▒▒▒▒▒▒   ▒▒▒▒▒▒  ▒▒▒▒▒ ▒▒▒▒▒
```

- **The ParslBox paper is now published in the SC26 proceedings!** [Read the paper](https://www.computer.org/csdl/proceedings-article/sc-w/2026/122100b051/2lkuEJhkUuc).
- For a quick visual overview, check out the [ParslBox poster from SC26](https://sc26.conference-program.com/presentation/?id=rpost190&sess=sess313).

ParslBox manages multi-application workflows on PBS and SLURM clusters and directly on Linux, Windows Subsystem for Linux (WSL), and macOS workstations. It registers job directories in SQLite, packs HPC jobs onto an allocation, tracks dependencies and status, and provides a CLI (`pbx`), a Python API, and an MCP server.

Built-in apps include LAMMPS, VASP, ORCA, GROMACS, Quantum ESPRESSO, Python, and Julia. Custom apps can be registered in `config.yaml`.

Watch the [quick demo](https://www.youtube.com/watch?v=DOu2VRQMVRU).

## Using an AI agent?

Ask it to set up ParslBox:

> Clone https://github.com/fbhuiyan2/parslbox.git and set it up for me.

The agent reads [`AGENTS.md`](AGENTS.md), then follows [`skills/pbx-setup/SKILL.md`](skills/pbx-setup/SKILL.md). The skills can be read directly from the clone. They do not need to be installed first.

## Highlights

- **Persistent job database:** SQLite stores paths, resources, dependencies, tags, and status across sessions. `PBX_DB_PATH` selects an isolated database.
- **Job lifecycle:** add, update, filter, remove, and run jobs with explicit parent IDs or the current registration-time `parent_tag` lookup.
- **Resource-aware HPC execution:** pack sub-node CPU/GPU jobs, allocate exclusive nodes for multi-node MPI jobs, and assign per-rank CPU/GPU resources.
- **Scheduler support:** `pbx qsub` for PBS and `pbx sbatch` for SLURM, with `--sched-opts` for additional directives.
- **Dynamic discovery:** `--dynamic` is the default. Each dispatch pass re-queries for matching `Ready`/`Restart` jobs, so jobs added or re-queued during a run can be picked up. Atomic claims let multiple dynamic runs share one database. `--static` claims the initial runnable set once.
- **HPC self-respawn chains:** `--respawn N` enables HPC walltime chain handling. A positive counter marks running jobs `Restart` and submits another link only when the resubmission gate passes. Zero marks running jobs `Failed` and permits no further link. Each app's `restart()` hook runs when a `Restart` job reaches dispatch. See [`docs/pbx-run-details.md`](docs/pbx-run-details.md).
- **Script-driven status:** Python and Julia jobs report `Done` or `Failed` through `PBX_JOB_STATUS_REPORT`; Python scripts can use `report_status()`.
- **Remote projects:** `pbx remote` authors jobs on one machine and submits them on an HPC machine over Globus Compute. The database stores remote paths from the first row. See [`docs/remote-workflow.md`](docs/remote-workflow.md).
- **Python and agent interfaces:** the Python API and MCP tools call the same shared helpers as the CLI.

## Installation

Requirements:

- Python >= 3.11, < 3.14
- Parsl >= 2025.9.8, < 2027.0.0

Clone the repository:

```bash
git clone https://github.com/fbhuiyan2/parslbox.git
cd parslbox
```

The examples use Poetry and the committed `poetry.lock`. pip alternatives are included below.

> **Deactivate conda first if it is active.** With conda active, including `base`, Poetry can ignore the virtualenv you created and install into its own environment under `~/.cache/pypoetry/virtualenvs/`. Then `pbx` may not land on your `PATH`. Run `conda deactivate` until `$CONDA_PREFIX` is empty in an interactive shell, or use the conda instructions below. Agents should follow the non-interactive `env -u CONDA_PREFIX` procedure in [`skills/pbx-setup/SKILL.md`](skills/pbx-setup/SKILL.md).

### conda

```bash
conda create -n parslbox python=3.11.9
conda activate parslbox
pip install poetry
poetry install                          # core dependencies
# poetry install --extras "simulation"  # + ase, pymatgen
# poetry install --extras "agentic"     # + uvicorn, mcp, pydantic
# poetry install --extras "remote"      # + globus-compute-sdk, globus-sdk
# poetry install --extras "simulation agentic"
# poetry install --all-extras
```

<details><summary>Or with pip</summary>

```bash
pip install .                         # core
# pip install ".[simulation]"
# pip install ".[agentic]"
# pip install ".[remote]"
# pip install ".[simulation,agentic]"
# pip install ".[all]"
```
</details>

### Python venv

```bash
# Confirm a suitable Python is on PATH:
#   which python           # or `which python3.11`
#   python --version       # should be >= 3.11, < 3.14
python3.11 -m venv .venv
source .venv/bin/activate
pip install poetry
poetry install                          # same extras options as above
```

<details><summary>Or with pip</summary>

```bash
pip install .                         # same extras options as above
```
</details>

### uv

```bash
uv venv -p 3.11.9 .uvenv
source .uvenv/bin/activate
uv pip install poetry
poetry install                          # same extras options as above
```

<details><summary>Or with uv pip</summary>

```bash
uv pip install .                      # same extras options as above
```
</details>

### Setup

Run `pbx config` to create a configuration file. A generated file is a scaffold. Fill in each HPC target's `pbx_python_env_setup` and each compiled app's `executable_path` before submitting HPC jobs. See [`docs/config-file.md`](docs/config-file.md) and [`skills/pbx-setup/SKILL.md`](skills/pbx-setup/SKILL.md).

For a laptop or workstation, follow the [local PC workflow](docs/local-pc-workflow.md) for isolated setup, CPU and GPU job registration, previews, and direct execution.

## Quick Start

The examples below use HPC profiles.

Add jobs:

```bash
# One LAMMPS job
pbx add /path/to/sim --app lammps-kk --config polaris --ngpus 2 --tag run1

# Every subdirectory in the current folder as a VASP job
pbx add all --app vasp --config polaris --tag ManyVaspCalc

# A Python script with arguments and an environment file
pbx add /path/to/analysis --app python --config polaris --input plot.py \
  --args "--mode gpu --output-prefix test" --envfile env_setup.sh

# Explicit resources and parent IDs
pbx add /path/to/calc --app vasp --config polaris --nnodes 1 --nocc 0.5 \
  --parents "10 11" --tag stage2

# Add currently Done jobs with this tag as parents
pbx add /path/to/calc2 --app vasp --config polaris --parent-tag stage1
```

`--parent-tag` currently resolves only jobs already marked `Done` at registration. It does not wait for pending jobs with that tag or add later completions; if no matching `Done` jobs exist, pbx warns and adds no tag-derived parents. The CLI and MCP help text describes a broader contract that is not implemented. Use explicit `--parents` IDs for pending dependencies.

Submit through PBS or SLURM:

```bash
# Short flags
pbx qsub -c sophia -N myrun -q gpu --select 2 -T 90 -A myproject -a lammps-kk -t production
pbx sbatch -c perlmutter-gpu -N myrun -q regular --select 2 -T 90 -A myproject -a lammps-kk -t production

# Long flags
pbx qsub --config sophia --job-name myrun --queue gpu --select 2 --walltime 90 --project myproject --apps lammps-kk --tags production
pbx sbatch --config perlmutter-gpu --job-name myrun --queue regular --select 2 --walltime 90 --project myproject --apps lammps-kk --tags production

# Quote tag globs to prevent shell expansion
pbx qsub -c sophia -N myrun -q gpu --select 2 -T 90 -A myproject -a lammps-kk -t '*nomix,prod-run'

# Request up to 3 additional links, subject to the resubmission gate
pbx qsub -c sophia -N sweep -q gpu --select 4 -T 4h -A myproject -a lammps-kk -t sweep \
  --respawn 3
```

`--project/-A` is optional when the site does not require an account. After successful direct submission, pbx prints the resolved executable and environment block for each matched app, plus the `pbx qdel` or `pbx scancel` command for cancellation. Globus authoring submission instead advises checking app executables and environment blocks in the HPC `config.yaml`.

For a small end-to-end test, use [`job_test/create_test_jobs.py`](job_test/create_test_jobs.py) and the [example below](#example-usage).

## Supported Applications

Built-in identifiers are `lammps-kk`, `lammps`, `gromacs`, `qe`, `vasp`, `orca`, `python`, and `julia`. Custom apps register through `config.yaml`.

See [`docs/apps.md`](docs/apps.md) for input requirements, success checks, app-specific limits, status reporting, and custom-app templates.

## Supported systems

ParslBox ships 26 HPC system configs plus the `local` profile. Frequently used HPC examples include:

| System | Scheduler | GPUs/Node | GPU Type | Cores/Node | MPI Backend |
|---|---|---:|---|---:|---|
| **aurora-gpu** | PBS | 6 | Intel Max 1550 | 208 | MPICH |
| **aurora-tile** | PBS | 12 (6x2 tiles) | Intel Max 1550 | 208 | MPICH |
| **polaris** | PBS | 4 | NVIDIA A100 | 64 | MPICH |
| **perlmutter-gpu** | SLURM | 4 | NVIDIA A100 | 128 | srun |
| **perlmutter-cpu** | SLURM | 0 | CPU-only | 128 | srun |
| **kestrel-gpu** | SLURM | 4 | NVIDIA H100 | 128 | srun |
| **kestrel-cpu** | SLURM | 0 | CPU-only | 104 | srun |

The `local` profile runs one-node jobs directly on Linux, WSL, and macOS. See [`docs/hpc-systems.md`](docs/hpc-systems.md#local-profile) for capacity, backend, launcher, and device-visibility limits.

See [`docs/hpc-systems.md`](docs/hpc-systems.md) for the full HPC list, untested-config caveats, and the steps for adding a system. Launcher variants such as `perlmutter-gpu-srun` and `aurora-tile` use different Parsl manager placement. Their config classes, not a universal scaling guarantee, define that behavior.

## Programmatic API (Python)

```python
from parslbox.api import ParslBox

pbx = ParslBox()  # uses the default database and config
```

Common methods include:

- `add_jobs(paths, app, config, ...)`
- `update_jobs(job_ids, ...)`
- `list_jobs(...)` and `filter_jobs(...)`
- `get_job(job_id)` and `get_jobs_by_ids(ids)`
- `remove_job`, `remove_jobs`, and `remove_all_jobs`
- `resource_requirements(system, job_ids=None)`
- `command_lines(system, job_ids=None)`
- `qsub(...)`, `sbatch(...)`, `qdel(...)`, and `scancel(...)`
- `local_init(...)`, `local_status(...)`, `local_push(...)`, and `local_pull(...)`
- `run(config="local", ...)`

`run()` supports only `config="local"` and blocks while jobs execute on the current host. HPC execution still uses `pbx run` inside an allocation.

The full method reference is in [`docs/api-details.md`](docs/api-details.md). The standalone agent index is [`skills/parslbox-api/SKILL.md`](skills/parslbox-api/SKILL.md).

## Agentic usage

ParslBox includes an MCP server and three agent skills: `parslbox-cli`, `parslbox-api`, and `pbx-setup`. Install MCP dependencies with:

```bash
pip install ".[agentic]"
```

See [`docs/agentic_usage.md`](docs/agentic_usage.md) for server modes, Claude Code and OpenCode configuration, skill installation, database selection, timeouts, and batching practices.

## Commands Overview

See [`docs/commands.md`](docs/commands.md) for every `pbx` subcommand, flag, default, and failure mode. The standalone CLI index is [`skills/parslbox-cli/SKILL.md`](skills/parslbox-cli/SKILL.md).

## Running on a remote machine

`pbx remote` turns a directory into a project whose database stores the paths jobs will have on the HPC machine:

```bash
mkdir ~/work/proj1 && cd ~/work/proj1
pbx remote init                                     # prints the export line to run
export PBX_DB_PATH="$PWD/job_database_pbx-local.db"

mkdir run_a
cp /path/to/parslbox/job_test/hello_affinity.py run_a/run.py
pbx add run_a -a python -c aurora-gpu -i run.py -e pass
pbx qsub -c aurora-gpu -N run1 -q debug --select 1 -T 30 -A myproject
pbx remote status                                   # compare both copies and check the endpoint
pbx remote pull                                     # bring database progress back
```

The copy uses the supplied affinity script; replace `/path/to/parslbox` with your checkout. Before submission, the corresponding `<remote_root>/run_a/run.py` must exist on HPC. Copy the job directory there first, or configure Transfer and add `--push-dirs` to `pbx qsub`. Database synchronization alone does not copy inputs.

Install the `remote` extra on the authoring machine and run a Globus Compute endpoint on the HPC machine. Update ParslBox in the authoring, endpoint, and any separate direct-submission environments.

Submission routing depends on the selected database:

- A valid authoring `.pbxlocal.yaml` pushes the database, submits through Globus Compute, and pulls the database back. Each push writes or refreshes `.pbxremote.yaml` beside the HPC database.
- A valid HPC `.pbxremote.yaml` or no marker submits directly and therefore needs scheduler access on that machine.
- An invalid destination marker refuses submission. A valid HPC marker takes precedence over a stray authoring marker and emits a warning.
- The CLI command is `pbx remote` only. `--no-local` and the Python/MCP `no_local` argument were removed. The Python/MCP `local_*` method and tool names are unchanged.
- The `local` profile is separate from `pbx remote` authoring projects. It uses an ordinary workstation database without project markers. Remote workflows still require an HPC scheduler for execution.

See [`docs/remote-workflow.md`](docs/remote-workflow.md) for setup, directory transfers, sync conflicts, and failure recovery.

## Environment variables

Common pbx shell environment variables include the following. Set them with `export`, not inside `config.yaml`.

| Variable | Purpose | Default when unset |
|---|---|---|
| `PBX_CONFIG_PATH` | Location of `config.yaml` | `~/.parslbox/config.yaml` |
| `PBX_DB_PATH` | Location of the SQLite job database | `~/.parslbox/job_database_pbx.db` |
| `PBX_RUN_DELAY` | Seconds to sleep between consecutive job dispatches | `0.2`; increase it if rapid `srun` calls overload `slurmctld` |
| `PBX_GLOBUS_CLIENT_ID` | Native App client ID for Globus Transfer | Unset; needed only for directory transfers |

```bash
export PBX_CONFIG_PATH=/scratch/mycfgs                # dir -> <dir>/config.yaml
export PBX_DB_PATH=/scratch/mydbs                     # dir -> <dir>/job_database_pbx.db
export PBX_RUN_DELAY=0.5
```

Add the same lines to your shell profile for persistence.

### Path forms

`PBX_DB_PATH` and `PBX_CONFIG_PATH` must be absolute. `~` is expanded. Relative paths are rejected because a batch allocation could resolve them against a different working directory.

```bash
export PBX_DB_PATH=$(pwd)                             # current dir -> <cwd>/job_database_pbx.db
export PBX_DB_PATH=/path/to/project/dir               # dir -> <dir>/job_database_pbx.db
export PBX_DB_PATH=/path/to/project/mydb.db           # explicit .db file
export PBX_DB_PATH=./mydb.db                          # error: must be absolute
```

`PBX_CONFIG_PATH` accepts a directory or a `.yml`/`.yaml` file. A directory receives the default filename shown above. For CLI commands, a `PBX_DB_PATH` directory receives `job_database_pbx.db`; marked remote projects refuse that wrong filename and require the explicit `job_database_pbx-local.db` path. Only MCP `use_database` resolves a marked project directory directly to the `-local.db` file.

### Propagation and run directory

Direct submission writes the selected `PBX_DB_PATH` and `PBX_CONFIG_PATH` into `submit.sh` and forwards `PBX_RUN_DELAY` when it is set. Authoring submission uses the HPC database and remote config instead. `PBX_GLOBUS_CLIENT_ID` is used by the local Transfer client and is not needed inside the allocation.

For direct submission, the default run directory is `~/.parslbox/runs/<timestamp>/`. Override it with `--rundir /custom/path` on `pbx qsub` or `pbx sbatch`. Authoring submission instead defaults to `<remote_root>/pbx_runs/<timestamp>/`; see the [remote workflow](docs/remote-workflow.md#submit-from-the-authoring-copy). `pbx run` accepts both `--rundir` and the older `--run-dir` spelling.

## Resource Manager

- Single-node GPU jobs can share a node with explicit GPU assignments.
- CPU-only jobs use `--nocc` for fractional node occupancy.
- Multi-node jobs receive exclusive free nodes and an MPI hostlist.
- Dependencies dispatch after parents reach `Done` or `Warning` and resources become available.
- Node health tracking counts distinct jobs with node-suspicious failures before quarantine. One job cannot quarantine a node by itself.

See [`parslbox/resource_manager/README.md`](parslbox/resource_manager/README.md) for rank distribution, MPI binding, overrides, and the untested SLURM shared-allocation caveats.

## Job Lifecycle

The main statuses are `Ready`, `Submitted`, `Running`, `Done`, `Failed`, `Killed`, `Restart`, `Resubmitted`, and `Warning`.

For HPC runs, `Submitted` and `Resubmitted` are claimed states. An orchestrator atomically claims `Ready -> Submitted` or `Restart -> Resubmitted` and stamps its batch ID. Claimed jobs that never start return to `Ready` or `Restart` during shutdown. Without respawn, a job observed as `Running` becomes `Killed` at ordinary walltime expiry or external cancellation. With a positive respawn counter, walltime marks running jobs `Restart`; with zero, it marks them `Failed`. External cancellation attempts `Killed` and does not continue the signaled orchestrator's chain.

`Restart` invokes the app's `restart()` hook at dispatch, whether the status came from `pbx update` or a respawn chain. Apps without a restart implementation mark the job `Failed`.

See [`docs/pbx-run-details.md`](docs/pbx-run-details.md) for walltime, cancellation, restart, and respawn behavior.

## Example usage

### First-time test drive (`job_test/`)

```bash
cd job_test
CONFIG_NAME="polaris"
QUEUE="prod"
SELECT="2:ncpus=64:ngpus=4"
PROJECT="myproject"

python create_test_jobs.py "$CONFIG_NAME" --python hello_affinity.py 3 --tag firstrun
pbx ls -t firstrun
pbx qsub -c "$CONFIG_NAME" -N firstrun -q "$QUEUE" \
  --select "$SELECT" -T 15 -A "$PROJECT" -t firstrun
```

Here the generator creates three Python jobs under `job_test/tests/python/` with single-GPU, multi-GPU, and one- or two-node shapes. One node does not fit every generated shape. This two-node Polaris example accommodates the largest shape; replace the settings for your system and queue. For SLURM, use a partition and a node count such as `SELECT="2"`. `-A` is optional when the site does not require an account.

[`hello_affinity.py`](job_test/hello_affinity.py) prints per-rank CPU/GPU affinity and reports success. The generator also supports LAMMPS, Julia, and VASP. See [`job_test/README.md`](job_test/README.md) and `python create_test_jobs.py --help`.

### Larger workflows (`examples/`)

- [`examples/strong_scaling/`](examples/strong_scaling/) creates and analyzes LAMMPS strong-scaling jobs.
- [`examples/weak_scaling/`](examples/weak_scaling/) replicates a small LAMMPS structure for weak-scaling jobs.
- [`examples/chemgraph_parslbox_example/`](examples/chemgraph_parslbox_example/) connects ChemGraph to the MCP server over HTTP.

Each directory has its own README. Check its commands against the checked-in scripts before running a workflow.

## Contributing

Issues and PRs are welcome at <https://github.com/fbhuiyan2/parslbox/issues>.

## License and credit

Author and developer: Fakhrul Hasan Bhuiyan

Copyright Argonne UChicago LLC, 2026. All rights reserved.

Manuscript supporting materials are indexed in [`paper/README.md`](paper/README.md).
