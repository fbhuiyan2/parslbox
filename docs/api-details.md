# ParslBox Python API

`parslbox.api.ParslBox` is the programmatic entry point. It delegates to the same core helpers as the CLI and MCP server, with Python-specific arguments, return values, and exceptions.

## Construction and paths

```python
from parslbox.api import ParslBox

pbx = ParslBox()
pbx = ParslBox(
    db_path="/absolute/path/job_database_pbx.db",
    config_path="/absolute/path/config.yaml",
)
```

The constructor requires an existing config file and initializes an ordinary database when it is missing. Run `pbx config` first or use `ParslBox.create_config(...)`. It checks the database filename when either project marker is beside the selected database and validates an HPC `.pbxremote.yaml` destination before database initialization. It does not fully validate an authoring `.pbxlocal.yaml` location at construction. A missing HPC database is not created by the constructor.

`db_path` and `config_path` select the instance's database and config. Local registration, previews, and `run()` use those same instance paths on the current host. Use an ordinary workstation DB without remote-project markers, not a remote-authoring or endpoint DB. Direct HPC submission validates against those files and writes both paths into `submit.sh`. Authoring-project submission instead uses the HPC database and the recorded `remote_config`; when that is unset, the endpoint uses its existing `PBX_CONFIG_PATH` or default config. Both explicit paths must be absolute. Relative paths are rejected because an allocation can resolve them against a different working directory.

`PBX_DB_PATH` and `PBX_CONFIG_PATH` supply import-time defaults. Later environment changes do not rebind an existing instance. Pass explicit paths when one process targets multiple projects.

## Exceptions

```python
from parslbox.api import ParslBoxError, ValidationError, JobNotFoundError
```

- `ParslBoxError` is the API base class.
- `ValidationError` covers invalid arguments, unknown apps or systems, unmatched submission tags, empty runnable selections, and expected local-project sync failures.
- `JobNotFoundError` reports a missing `get_job()` ID.
- `ProjectFileError` and `WrongDatabaseName` come from `parslbox.local.project`. They report invalid project markers or a database filename that does not match the selected project.

## Method index

| Method | Purpose |
|---|---|
| `create_config(path, systems, apps=None, force=False)` | Write a config and initialize its database without prompts. |
| `available_systems()` | List registered systems and capacity metadata without probing `local` hardware. |
| `builtin_apps()` | List built-in app identifiers. |
| `available_apps()` | List built-in and custom apps for this config. |
| `add_jobs(paths, app, config, ...)` | Register job directories. |
| `update_jobs(job_ids, ...)` | Change fields and dependencies. |
| `list_jobs(...)` | Return full job rows. |
| `filter_jobs(...)` | Return matching IDs with include and exclude filters. |
| `get_job(job_id)` | Return one row or raise `JobNotFoundError`. |
| `get_jobs_by_ids(job_ids)` | Return existing rows in ascending ID order. |
| `remove_job(job_id)` | Remove one row and return a Boolean. |
| `remove_jobs(job_ids)` | Remove many rows atomically. |
| `remove_all_jobs()` | Remove every row and return the count. |
| `resource_requirements(system, job_ids=None)` | Estimate HPC nodes or check individual `local` resource fit without submitting. |
| `command_lines(system, job_ids=None)` | Build read-only HPC or `local` launch previews without submitting. |
| `qsub(...)` | Generate and submit a PBS batch. |
| `sbatch(...)` | Generate and submit a SLURM batch. |
| `qdel(jobid, grace=30)` | Cancel PBS with a grace period and reconciliation. |
| `scancel(jobid, grace=30)` | Cancel SLURM with a grace period and reconciliation. |
| `local_init(...)` | Create or adopt an authoring project. |
| `local_status(check_remote=True)` | Report project drift and endpoint health. |
| `local_push(...)` | Push the authoring database and optional directories. |
| `local_pull(force=False)` | Pull the HPC database over the authoring copy. |
| `run(config, run_dir=None, apps=None, tags=None, retries=0, walltime_seconds=None, dynamic=True, loglevel="info")` | Run `local` jobs on this host and block until the runner exits. |

## Configuration and discovery

### `create_config`

```python
result = ParslBox.create_config(
    "/home/me/.parslbox",
    systems=["polaris", "crux"],
    apps=["lammps-kk", "vasp"],
)
```

`path` and `systems` are required. `path` is a directory, with `.` and `~` supported. `apps=None` or an empty list selects `["python"]`. Names are validated before files are written.

`systems` accepts `local` alone or alongside HPC names. Local blocks omit scheduler, batch, and module setup boilerplate and default apps to `launcher: direct`. Mixed configs preserve the existing HPC blocks. Normal app executable and environment settings still apply. Discovery and config generation do not probe local hardware. See [config-file.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/config-file.md#local-profile) and the [local PC workflow](local-pc-workflow.md).

An existing config raises `ValidationError` unless `force=True`. The force path renames it to `config.yaml.backup.<timestamp>` and reports the backup in `backed_up`; it does not delete the old file.

The result contains `config_path`, `db_path`, `db_from_env`, `config_env_var`, `systems_selected`, `apps_selected`, and `backed_up`. Database creation is independent of the config directory. It uses `PBX_DB_PATH` when set and `~/.parslbox` otherwise. An existing database is left unchanged.

### Discovery methods

`available_systems()` and `builtin_apps()` are static methods and need no config file. The former returns dictionaries with `name`, `scheduler`, `cores_per_node`, `gpus_per_node`, `gpu_type`, and `mpi_backend`. HPC registry values are static. CPU-only HPC systems report zero GPUs and `gpu_type=None`.

The `local` entry reports `scheduler=None` and `cores_per_node`, `gpus_per_node`, and `gpu_type` as `None`. Local capacities are dynamic. API and MCP discovery do not probe the host. Registration, sizing, previews, and execution detect hardware only when those operations need it.

`available_apps()` is an instance method. It returns `{"builtin": [...], "custom": [...]}` using the instance's `config_path`. Custom apps come from `custom_apps` in that file. Built-in names take precedence over conflicting custom names.

## Job registration and updates

### `add_jobs`

```python
job_ids, failures, msg_log = pbx.add_jobs(
    paths=["/scratch/sim1", "/scratch/sim2"],
    app="lammps-kk",
    config="polaris",
    input_file="in.lammps",
    ngpus=2,
    nnodes=1,
    tag="film-bulk",
)
```

The full signature accepts `paths`, `app`, `config`, `tag=None`, `input_file=None`, `ngpus=0`, `nnodes=1`, `node_occupancy=None`, `ranks_per_node=None`, `mpi_opts=None`, `env_file=None`, `parents=None`, `parent_tag=None`, `status="Ready"`, and `app_args=None`.

The return value is `(successful_ids, failures, msg_log)`. `failures` contains `(path, error)` tuples for per-path failures. `msg_log` contains `warnings` and `info` lists. Validation errors can still raise instead of returning a partial result.

`parents` is a list of integer IDs. ID ranges are a CLI convention, not an `add_jobs()` argument. `parent_tag` currently adds only jobs already marked `Done` at registration as parent IDs. It does not enroll pending jobs with that tag or add later completions. When no matching `Done` jobs exist, it returns a warning and adds no tag-derived parents. The CLI and MCP descriptions are broader than the implementation. Use explicit `parents` IDs for pending dependencies. `app_args` appends to the resolved input, including a default input. It is ignored when the app resolves to no input, so an explicit `input_file` is not universally required.

Resource validation is shared with the CLI. Multi-node jobs receive whole nodes. A single-node GPU-system job can receive all GPUs when neither `ngpus` nor `node_occupancy` is supplied. Do not combine positive `ngpus` with CPU occupancy. See [commands.md](commands.md#pbx-add) for the command-line forms and examples.

For `config="local"`, exactly one node is allowed. Positive `ngpus` requests a GPU budget. Any supplied positive `node_occupancy`, or CLI `--nocc`, selects CPU mode and controls admission rather than CPU affinity. Do not combine positive `ngpus` with CPU occupancy. With both omitted, no usable backend means full CPU and exactly one usable backend requests all its GPUs. Mixed backends require explicit CPU mode such as `node_occupancy=1.0`, with no GPU backend selection. A job requesting all GPUs reserves the full node and runs alone in the ParslBox queue.

### `update_jobs`

```python
updated, failures, msg_log = pbx.update_jobs(
    [101, 102],
    status="Restart",
    app_args="-var T 300",
)

pbx.update_jobs([200], add_deps=[10, 11], rm_deps=[7])
```

Only supplied fields change. The signature accepts `job_ids`, `status`, `tag`, `input_file`, `ngpus`, `env_file`, `nnodes`, `node_occupancy`, `ranks_per_node`, `add_deps`, `rm_deps`, and `app_args`, with optional values defaulting to `None`.

The return shape matches `add_jobs()`, except failures contain `(job_id, error)` tuples. Dependency changes are validated and circular references are rejected. `app_args` rebuilds each `in_file` from its base script and replaces earlier arguments.

Unlike `add_jobs()`, `update_jobs()` does not apply the usable-core upper bound to `ranks_per_node` and does not return the corresponding sharing warning.

## Queries and removal

### `list_jobs` and `filter_jobs`

```python
rows = pbx.list_jobs(status="Ready", app="lammps-kk", limit=20)
last = pbx.list_jobs(limit=-20)
ids = pbx.filter_jobs(status="Ready", tag="prod*", exclude_tag="prod-test")
```

`list_jobs()` accepts `status`, `app`, `tag`, `path`, `in_file`, `num_nodes`, and `limit`. Status, app, and node count are exact filters. Path and input file use substring matching. Tag values support `*` globs as well as exact matches.

`limit=N` keeps the first N rows and `limit=-N` keeps the last N. Omitting it returns every row. `limit=0` raises `ValidationError`.

`filter_jobs()` accepts the same include filters plus `exclude_status`, `exclude_app`, and `exclude_tag`, and returns only IDs. Exclusions are applied after the include query. A wildcard tag exclusion does not remove untagged jobs.

### `get_job` and `get_jobs_by_ids`

`get_job(job_id)` returns one dictionary or raises `JobNotFoundError`. `get_jobs_by_ids(job_ids)` returns existing rows in ascending job ID order and silently omits missing IDs. An empty ID list returns `[]`.

### Removal methods

```python
ok = pbx.remove_job(42)          # False when the ID is absent
count = pbx.remove_jobs([10, 11])
count = pbx.remove_all_jobs()
```

`remove_jobs()` is all-or-nothing. A missing ID raises `ValidationError`, removes nothing, and names the missing IDs in range notation. `remove_job()` retains the singular Boolean contract. `remove_all_jobs()` returns the number of deleted rows.

## Read-only analyses

`resource_requirements(system, job_ids=None)` implements the data behind `pbx info --req`. For HPC systems, it returns `system`, `gpus_per_node`, `cores_per_node`, `schedulable`, `skipped`, and `gpu`, `cpu`, and `total` blocks when applicable. Only `Ready` and `Restart` jobs are sized. Other statuses are counted under `skipped`.

For `system="local"`, the result also contains `local_hardware`, `fits`, and `incompatible`. The inventory reports each GPU backend separately. Local sizing checks individual resource compatibility rather than HPC node packing and is not proof that a job can run. Capacity reflects the process calling the method. MCP `get_resource_requirements` measures the MCP server process, not the client. CPU capacity is the visible logical CPU count. Sizing does not assign devices. See [hpc-systems.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/hpc-systems.md#local-profile) for probes and platform-specific limits.

`command_lines(system, job_ids=None)` uses the same preview builder as `pbx info --cmdline` and MCP `get_command_lines` for HPC and `local` systems. It returns the `system` and `jobs` structure, with each `jobs` row containing `job_id`, `app`, `resources`, `command`, and `error`. It previews every supplied job, regardless of status. The optional top-level `notes` key contains a list of strings and appears only for relevant Slurm previews. HPC hostnames are placeholders. Temporary HPC rankfiles and wrappers are removed before return, so their paths are not durable artifacts.

Slurm previews render each job independently against synthetic profile capacity. They do not reproduce cross-job packing, runtime binding, or the actual Slurm grant. An exact native `srun` preview omits `--mem` when `<app>.<system>.slurm_step_memory_mib` is unset because runtime derives the request from the actual grant. A positive integer override adds a numeric `--mem` value in MiB. Without an override, `notes` contains a separate step-memory note.

Local previews build a command and runtime mask for an idle host. They can fail to predict which GPU is free at actual dispatch and do not reproduce environment-file or hook orchestration. MCP local previews measure and render on the server host. Neither analysis method submits work or changes the database. An unknown system raises `ValidationError`.

## PBS and SLURM submission

```python
result = pbx.qsub(
    config="polaris",
    job_name="prod-run",
    queue="prod",
    select="4",
    walltime="4.25h",
    project="MYPROJ",
    apps=["lammps-kk"],
    tags=["prod-*"],
    retries=1,
    dynamic=True,
)
```

`qsub()` and `sbatch()` require `config`, `job_name`, `queue`, `select`, and `walltime`. `project=None` is optional. Other shared arguments are `rundir=None`, `apps=None`, `tags=None`, `retries=0`, `loglevel="info"`, `sched_opts=None`, `dynamic=True`, `respawn=None`, and `push_dirs=False`.

`config="local"` is rejected by `qsub()`, `sbatch()`, and their MCP submission tools because they are scheduler-submission interfaces. Use `run(config="local")` or `pbx run --config local` for workstation execution.

Python callers pass lists for `apps` and `tags`. The CLI accepts comma-separated strings. PBS `select` accepts a select specification. SLURM `select` is a node count and `queue` is a partition. Walltime defaults to minutes and accepts `h` and `d` suffixes.

For Slurm, one `sbatch()` batch can mix exact native `srun` steps, OpenMPI `mpirun`, MPICH `mpiexec`, and self-launching apps. PBX resolves launchers per job. Self-launching apps choose their own launch behavior, and the system/app configuration supplies the backend for prefix consumers. No special `sbatch()` submission argument is required.

Each `sched_opts` item is a complete directive line, including `#PBS` or `#SBATCH`. Matching template keys are overridden and new directives are appended.

Before submission, every literal tag or glob must match at least one tag in the selected database. After expansion, at least one matching `Ready` or `Restart` job must remain after the app and tag filters. Either failure raises `ValidationError` before scheduler submission. Dynamic runs use the resolved literal tags and do not expand the original glob again.

A successful result includes `success=True`, `job_id`, `rundir`, `submit_file`, `matched_jobs`, `resolved_tags`, `app_summary`, and `env_setup_summary`. It also includes `pbs_job_id` or `slurm_job_id`. `respawn_template_file` is present and is `None` when respawn is unset.

`app_summary` reports each matched app's executable and environment state. A missing top-level `<config_name>` system block raises `ValidationError` before scheduler submission.

A missing app block or app-specific `<config_name>` entry does not prevent submission, but execution can fail. In those cases, `app_summary` reports `no_app_block` or `no_system_entry`, respectively, and can leave the executable empty. Inspect this configuration summary before relying on the batch; it is not a live execution check.

A scheduler returning non-zero produces a result with `success=False` and an `error` field. Validation failures raise `ValidationError`. A missing scheduler executable is also reported as `ValidationError` with a command-not-found message.

### Respawn

`respawn=N` accepts a non-negative integer and generates `respawn_template.sh`. The counter decreases at each link. Positive values mark running jobs `Restart` at walltime and submit another link only when the resubmission gate passes. Zero permits the current link but no further resubmission and marks running jobs `Failed` at walltime. The gate does not control the `Restart` transition. `None` disables the chain. See [pbx-run-details.md](pbx-run-details.md) for shutdown, restart, and template rules.

### Submission routing

The selected database determines the route:

- A valid authoring `.pbxlocal.yaml` pushes the database, submits through Globus Compute, and pulls the database back. Each push writes or refreshes `.pbxremote.yaml` beside the HPC database.
- A valid HPC `.pbxremote.yaml` or no marker submits directly and requires scheduler access.
- An invalid destination marker refuses submission.
- A valid HPC marker overrides a stray authoring marker and reports a warning. Check `result.get("warnings", [])` or the `ValidationError` text.
- `push_dirs=True` additionally sends matching authoring-project directories through Globus Transfer before remote submission.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed. Python and MCP `local_*` names are unchanged. For older Python calls that passed `no_local` positionally, delete that argument and pass every following optional argument, including `push_dirs`, by keyword.

The `local` system profile is separate from remote-authoring projects. Remote execution still requires an HPC scheduler.

## HPC cancellation

`qdel(jobid, grace=30)` sends SIGTERM through `qsig`, waits, and then runs `qdel`. `scancel(jobid, grace=30)` uses `scancel --signal=TERM --batch` before the hard cancel.

The orchestrator can reconcile jobs during the grace period. Post-kill reconciliation repeats owner-scoped cleanup on a best-effort basis after either hard-kill outcome. External cancellation attempts `Running -> Killed`, `Submitted -> Ready`, and `Resubmitted -> Restart`; the signaled orchestrator does not continue its respawn chain.

Both methods return a dictionary. Success includes `success`, `jobid`, `grace`, and `reconciled_count`. Failure includes `success=False`, `jobid`, `stage`, `error`, and `reconciled_count`. Initial signal failure skips reconciliation. After successful signal delivery, a hard-kill error returns `success=False` from the API and shared helper, even when `reconciled_count=0`; the CLI instead warns and exits zero.

## Remote project methods

A local project contains `job_database_pbx-local.db` and `.pbxlocal.yaml`. Its database stores remote HPC paths from the first row. See [remote-workflow.md](remote-workflow.md) for the complete setup and recovery procedure.

### `local_init`

```python
bootstrap = ParslBox(db_path="/tmp/bootstrap.db")
result = bootstrap.local_init(
    directory="/home/you/work/proj1",
    remote_root="/lus/flare/projects/PROJ/you/proj1",
    compute_endpoint="bbe3ea0e-90c7-431a-87c8-77a201e2a567",
    remote_config="/home/you/.parslbox/config.yaml",
)
pbx = ParslBox(db_path=result["db_path"])
```

The constructor needs an existing config file, but it can initialize the bootstrap database when that database is missing. Bootstrap from outside the new project and construct a new instance with the returned `db_path`. `local_init()` does not rebind the existing instance.

The signature accepts `directory`, `remote_root`, `compute_endpoint=None`, `transfer_local=None`, `transfer_remote=None`, `transfer_remote_root=None`, `remote_config=None`, `nested_ok=False`, and `verify=False`. `remote_root` must be absolute. Nested projects require `nested_ok=True`.

The result reports `action` as `created`, `adopted`, or `existing`, plus `db_path`, `export_line`, roots, endpoint, and notes. Initialization writes files without network access. `verify=True` pings a configured Compute endpoint and adds `endpoint_check`; it is skipped when no endpoint is configured.

`local_init()` refuses both valid and invalid HPC destination copies, invalid half-deleted projects, populated databases without their project file, and misplaced authoring markers. Re-running at the valid recorded authoring root returns `existing` without changing project files.

### `local_status`, `local_push`, and `local_pull`

`local_status(check_remote=True)` changes neither database. `check_remote=False` stays offline. Its result includes `is_local_project` and, for a valid authoring project, roots, job count, export line, local and remote drift, endpoint reachability, and a recommendation when the sides disagree. Marker or location validation errors can return `is_local_project=False`, `misconfigured=True`, and `message` before any network call. For a valid project, an unreachable endpoint is reported as `reachable=False` rather than automatically raising.

`local_push(force=False, with_dirs=False, apps=None, tags=None, wait_for_dirs=True, sync_level="checksum")` pushes the database and refreshes the destination marker. `local_pull(force=False)` pulls the database back. Output files remain on HPC.

Push and pull compare `MAX(timestamp)` and `COUNT(*)` with the last sync and refuse to overwrite drift. There is no merge. `force=True` overrides drift guards, never a different database project identity.

`with_dirs=True` sends directories for matching `Ready` and `Restart` jobs, narrowed by `apps` and `tags`. Directory transfer needs both collection IDs and `PBX_GLOBUS_CLIENT_ID`. At the default batch size, each Transfer task contains up to 500 recursive items. `sync_level` accepts `exists`, `size`, `mtime`, or `checksum`. `wait_for_dirs=False` returns after task submission.

The first directory push detects and saves `transfer_remote_root`. Setting it in `local_init()` overrides detection and its validation check. Failure to resolve a collection prefix raises `ValidationError` with the attempted paths.

## `run`

```text
run(config, run_dir=None, apps=None, tags=None, retries=0,
    walltime_seconds=None, dynamic=True, loglevel="info")
```

`config` must be `"local"`. Other profiles raise `NotImplementedError` and direct the caller to `pbx run` inside an HPC allocation. The method uses this instance's `db_path` and `config_path`, starts an isolated local runner, and blocks until that runner exits. Registered application code executes on the current host. `apps` and `tags` are optional lists of filters. `run_dir` selects the log directory. Local walltime is optional, positive when supplied, and checked at checkpoints rather than enforced as a hard deadline. See [pbx-run-details.md](pbx-run-details.md#local-workstation-runs).

```python
result = pbx.run(
    config="local",
    tags=["local-cpu-demo"],
    run_dir="/absolute/path/to/run",
)
```

The returned dictionary contains the following fields.

| Field | Meaning |
|---|---|
| `run_id` | Unique `local_<uuid>` owner ID for the run |
| `run_dir` | Run directory as a string |
| `statuses` | Status counts for rows carrying this run's owner ID |
| `interrupted` | Whether a checkpoint stopped the run |
| `reason` | Recorded stop reason, or `None` |
| `signal` | Received signal number, or `None` |

A caller or request timeout does not guarantee cancellation. Inspect job statuses and `log.pbx` before retrying. Local execution requires an ordinary workstation database without remote-project markers.
