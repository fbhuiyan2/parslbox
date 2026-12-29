---
name: parslbox-api
description: Help with the ParslBox Python API (`from parslbox.api import ParslBox`), including job add/list/filter/update/remove, scheduler submission (qsub/sbatch), cancellation (qdel/scancel), local config, previews, and execution, and local-to-remote projects (local_init/status/push/pull). Use when the user writes or debugs Python code that imports `parslbox`, instantiates `ParslBox()`, or wraps pbx in their own scripts. Do NOT use for `pbx` shell command questions, which go to parslbox-cli.
---

# ParslBox Python API

Authoritative reference: [docs/api-details.md](docs/api-details.md). The skill is a short index for method selection and safety checks. For workstation setup and execution, follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md).

## Entry point

```python
from parslbox.api import ParslBox

pbx = ParslBox()  # default config and database
pbx = ParslBox(config_path="/abs/config.yaml", db_path="/abs/jobs.db")
```

`ParslBox()` requires an existing config file and creates an ordinary database if needed. Run `pbx config` first or call `ParslBox.create_config(...)`. Both explicit paths must be absolute and select the instance's database and config. Only direct HPC submission writes those instance paths into the generated `submit.sh`. Authoring submission uses the HPC database and `remote_config`, falling back to the endpoint's existing `PBX_CONFIG_PATH` or default config. The constructor checks the database filename beside either marker and validates an HPC destination marker, not the full authoring location.

`PBX_DB_PATH` and `PBX_CONFIG_PATH` supply import-time defaults. Changing the environment later in the process does not rebind an instance. Pass explicit paths when one process targets multiple projects. An explicit `config_path` also controls custom-app resolution.

## Methods at a glance

| Method | Returns | Purpose |
|---|---|---|
| `create_config(path, systems, apps=None, force=False)` | `dict` | Write a config without prompts. The staticmethod works before an instance exists. `apps=None` selects `["python"]`. It also initializes the database at `PBX_DB_PATH` or `~/.parslbox`, not beside the config. `force=True` renames an existing config to `config.yaml.backup.<timestamp>`. |
| `available_systems()` | `List[dict]` | List system names and hardware. The staticmethod needs no config file. |
| `builtin_apps()` | `List[str]` | List built-in app identifiers. The staticmethod needs no config file. |
| `available_apps()` | `dict` | Return `builtin` and `custom` app identifiers from this instance's config. |
| `add_jobs(paths, app, config, ...)` | `(ids, failures, msg_log)` | Register one or more jobs. `paths` is a list of strings. Failures are reported per path. `parent_tag` currently adds only jobs already marked `Done` at registration, not pending jobs or later completions. `app_args` appends to the resolved input, including defaults, and is ignored for inputless apps. |
| `list_jobs(status=, app=, tag=, path=, in_file=, num_nodes=, limit=)` | `List[dict]` | Return full rows. `limit=N` keeps the first N, `limit=-N` the last N, and omission returns every row. |
| `filter_jobs(status=, app=, tag=, path=, in_file=, num_nodes=, exclude_status=, exclude_app=, exclude_tag=)` | `List[int]` | Return matching IDs with include and exclude filters. Tag filters support `*` globs. |
| `get_job(job_id)` | `dict` | Return one row or raise `JobNotFoundError`. |
| `get_jobs_by_ids(ids)` | `List[dict]` | Return existing rows and silently omit missing IDs. |
| `update_jobs(job_ids, status=, tag=, input_file=, ngpus=, env_file=, nnodes=, node_occupancy=, ranks_per_node=, add_deps=, rm_deps=, app_args=)` | `(ids, failures, msg_log)` | Change only supplied fields. `app_args` rebuilds `in_file` as `<base script> <app_args>`. |
| `remove_job(id)` | `bool` | Delete one job and return `False` if it did not exist. |
| `remove_jobs(ids)` | `int` | Delete many jobs atomically. A missing ID raises `ValidationError` and removes nothing. |
| `remove_all_jobs()` | `int` | Delete every job and return the count. |
| `resource_requirements(system, job_ids=None)` | `dict` | Estimate HPC nodes or check individual `local` fit without submitting or changing the database. Only `Ready`/`Restart` jobs are sized. Local sizing is not proof that a job can run. |
| `command_lines(system, job_ids=None)` | `dict` | Build read-only HPC or `local` previews. Returns `system` and `jobs` rows with `job_id`, `app`, `resources`, `command`, and `error`. Nothing submits. |
| `qsub(config, job_name, queue, select, walltime, project=, apps=, tags=, sched_opts=, dynamic=True, respawn=, push_dirs=, ...)` | `dict` | Generate and submit a PBS batch. `dynamic=False` pins the initial job set. `respawn=N` also returns `respawn_template_file`. |
| `sbatch(...)` | `dict` | Submit through SLURM with the same shared options and respawn semantics. |
| `qdel(jobid, grace=30)` | `dict` | Signal a PBS batch, wait `grace` seconds, then attempt the hard kill and best-effort reconciliation. |
| `scancel(jobid, grace=30)` | `dict` | Cancel a SLURM batch with the same grace and best-effort reconciliation behavior. |
| `local_init(directory, remote_root, compute_endpoint=, transfer_local=, transfer_remote=, transfer_remote_root=, remote_config=, nested_ok=False, verify=False)` | `dict` | Create or adopt an authoring project. `verify=True` pings a configured Compute endpoint. Construct a new instance with the returned `db_path` afterward. |
| `local_status(check_remote=True)` | `dict` | Report local/remote drift and endpoint health without changing either database. `False` stays offline. |
| `local_push(force=False, with_dirs=False, apps=, tags=, wait_for_dirs=True, sync_level='checksum')` | `dict` | Push the database and optionally job directories. Directory transfer needs both collection IDs and `PBX_GLOBUS_CLIENT_ID`. Refuses to overwrite remote drift unless `force=True`. |
| `local_pull(force=False)` | `dict` | Pull the database and refuse to overwrite local drift unless `force=True`. Output files stay remote. |
| `run(config, run_dir=None, apps=None, tags=None, retries=0, walltime_seconds=None, dynamic=True, loglevel="info")` | `dict` | Support only `config="local"`. Use the instance DB and config, execute on this host, and block until the runner exits. Returns `run_id`, `run_dir`, `statuses`, `interrupted`, `reason`, and `signal`. Other profiles raise `NotImplementedError`. |

## Exceptions

`ParslBoxError` is the API base class. `ValidationError` covers invalid arguments and expected local-project sync failures. `JobNotFoundError` covers a missing `get_job()` ID. `qsub()` and `sbatch()` report a missing scheduler executable as `ValidationError` and a scheduler non-zero exit as `success=False`. `qdel()` and `scancel()` instead return `success=False` with a stage and error for scheduler-command failures, including missing executables.

The constructor can raise `ProjectFileError` or `WrongDatabaseName` directly for invalid project markers. See [docs/api-details.md](docs/api-details.md) for constructor and method-specific contracts.

## Apps and execution

Built-in app identifiers are `lammps-kk`, `vasp`, `orca`, `python`, `julia`, `lammps`, `gromacs`, and `qe`. Custom apps register in `config.yaml`. See [docs/apps.md](docs/apps.md).

`qsub(..., respawn=N)` and `sbatch(..., respawn=N)` enable walltime chain handling. The counter decreases at each link. A positive counter marks running jobs `Restart` and submits another link only when the gate passes. Zero marks them `Failed` and permits no further link. `None` disables the chain. See [docs/pbx-run-details.md](docs/pbx-run-details.md).

## Local profile

`create_config()` accepts `local` alone or mixed with HPC systems. Discovery reports no scheduler and unknown dynamic capacities without probing hardware. Local blocks omit scheduler, batch, and module setup boilerplate and default apps to `launcher: direct`. HPC blocks are unchanged. Use an ordinary workstation DB without remote-project markers. Follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md) for environment setup, launchers, runtime masks, and lifecycle limits.

`add_jobs(..., config="local")` allows one node. Positive `ngpus` requests a GPU budget. Any positive `node_occupancy` selects CPU mode and controls admission rather than CPU affinity. Do not combine them. With both omitted, no usable backend means full CPU and one usable backend requests all its GPUs. Mixed backends require explicit CPU mode, with no GPU backend selection.

`resource_requirements("local", ...)` checks individual fit on the calling process and is not proof that a job can run. `command_lines("local", ...)` builds a read-only command and mask for an idle host. It may not predict the GPU free at dispatch and does not reproduce environment-file or hook orchestration. MCP sizing and previews use the server process, not the client.

`run()` uses the instance DB and config and blocks while registered code executes on this host. A caller timeout does not guarantee cancellation. `qsub()` and `sbatch()` reject `local` because they are scheduler-submission methods. Use `run(config="local")` for workstation execution and the `pbx run` CLI inside HPC allocations.

## Remote HPC projects

`local_init()` refuses both valid and invalid HPC copies. Re-running it returns `existing` only at the valid recorded authoring root and leaves project files unchanged. `local_status()` can return `is_local_project=False`, `misconfigured=True`, and `message` for marker or location validation errors before any network call.

A valid `.pbxlocal.yaml` beside the authoring database makes `qsub`/`sbatch` push, submit through Globus Compute, and pull. `push_dirs=True` also sends matching directories through Globus Transfer.

A valid `.pbxremote.yaml` or no marker submits directly and requires scheduler access. An invalid destination marker refuses submission. A valid destination marker takes precedence over a stray `.pbxlocal.yaml` and reports a warning. Check `result.get("warnings", [])`, or the `ValidationError` text when validation fails.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed, with no replacement argument. Python `local_*` names are unchanged and work only on the authoring copy. Remove `no_local` from existing calls and pass `push_dirs` by keyword if older code passed optional arguments positionally.

The `local` system profile is separate from remote-authoring projects. Remote execution still requires an HPC scheduler.

Project paths under the local root must exist locally and are stored with the remote prefix. Outside paths must be absolute and are stored unchanged. See [docs/remote-workflow.md](docs/remote-workflow.md).

## Further reading

Use [docs/local-pc-workflow.md](docs/local-pc-workflow.md) for workstation setup, [docs/api-details.md](docs/api-details.md) for signatures and return shapes, [docs/apps.md](docs/apps.md) for app behavior, [docs/pbx-run-details.md](docs/pbx-run-details.md) for runtime states, and [docs/remote-workflow.md](docs/remote-workflow.md) for project setup and recovery.
