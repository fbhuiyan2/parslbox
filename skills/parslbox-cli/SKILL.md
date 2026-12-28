---
name: parslbox-cli
description: Help with ParslBox `pbx` shell commands, including adding/listing/filtering/updating/removing jobs, scheduler submission (qsub/sbatch), cancellation (qdel/scancel), `pbx config` setup, and `pbx remote` projects over Globus. Use when the user runs `pbx` in a terminal, asks how to submit or manage jobs from the CLI, or troubleshoots command and flag behavior. Do NOT use for Python `from parslbox.api import ParslBox` questions, which go to parslbox-api.
---

# ParslBox CLI (`pbx`)

Authoritative reference: [docs/commands.md](docs/commands.md). The skill is a short index. Read the reference for non-trivial flags, edge cases, and output formats.

## Commands at a glance

| Command | Purpose |
|---|---|
| [`pbx config`](docs/config-file.md) | Create or reconfigure a config and database interactively. |
| `pbx add` | Register one job, several paths, or every subdirectory with `all` or `all:<dir>`. |
| `pbx ls` | List jobs with filters and optional positional count. |
| `pbx info` | Show job fields, resource requirements, or command-line previews. |
| `pbx filter` | Print matching job IDs for shell composition. |
| `pbx update` | Edit status, resources, dependencies, tags, input, args, or environment file. |
| `pbx rm` | Delete jobs by ID or range. `pbx rm all` asks for confirmation. |
| `pbx qsub` | Generate and submit a PBS batch that invokes `pbx run`. |
| `pbx sbatch` | Generate and submit a SLURM batch. |
| `pbx qdel` / `pbx scancel` | Cancel a ParslBox batch with a grace period and database reconciliation. |
| `pbx remote` | Manage authoring projects with `init`, `status`, `push`, and `pull`. |
| `pbx run` | Run the in-allocation engine, normally through a generated script. Direct use requires the allocation and its required arguments. |

Use `pbx <command> --help` for its exact options.

## Conventions

- **ID ranges:** pass separate shell words, as in `pbx update 1-5 8 14-20 --status Restart`. Do not quote a multi-token list. `add --parents` takes one option value, so quote it as `--parents "1-5 8 14-20"`.
- **Parent tags:** `--parent-tag` currently adds only jobs already marked `Done` at registration. It does not wait for pending jobs with that tag or add later completions. Use explicit `--parents` IDs for pending dependencies; the CLI and MCP descriptions are broader than the implementation.
- **Bulk add:** `pbx add all` uses subdirectories of the current directory. `pbx add all:<dir>` uses subdirectories of `<dir>`. One call applies the same app, config, resources, tag, and environment file to every job.
- **Tags:** use singular `--tag` on `add`, `update`, `filter`, and `ls`, but plural comma-separated `--tags` on `qsub`, `sbatch`, and `run`. `pbx info --tag` selects a display field. `*` globs match part of a tag. Exclusion flags belong to `pbx filter`.
- **Node counts:** `-n` means nodes on `add`, `update`, `ls`, and `filter`, and `--nodes` on `info`. It never means a row limit.
- **Row limits:** `pbx ls 10` prints the first 10, `pbx ls -20` the last 20, and `pbx ls all` prints everything. Bare `pbx ls` prints the first and last 10 when more than 25 jobs match.
- **Statuses:** valid values are `Ready`, `Submitted`, `Running`, `Done`, `Failed`, `Killed`, `Restart`, `Resubmitted`, and `Warning`. `Submitted` and `Resubmitted` are normally transient claimed states. Users normally set `Ready` or `Restart`.
- **Dynamic discovery:** `--dynamic` is the default and re-queries for runnable jobs during dispatch. Atomic claims allow dynamic runs to share a database. `--static` claims the initial runnable set once.
- **Respawn:** `--respawn N` enables walltime chain handling and decreases the counter at each link. A positive counter marks running jobs `Restart` and submits another link only when the gate passes. Zero marks them `Failed` and permits no further link. See [docs/pbx-run-details.md](docs/pbx-run-details.md).

## Local projects (`pbx remote`)

A local project holds `job_database_pbx-local.db` and `.pbxlocal.yaml`. Its database stores remote HPC paths from the first row. For example, `pbx add ./run_a` in a project rooted at `/lus/flare/.../proj1` stores `/lus/flare/.../proj1/run_a`. See [docs/remote-workflow.md](docs/remote-workflow.md).

- `pbx remote init` creates or resumes a project in the current directory. It prints the required `export PBX_DB_PATH=...` line. `--remote-root` enables non-interactive creation.
- `pbx remote status` reports drift, endpoint health, and the export line without changing either copy. `--local-only` skips the network.
- `pbx remote push` and `pull` synchronize the database from the authoring copy. Push writes or refreshes `.pbxremote.yaml` on HPC. Each refuses to overwrite a side that changed since the last sync. There is no merge. `--force` overrides the guard.
- `pbx remote push --with-dirs` also sends job directories through Globus Transfer. It needs `transfer_local`, `transfer_remote`, and `PBX_GLOBUS_CLIENT_ID`. The first directory push detects and saves `transfer_remote_root`. `--apps` and `--tags` narrow the selection.
- `pbx qsub` and `pbx sbatch` push, submit through Globus Compute, and pull when the selected database has a valid authoring marker. `--push-dirs` also sends matching directories.
- A valid `.pbxremote.yaml` or no marker submits directly and needs scheduler access. An invalid destination marker refuses submission. A valid destination marker takes precedence over a stray authoring marker and emits a warning.
- Paths under the project root must exist locally and are stored with the remote prefix. Outside paths must be absolute and are stored unchanged without a local existence check.
- Point `PBX_DB_PATH` at the database file on either copy. For CLI commands, a directory resolves to `job_database_pbx.db`; marked project commands refuse that wrong filename and require `job_database_pbx-local.db`. Only `init` uses the current directory. Run all `pbx remote` commands on the authoring copy.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed. Python/MCP `local_*` names remain unchanged. No scheduler-free workstation profile was added.

## App names

Built-ins are `lammps-kk`, `vasp`, `orca`, `python`, `julia`, `lammps`, `gromacs`, and `qe`. Custom apps register in `config.yaml`. See [docs/apps.md](docs/apps.md).

## Config and database paths

- `PBX_CONFIG_PATH` accepts a directory or `.yml`/`.yaml` file. A directory resolves to `<dir>/config.yaml`.
- `PBX_DB_PATH` accepts a directory or `.db` file. CLI directory resolution appends `job_database_pbx.db`. Marked projects refuse that wrong filename and require the explicit `job_database_pbx-local.db` path. Only MCP `use_database` resolves a marked directory directly to `job_database_pbx-local.db`.
- Both paths must be absolute. `~` is expanded and relative paths are errors.
- Defaults are `~/.parslbox/config.yaml`, `~/.parslbox/job_database_pbx.db`, and `~/.parslbox/runs/<timestamp>/` for runs.
- `PBX_GLOBUS_CLIENT_ID` is needed only for directory transfers, not database sync over Compute.

## Further reading

Read [docs/commands.md](docs/commands.md) for exact commands, [docs/config-file.md](docs/config-file.md) for configuration, [docs/apps.md](docs/apps.md) for app behavior, [docs/pbx-run-details.md](docs/pbx-run-details.md) for runtime states, and [docs/remote-workflow.md](docs/remote-workflow.md) for remote projects.
