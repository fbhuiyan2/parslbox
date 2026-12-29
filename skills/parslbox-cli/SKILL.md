---
name: parslbox-cli
description: Help with ParslBox `pbx` shell commands, including adding/listing/filtering/updating/removing jobs, scheduler submission (qsub/sbatch), cancellation (qdel/scancel), `pbx config` setup, local registration, previews, and execution, and `pbx remote` projects over Globus. Use when the user runs `pbx` in a terminal, asks how to submit or manage jobs from the CLI, or troubleshoots command and flag behavior. Do NOT use for Python `from parslbox.api import ParslBox` questions, which go to parslbox-api.
---

# ParslBox CLI (`pbx`)

Authoritative reference: [docs/commands.md](docs/commands.md). The skill is a short index. Read the reference for non-trivial flags, edge cases, and output formats. For workstation setup and execution, follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md).

## Commands at a glance

| Command | Purpose |
|---|---|
| [`pbx config`](docs/config-file.md) | Create or reconfigure a config and database interactively. |
| `pbx add` | Register one job, several paths, or every subdirectory with `all` or `all:<dir>`. |
| `pbx ls` | List jobs with filters and optional positional count. |
| `pbx info` | Show job fields, resource estimates, and read-only HPC or `local` launch previews. |
| `pbx filter` | Print matching job IDs for shell composition. |
| `pbx update` | Edit status, resources, dependencies, tags, input, args, or environment file. |
| `pbx rm` | Delete jobs by ID or range. `pbx rm all` asks for confirmation. |
| `pbx qsub` | Generate and submit a PBS batch that invokes `pbx run`. |
| `pbx sbatch` | Generate and submit a SLURM batch. |
| `pbx qdel` / `pbx scancel` | Cancel a ParslBox batch with a grace period and database reconciliation. |
| `pbx remote` | Manage authoring projects with `init`, `status`, `push`, and `pull`. |
| `pbx run` | Run the in-allocation HPC engine or execute `local` jobs directly on the workstation. HPC walltime is required and local walltime is optional. |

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
- **HPC respawn:** `--respawn N` enables HPC walltime chain handling and decreases the counter at each link. A positive counter marks running jobs `Restart` and submits another link only when the gate passes. Zero marks them `Failed` and permits no further link. Local runs reject `--respawn`. See [docs/pbx-run-details.md](docs/pbx-run-details.md).

## Local profile (`local`)

Use `local` on native Linux, WSL, or macOS for one-node registration, read-only previews, and direct execution. `pbx config` accepts it alone or with HPC systems. Use an ordinary workstation DB without remote-project markers. Follow [docs/local-pc-workflow.md](docs/local-pc-workflow.md) for isolated absolute config and DB paths, environment activation, and copyable CPU and GPU examples.

Positive `--ngpus` requests a GPU budget. Any `--nocc` selects CPU mode and controls admission rather than CPU affinity. Do not combine them. With both omitted, no usable backend means full CPU and one usable backend requests all its GPUs. Mixed backends require explicit CPU selection such as `--nocc 1`, with no GPU backend selection.

`pbx info ... --req local` checks individual fit on the calling process and is not proof that a job can run. `pbx info ... --cmdline local` builds a read-only command and mask for an idle host. It may not predict the GPU free at dispatch and does not reproduce environment-file or hook orchestration.

`pbx run --config local` blocks on the current host. Tags and run directory are optional, and `--ngpus` belongs to `pbx add`, not `run`. Local walltime is optional and positive when supplied. Local runs reject `--respawn`. `qsub` and `sbatch` remain HPC-only. See [docs/pbx-run-details.md](docs/pbx-run-details.md#local-workstation-runs) for owner-scoped cancellation and output retry behavior.

## Remote-authoring projects (`pbx remote`)

A local project holds `job_database_pbx-local.db` and `.pbxlocal.yaml`. Its database stores remote HPC paths from the first row. For example, `pbx add ./run_a` in a project rooted at `/lus/flare/.../proj1` stores `/lus/flare/.../proj1/run_a`. See [docs/remote-workflow.md](docs/remote-workflow.md).

- `pbx remote init` creates or resumes a project in the current directory. It prints the required `export PBX_DB_PATH=...` line. `--remote-root` enables non-interactive creation.
- `pbx remote status` reports drift, endpoint health, and the export line without changing either copy. `--local-only` skips the network.
- `pbx remote push` and `pull` synchronize the database from the authoring copy. Push writes or refreshes `.pbxremote.yaml` on HPC. Each refuses to overwrite a side that changed since the last sync. There is no merge. `--force` overrides the guard.
- `pbx remote push --with-dirs` also sends job directories through Globus Transfer. It needs `transfer_local`, `transfer_remote`, and `PBX_GLOBUS_CLIENT_ID`. The first directory push detects and saves `transfer_remote_root`. `--apps` and `--tags` narrow the selection.
- `pbx qsub` and `pbx sbatch` push, submit through Globus Compute, and pull when the selected database has a valid authoring marker. `--push-dirs` also sends matching directories.
- A valid `.pbxremote.yaml` or no marker submits directly and needs scheduler access. An invalid destination marker refuses submission. A valid destination marker takes precedence over a stray authoring marker and emits a warning.
- Paths under the project root must exist locally and are stored with the remote prefix. Outside paths must be absolute and are stored unchanged without a local existence check.
- Point `PBX_DB_PATH` at the database file on either copy. For CLI commands, a directory resolves to `job_database_pbx.db`; marked project commands refuse that wrong filename and require `job_database_pbx-local.db`. Only `init` uses the current directory. Run all `pbx remote` commands on the authoring copy.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed. Python/MCP `local_*` names remain unchanged.

The `local` system profile is separate from remote-authoring projects. Remote execution still requires an HPC scheduler.

## App names

Built-ins are `lammps-kk`, `vasp`, `orca`, `python`, `julia`, `lammps`, `gromacs`, and `qe`. Custom apps register in `config.yaml`. See [docs/apps.md](docs/apps.md).

## Config and database paths

- `PBX_CONFIG_PATH` accepts a directory or `.yml`/`.yaml` file. A directory resolves to `<dir>/config.yaml`.
- `PBX_DB_PATH` accepts a directory or `.db` file. CLI directory resolution appends `job_database_pbx.db`. Marked projects refuse that wrong filename and require the explicit `job_database_pbx-local.db` path. Only MCP `use_database` resolves a marked directory directly to `job_database_pbx-local.db`.
- Both paths must be absolute. `~` is expanded and relative paths are errors.
- Defaults are `~/.parslbox/config.yaml`, `~/.parslbox/job_database_pbx.db`, and `~/.parslbox/runs/<timestamp>/` for runs.
- `PBX_GLOBUS_CLIENT_ID` is needed only for directory transfers, not database sync over Compute.

## Further reading

Read [docs/local-pc-workflow.md](docs/local-pc-workflow.md) for workstation setup, [docs/commands.md](docs/commands.md) for exact commands, [docs/config-file.md](docs/config-file.md) for configuration, [docs/apps.md](docs/apps.md) for app behavior, [docs/pbx-run-details.md](docs/pbx-run-details.md) for runtime states, and [docs/remote-workflow.md](docs/remote-workflow.md) for remote projects.
