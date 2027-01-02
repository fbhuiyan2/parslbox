# ParslBox commands

Reference for the `pbx` CLI. Short aliases appear beside long flags where both exist.

`pbx qsub` and `pbx sbatch` generate `submit.sh` and submit it to the scheduler. The script normally invokes `pbx run` inside the allocation. The `local` profile instead runs one-node jobs directly on the current Linux, WSL, or macOS host. See the [local PC workflow](local-pc-workflow.md) for an isolated setup and a copyable example.

| Route | Execution host | Entry point |
|---|---|---|
| Workstation | Current Linux, WSL, or macOS host | `pbx run --config local` |
| Direct HPC | PBS or SLURM allocation | `pbx qsub` or `pbx sbatch` |
| Remote authoring | Remote HPC system through Globus Compute | `pbx remote` with `pbx qsub` or `pbx sbatch` |

Workstation runs use an ordinary database without remote-project markers. HPC and remote-authoring routes retain their scheduler and synchronization contracts.

## Quick reference

| Command | Purpose |
|---|---|
| [`pbx config`](#pbx-config) | Create or reconfigure a config and database. |
| [`pbx add`](#pbx-add) | Register job directories, resources, tags, and dependencies. |
| [`pbx ls`](#pbx-ls) | List jobs with filters and row limits. |
| [`pbx info`](#pbx-info) | Show job fields, resource estimates, and read-only HPC or `local` launch previews. |
| [`pbx filter`](#pbx-filter) | Print matching IDs for shell composition. |
| [`pbx update`](#pbx-update) | Edit job fields and dependencies. |
| [`pbx rm`](#pbx-rm) | Delete jobs by ID or range. |
| [`pbx qsub` / `pbx sbatch`](#pbx-qsub--pbx-sbatch) | Generate and submit a PBS or SLURM batch. |
| [`pbx qdel` / `pbx scancel`](#pbx-qdel-jobid--pbx-scancel-jobid) | Cancel a batch with a grace period and database reconciliation. |
| [`pbx remote`](#pbx-remote) | Manage an authoring project for a remote HPC machine. |
| [`pbx run`](#pbx-run-internal) | Run the in-allocation HPC engine or execute `local` jobs directly on the workstation. |

## `pbx config`

The interactive wizard selects a config path, systems, and apps, then initializes a database.

Select `local` alone or with HPC systems. Profile listing and config generation do not probe hardware. Local blocks omit scheduler, batch, and module setup boilerplate. HPC blocks are generated as before. Use an ordinary workstation DB for local registration and execution, not a remote-authoring or endpoint DB.

```bash
pbx config                  # default or PBX_CONFIG_PATH location
pbx config .                # current directory
pbx config ~                # ~/.parslbox/config.yaml
pbx config /custom/path     # /custom/path/config.yaml
```

An existing config prompts for retention, renaming, or deletion. The database location is independent of the config path. See [config-file.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/config-file.md) for required placeholders and [the setup playbook](https://github.com/fbhuiyan2/parslbox/blob/develop/skills/pbx-setup/SKILL.md) for a safety-first walkthrough.

## `pbx add`

Register one or more job directories. Successful IDs print as compressed ranges, and failures are grouped by error message.

- **Required:** `--app/-a`, `--config/-c`
- **Resources:** `--ngpus/-g` (default `0`), `--nnodes/-n` (default `1`), `--nocc/-o`, `--ranks-per-node/-rpn`, `--mpiopts`
- **Metadata:** `--tag/-t`, `--input/-i`, `--args`, `--envfile/-e`, `--status/-s` (default `Ready`)
- **Dependencies:** `--parents/-P "1 2 3"`, including ranges such as `"1-5 8 14-20"`, and `--parent-tag <tag>`

The CLI prompts for a missing required input and asks before creating a Python job without an environment file. Apps with a default input use it automatically.

Resource rules:

- A single-node job on a GPU system receives all GPUs when neither `--ngpus` nor `--nocc` is given.
- Do not combine a positive `--ngpus` with `--nocc`. The CLI asks about the conflict, and shared validation rejects conflicting programmatic requests.
- Multi-node jobs receive whole nodes. CPU occupancy is forced to `1.0`, and GPU placement uses the system's per-node GPU count. Use counts compatible with that whole-node allocation.
- `local` supports exactly one node. Positive `--ngpus` requests a GPU budget. Any supplied `--nocc` selects CPU mode, with the fraction controlling admission rather than CPU affinity.
- When neither `--ngpus` nor `--nocc` is supplied, no usable backend means full CPU and exactly one usable backend requests all its GPUs. A job requesting all GPUs reserves the full node and runs alone in the ParslBox queue.
- Mixed GPU backends require explicit CPU selection such as `--nocc 1`. ParslBox does not select a GPU backend on mixed-backend hosts.
- `--args` appends arguments to the input invocation, as in `python script.py --flag value`.

```bash
pbx add /path/to/sim --app lammps-kk --config polaris --ngpus 2 --tag run1
pbx add /path/to/sim -a lammps-kk -c polaris -g 2 -t run1

pbx add all -a vasp -c polaris -t ManyVaspCalc
pbx add all:/abs/path/to/runs -a vasp -c polaris -t ManyVaspCalc

pbx add /path/to/analysis -a python -c polaris -i plot.py \
  --args "--mode gpu --output-prefix test" -e env_setup.sh

pbx add /path/to/calc -a vasp -c polaris -n 1 -o 0.5 -P "1-5 10 14-20" -t stage2
pbx add /path/to/calc2 -a vasp -c polaris --parent-tag stage1
```

`all` uses subdirectories of the current directory. `all:<dir>` uses subdirectories of `<dir>`.

`--parent-tag` currently adds only jobs already marked `Done` when registration runs. It does not enroll pending jobs with that tag or add later completions. If none are `Done`, pbx warns and adds no tag-derived parents. The CLI help and MCP schema describe a broader contract that is not implemented. Use explicit `--parents` IDs for pending dependencies.

## `pbx ls`

List jobs in a table. The optional positional `COUNT` accepts `N` for the first N rows, `-N` for the last N, or `all`. Without it, more than 25 matches produce a first-10 plus last-10 view.

| Flag | Short | Filter |
|---|---|---|
| `--status` | `-s` | Status |
| `--app` | `-a` | App |
| `--tag` | `-t` | Exact tag or `*` glob |
| `--nnodes` | `-n` | Exact node count |

```bash
pbx ls
pbx ls all
pbx ls 15
pbx ls -20
pbx ls --status Running --app lammps-kk --tag production
pbx ls -20 -n 2
pbx ls -t '*test'
```

## `pbx info`

Show job fields for IDs and ranges such as `1-5 8 14-20`. ID is included when field selectors are used.

| Flag | Short | Field |
|---|---|---|
| `--path` | None | Full path |
| None | `-p` | Path, truncated when more than 3 fields are shown |
| `--ngpus` | `-g` | GPU count |
| `--nodes` | `-n` | Node count |
| `--ranks` | None | Ranks per node |
| `--nocc` | `-o` | Node occupancy |
| `--resrc` | `-r` | Combined resource string |
| `--app` | `-a` | App |
| `--status` | `-s` | Status |
| `--tag` | `-t` | Tag |
| `--input` | `-i` | Input file |
| `--sched-job-id` | `-j` | Scheduler job ID |
| `--timestamp` | `-ts` | Creation timestamp |
| `--envfile` | `-e` | Environment file |
| `--parents` | `-P` | Parent IDs without truncation |

Analysis options are long-form only:

- `--req SYSTEM` estimates simultaneous and optimal node requirements on HPC systems. `--req local` reports calling-process capacity, per-backend GPU inventory, and individual resource compatibility. Local sizing is not proof that a job can run.
- `--cmdline SYSTEM` previews an HPC MPI/srun command or a `local` launch command without running it. Both previews are read-only with respect to submission and the database.

Slurm previews render each job independently against synthetic capacity from the selected profile, with placeholder hosts. They do not reproduce cross-job packing, runtime binding, or the actual Slurm grant.

For an exact native `srun` step, the preview omits `--mem` when the app/system `slurm_step_memory_mib` override is unset because runtime derives the request from the actual grant. A positive integer override adds a numeric `--mem` value in MiB. The CLI prints a separate note when an exact-step preview has no override.

Local sizing and previews detect the process invoking the command. CPU capacity is its visible logical CPU count. A local preview assumes an idle host, may not predict which GPU is free at actual dispatch, and does not reproduce environment-file or hook orchestration. See [hpc-systems.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/hpc-systems.md#local-profile) for runtime masks and platform-specific limits.

```bash
pbx info 1
pbx info 1-5 8 -p -g -e -P
pbx info 1-5 8 --path -g -e -P
pbx info 1 -r
pbx info 1-10 --req polaris
pbx info 5 --cmdline aurora-tile
pbx info 1 --req local
pbx info 1 --cmdline local
```

## `pbx filter`

Print space-separated job IDs for shell composition. No match produces no IDs.

| Include flag | Short | Match |
|---|---|---|
| `--status` | `-s` | Status |
| `--app` | `-a` | Exact app |
| `--tag` | `-t` | Exact tag or `*` glob |
| `--path` | `-p` | Path substring |
| `--in-file` | `-i` | Input-file substring |
| `--nnodes` | `-n` | Exact node count |

Exclude flags are `--exclude-status`/`--xstatus`, `--exclude-app`/`--xapp`, and `--exclude-tag`/`--xtag`. Tag exclusion accepts `*` globs and does not exclude untagged jobs through a wildcard.

```bash
pbx filter --status done --app vasp
pbx filter -s Ready --xtag '*test'
pbx rm $(pbx filter --status done)
pbx info $(pbx filter -s Ready --xtag '*test')
```

## `pbx update`

Update one or more jobs. Pass ID ranges as separate shell words, not one quoted list.

- **Fields:** `--status/-s`, `--tag/-t`, `--input/-i`, `--args`, `--envfile/-e`, `--ngpus/-g`, `--nnodes/-n`, `--nocc/-o`, `--ranks-per-node/-rpn`
- **Dependencies:** `--add_deps/--padd "8 9"`, `--rm_deps/--parm "7"`

Dependency changes are validated and circular references are rejected. Successful IDs print as compressed ranges, and failures are grouped by message.

```bash
pbx update 1-5 --status Restart --tag high-priority
pbx update 10 --nnodes 2
pbx update 11 --nocc 0.25
pbx update 12 --add_deps "8 9" --rm_deps "7"
pbx update 13 --envfile ./env.sh
pbx update 14 --input new_input.dat
pbx update 15 --args "--new-flag value"
```

Unlike `pbx add`, resource updates do not repeat the usable-core cap on `ranks_per_node`.

## `pbx rm`

Remove jobs by ID, range, or `all`. `all` asks for confirmation.

```bash
pbx rm 1-5 8 10-15
pbx rm all
pbx rm $(pbx filter --status done)
```

Removal is all-or-nothing. A missing ID removes nothing and is reported in range notation. A range extending past the last database ID is refused before deletion.

## `pbx qsub` / `pbx sbatch`

Generate `submit.sh` and submit it to PBS or SLURM.

- **Required:** `--config/-c`, `--job-name/-N`, `--queue/-q`, `--select`, `--walltime/-T`
- **Optional:** `--project/-A`, `--rundir`, `--apps/-a`, `--tags/-t`, `--retries` (default `0`), `--sched-opts`, `--dynamic`/`--static`, `--respawn N`, `--loglevel` (default `info`), `--push-dirs`

`--queue` means a PBS queue or SLURM partition. `--select` accepts a PBS select specification such as `4` or `2:ncpus=32:ngpus=4`, but a SLURM node count such as `2`. There are no `--partition`, `--nodes`, or `--account` aliases.

Submission behavior:

- `local` is rejected by both `pbx qsub` and `pbx sbatch` because they are scheduler-submission commands. Use `pbx run --config local` on the workstation or select an HPC profile for PBS or SLURM.
- `--walltime` uses minutes by default and accepts `h` and `d` suffixes, including `90`, `4.25h`, and `3.5d`.
- `--retries N` passes the per-task retry count to Parsl.
- Each `--sched-opts` value is a complete directive line, including `#PBS` or `#SBATCH`. Repeat the flag for multiple directives. Matching template keys are overridden and new directives are appended.
- `--dynamic` is the default. It re-queries during dispatch using the submitted app and resolved tag filters. `--static` claims the initial runnable set once. Tag globs are expanded before submission and are not re-expanded during the run.
- Every literal tag or glob must match at least one database tag. After expansion, at least one matching `Ready`/`Restart` job must exist. Either failure aborts submission. Quote globs to prevent shell expansion.
- `--respawn N` creates `respawn_template.sh` and enables walltime chain handling. A positive counter marks running jobs `Restart` and submits another link only when the resubmission gate passes. Zero marks running jobs `Failed` and permits no further link. The gate does not control the `Restart` transition. See [pbx-run-details.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/pbx-run-details.md).
- The selected database determines the submission route. A valid authoring marker pushes, submits through Globus Compute, and pulls. A valid HPC destination marker or no marker submits directly and needs scheduler access. An invalid destination marker refuses submission. A valid destination marker takes precedence over a stray authoring marker and reports a warning. See [submission routing](remote-workflow.md#submitting-from-an-hpc-login-node).
- `--push-dirs` sends matching authoring-project directories through Globus Transfer before remote submission. It uses `checksum` sync behavior; use `pbx remote push --with-dirs --sync-level ...` first when another sync level is needed.

For Slurm, a single batch can mix exact native `srun` steps, OpenMPI `mpirun`, MPICH `mpiexec`, and self-launching apps. PBX resolves launchers per job. Self-launching apps choose their own launch behavior, and the system/app configuration supplies the backend for prefix consumers. No special `pbx sbatch` submission argument is required.

### Slurm memory directives

For routine Slurm submissions, add `#SBATCH --mem=64G` to the selected system's existing YAML `sched_opts` block using `sched_opts: |`. Retain the other system keys and directives. For one submission, append `--sched-opts '#SBATCH --mem=64G'`, or substitute another eligible value. See [config-file.md](config-file.md#slurm-batch-memory-and-native-srun-steps) for the conventional YAML example.

Custom Slurm templates and profile defaults from `get_default_sched_opts()` can also supply directives. Generated configs may include profile defaults, and empty or absent YAML `sched_opts` uses the selected profile fallback. For the same directive, precedence is `CLI/API > selected system YAML sched_opts or profile fallback > template`. If the final batch script has no memory directive, Slurm chooses site or partition defaults. PBX has no built-in universal 32 or 64 GiB default. The getting-started guides request 32 GiB explicitly as an example.

For every Slurm batch, `ResourceManager` reads actual per-host CPU, GPU, and memory grants, regardless of launch backend, rather than guessing from `DRAM_PER_NODE`. Slurm must report enough memory for admission, and an explicit batch `--mem` is unnecessary when the site default is usable and reported. Batch `--mem` is per node, not an app-step limit.

The shared allocator tracks a fractional memory budget for every Slurm job. The default applies the larger of the reserved CPU and GPU fractions to usable per-host RAM. `<app>.<system>.slurm_step_memory_mib` optionally replaces that budget with a positive integer in MiB per node. Only the exact `srun` renderer passes the budget in a Slurm step `--mem` request. For self-launching apps and OpenMPI or MPICH prefix consumers, the tracked budget is not a hard launcher limit.

Submission requires a top-level `<config_name>` system block. A missing top-level block raises `ValidationError` before scheduler submission.

After successful direct submission, pbx prints each matched app's resolved executable and environment state and warns when `pbx_python_env_setup` has no activation command. A missing app block or app-specific `<config_name>` entry does not prevent submission, but execution can fail. The summary reports `no_app_block` or `no_system_entry` and can leave the executable empty. It reports configuration state rather than providing a live execution check. Globus authoring submission instead advises checking app executables and environment blocks in the HPC `config.yaml`. A `pbx qdel` or `pbx scancel` command is included for cancellation.

```bash
pbx qsub -c sophia -N myrun -q gpu --select 2 -T 90 -A myproject -a lammps-kk -t production
pbx sbatch -c perlmutter-gpu -N myrun -q regular --select 2 -T 90 -A myproject -a lammps-kk -t production

pbx qsub --config sophia --job-name myrun --queue gpu --select 2 \
  --walltime 90 --project myproject --apps lammps-kk --tags production

pbx qsub -c sophia -N myrun -q gpu --select 2 -T 90 -A myproject \
  -a lammps-kk -t '*nomix,prod-run'

pbx qsub -c polaris -N myrun -q prod --select 4 -T 4h -A myproject \
  --sched-opts '#PBS -l filesystems=home:eagle' \
  --sched-opts '#PBS -l place=scatter'

pbx sbatch -c perlmutter-gpu -N myrun -q regular --select 2 -T 2h -A m1234 \
  --sched-opts '#SBATCH --qos=regular' \
  --sched-opts '#SBATCH --constraint=gpu'

pbx qsub -c sophia -N sweep -q gpu --select 4 -T 4h -A myproject \
  -a lammps-kk -t sweep --respawn 3
```

## `pbx qdel <jobid>` / `pbx scancel <jobid>`

Cancel a ParslBox batch instead of using the raw scheduler command when database consistency matters.

- `--grace/-g N` sets the delay between SIGTERM and the hard kill. Default `30` seconds.
- PBS uses `qsig` for SIGTERM. SLURM uses `scancel --signal=TERM --batch`.
- The orchestrator can reconcile its jobs during the grace period. Post-kill reconciliation repeats the owner-scoped cleanup on a best-effort basis after either hard-kill outcome.
- External cancellation attempts `Running -> Killed`, `Submitted -> Ready`, and `Resubmitted -> Restart`. The signaled orchestrator does not continue its respawn chain.
- Initial signal failure exits non-zero and skips reconciliation. After successful signal delivery, a hard-kill error makes the CLI warn and exit zero even when `reconciled_count=0`; the API and shared helper return `success=False`.

```bash
pbx qdel 1234567
pbx scancel 7654321 -g 60
```

To pause and later resume work, set the killed jobs back to `Restart` with `pbx update <ids> --status Restart` and submit a new chain explicitly.

## `pbx remote`

Author jobs on one machine and run them on a remote HPC machine. The full procedure is in [remote-workflow.md](remote-workflow.md).

A local project holds `job_database_pbx-local.db` and `.pbxlocal.yaml`. Its database stores remote paths from the first row, so handover does not rewrite job paths.

| Subcommand | Purpose |
|---|---|
| `pbx remote init` | Create or resume a project in the current directory. |
| `pbx remote status` | Report drift, endpoint health, and the export line without changing either copy. `--local-only` stays offline. |
| `pbx remote push` | Push the authoring database and write or refresh `.pbxremote.yaml` on HPC. |
| `pbx remote pull` | Pull the HPC database over the authoring copy. Output files remain remote. |

Important behavior:

- `init` prints the required `export PBX_DB_PATH=...` line because it cannot change its parent shell. Name the database file, not the project directory.
- Only `init` uses the current directory. `status`, `push`, and `pull` follow `PBX_DB_PATH`. Run all four on the authoring copy.
- Paths under the project root must exist locally and are stored with the remote prefix. Outside paths must be absolute and are stored unchanged without a local existence check.
- Nested projects are allowed but `init` asks first. `--nested-ok` skips the prompt.
- Push and pull compare `MAX(timestamp)` and `COUNT(*)` with the last sync and refuse to overwrite drift. There is no merge. `--force` overrides drift guards, never a different database project identity.
- Database sync uses Globus Compute. Directory transfer additionally needs both collection IDs and `PBX_GLOBUS_CLIENT_ID`.
- `pbx remote push --with-dirs` sends directories for matching `Ready`/`Restart` jobs. `--apps` and `--tags` narrow the selection. `--sync-level` accepts `exists`, `size`, `mtime`, or `checksum` (default). `--no-wait` returns after task submission. At the default batch size, each Transfer task contains up to 500 recursive items.
- The first directory push detects and saves `transfer_remote_root`. Setting it manually overrides detection and its validation check.

```bash
mkdir ~/work/proj1 && cd ~/work/proj1
pbx remote init
export PBX_DB_PATH="$PWD/job_database_pbx-local.db"

mkdir run_a
cp /path/to/parslbox/job_test/hello_affinity.py run_a/run.py
pbx add run_a -a python -c aurora-gpu -i run.py -e pass
pbx remote status
pbx qsub -c aurora-gpu -N t -q debug --select 1 -T 30 -A myproject
pbx remote pull
pbx ls
```

The copy supplies `run_a/run.py` locally; replace `/path/to/parslbox` with your checkout. Before submission, the corresponding `<remote_root>/run_a/run.py` must exist on HPC. Copy the job directory there first, or configure Transfer and add `--push-dirs` to `pbx qsub`.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed. Python/MCP `local_*` names are unchanged.

The `local` system profile is separate from remote-authoring projects. It uses an ordinary workstation database without project markers and runs on the current host. Remote execution still requires an HPC scheduler.

## `pbx run` (internal)

For HPC, the generated batch script invokes this engine inside an allocation. Direct HPC use requires the allocation and its required arguments. For a workstation, `pbx run --config local` executes matching jobs directly on the current host without a batch scheduler. See the [local PC workflow](local-pc-workflow.md) and [runtime details](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/pbx-run-details.md#local-workstation-runs).

- `--config/-c` is required. `--walltime-seconds` is required for HPC and optional for `local`. Local walltime must be positive when supplied, and omission means unlimited.
- `--run-dir` and `--rundir` are equivalent and optional. New scripts use `--rundir`.
- `--apps/-a` and `--tags/-t` accept comma-separated filters.
- `--dynamic` is the default. `--static` claims the initial set once. A no-idle exit can leave ineligible rows in `Ready` or `Restart` for a later run.
- `--retries` defaults to `0`; `--loglevel` defaults to `info`.
- `--flush-interval` defaults to `150` but is inactive. The status buffer flushes once per dispatch pass.
- HPC walltime shutdown starts 30 seconds before expiry, or 90 seconds before expiry whenever `--respawn` is present, including zero. Local walltime is checked at runner checkpoints and is not a hard deadline.
- Local runs reject `--respawn`. For HPC, the generated submission path sets `--respawn`. Do not start a chain by invoking `pbx run` directly. `restart()` handling is independent of this flag and runs for each `Restart` job that reaches dispatch.
- GPU counts are registered with `pbx add`. `pbx run` has no `--ngpus` option.
