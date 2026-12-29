# Running jobs on a remote machine

Author job directories on one machine and run them on an HPC machine. The authoring database stores the paths jobs will have on HPC, so handover does not rewrite job rows. Database synchronization uses Globus Compute. Job-directory transfer is optional and uses Globus Transfer.

See [commands.md](commands.md#pbx-remote) for the command summary and [api-details.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/api-details.md) for the Python methods.

## Part 1 - Understanding the pieces

| Capability | Globus Compute | Globus Transfer |
|---|---|---|
| Purpose | Run ParslBox functions on the HPC machine | Copy job directories between collections |
| Needed for database push, pull, and authoring submission | Yes | No |
| Needed for job-directory transfer | No | Yes |
| Required configuration | A running endpoint UUID | Source and destination collection UUIDs, plus a Native App client ID |

An endpoint runs with the permissions of the HPC account that started it. A collection is a registered filesystem with its own UUID. The two services share Globus authentication but have separate setup requirements.

Direct submission from an HPC login node needs neither Globus service. It requires an updated ParslBox installation, the selected HPC database and config, and scheduler access.

### The one idea behind it

The local database stores HPC paths from the first job row. For a project rooted at `/lus/flare/.../proj1`, `pbx add ./run_a` stores `/lus/flare/.../proj1/run_a`, not the laptop path. `pbx ls` therefore shows paths that do not exist locally. The remote path is expected.

Paths inside the authoring project root must exist locally and are stored with the remote prefix. Paths outside that root must be absolute and are stored unchanged without a local existence check. The latter can reference shared HPC inputs or environment scripts.

## Part 2 - Setting up

### Environments

Install the remote extra on the authoring machine:

```bash
poetry install --extras "remote"
# or
pip install ".[remote]"
```

Run `pbx config` on the authoring machine for job registration and validation. The `pbx remote` project-management commands themselves do not need that config. Authoring submission renders the batch with the HPC config named by `remote_config`, not with the authoring machine's config. When `remote_config` is unset, the endpoint uses its existing `PBX_CONFIG_PATH` or default config.

Three HPC environments have different roles:

| Environment | Responsibility |
|---|---|
| Endpoint | Import ParslBox, synchronize databases, and call the scheduler for authoring submission |
| Direct-submission login shell | Run `pbx qsub` or `pbx sbatch` against the HPC database with scheduler access |
| Allocation | Activate `pbx_python_env_setup` and provide Parsl, MPI, and application dependencies |

Install ParslBox and `globus-compute-endpoint` in the endpoint environment before starting it. Restart the endpoint after changing that environment. If adding Globus packages would disturb a working allocation environment, use a separate endpoint virtual environment and check both `import parslbox` and `import parsl` afterward.

A typical endpoint setup on the HPC login node is:

```bash
pip install globus-compute-endpoint
globus-compute-endpoint configure myproject
globus-compute-endpoint start myproject
globus-compute-endpoint list
```

Record the endpoint UUID. Facility instructions take precedence for endpoint placement and login-node policy.

### Create the authoring project

```bash
mkdir ~/work/proj1 && cd ~/work/proj1
pbx remote init
```

The interactive prompts ask for the absolute remote project root, endpoint UUID, remote config path, and optional Transfer collections. Blank values can be added later by editing `.pbxlocal.yaml`. Re-running `init` at the valid recorded authoring root reports `existing` without updating those settings. A moved or invalid project marker is refused rather than adopted at a new location.

For non-interactive creation, `--remote-root` supplies the required root and suppresses the prompts. Other supported options are `--endpoint`, `--remote-config`, `--transfer-local`, `--transfer-remote`, `--transfer-remote-root`, `--nested-ok`, and `--verify`.

Nested projects are allowed but prompt for confirmation. `--nested-ok` skips that prompt. `--verify` pings a configured endpoint after creating a project. It has no effect when resuming an existing project.

Initialization writes `job_database_pbx-local.db` and `.pbxlocal.yaml` without network access unless verification is requested. It prints an export line similar to:

```bash
export PBX_DB_PATH="/home/you/work/proj1/job_database_pbx-local.db"
```

Run that line in each shell that will use the project. It must name the database file, not the project directory. For CLI path resolution, a directory receives the appended filename `job_database_pbx.db`. If project markers are present, project commands refuse that wrong filename and require the explicit `job_database_pbx-local.db` path, preventing creation of an unrelated empty project. MCP `use_database` follows a different rule: a marked directory resolves directly to `job_database_pbx-local.db`, while an unmarked directory resolves to `job_database_pbx.db`.

Only `pbx remote init` uses the current directory. `status`, `push`, and `pull` follow `PBX_DB_PATH`. Run all four on the authoring copy.

### Authenticate and check the endpoint

The first network command can require browser authentication. Run it in a normal interactive terminal:

```bash
pbx remote status
```

Follow the printed Globus URL and complete the authorization prompt. A non-interactive agent or editor task can fail with `CommandLineLoginFlowEOFError` when no authorization code can be entered. For unattended use, configure a Globus confidential client through `GLOBUS_COMPUTE_CLIENT_ID` and `GLOBUS_COMPUTE_CLIENT_SECRET` according to the facility's policy.

`status` is read-only. `--local-only` skips the network. Without it, an unreachable endpoint is reported with local information and the last recorded remote fingerprint rather than automatically becoming a synchronization error.

Endpoint information includes Python, host, working directory, and the ParslBox package metadata version. A metadata version does not prove that the package imports successfully, so check the endpoint environment directly when diagnosing a failure.

## Part 3 - Day-to-day use

### Add jobs

Use the ordinary registration command from the authoring project:

```bash
mkdir run_a && cp input.lmp run_a/
pbx add run_a -a lammps-kk -c aurora-gpu -i input.lmp -t batch1
pbx ls
```

The displayed path is the future HPC path. Local input files are not copied by `pbx add`.

### Submit from the authoring copy

```bash
pbx qsub -c aurora-gpu -N run1 -q debug --select 1 -T 30 -A myproject -t batch1
```

`--project/-A` is optional when the site does not require an account. The other shown submission flags are required. `pbx sbatch` uses the same routing with a SLURM partition and node count.

Before this submission, `run_a/input.lmp` must exist locally and the corresponding `<remote_root>/run_a/input.lmp` must exist on HPC. If the HPC copy is absent, configure Transfer as described in Part 4 and add `--push-dirs` to the submission.

A valid authoring marker makes submission perform three steps:

1. Push the database and write or refresh `.pbxremote.yaml` beside the HPC database.
2. Submit through the Compute endpoint. The default remote run directory is `<remote_root>/pbx_runs/<timestamp>/`.
3. Pull the database back so earlier allocation progress is reflected locally.

The scheduler ID printed at submission is not written to the job row until the allocation starts and `pbx run` claims work. Pull again after the allocation has started. A custom `--rundir` below the authoring root is translated to the corresponding remote path. An outside absolute path is left unchanged.

A `pull_error` after submission does not by itself imply that submission failed. Check `success`, the remote job ID and status, then pull again.

`--push-dirs` also sends matching job directories through Transfer before remote submission. It uses `checksum` sync behavior. Use `pbx remote push --with-dirs --sync-level ...` first when another sync level is needed.

#### Submitting from an HPC login node

Point `PBX_DB_PATH` at the HPC copy of `job_database_pbx-local.db` and run the same `pbx qsub` or `pbx sbatch` command. No extra route flag is needed.

| Marker beside the selected database | Submission route |
|---|---|
| Valid `.pbxlocal.yaml` only | Push, submit through Globus Compute, then pull |
| Misplaced `.pbxlocal.yaml` only | Refuse and report expected and selected database paths |
| Valid `.pbxremote.yaml` | Call the scheduler directly without Globus |
| Neither marker | Call the scheduler directly |
| Invalid `.pbxremote.yaml` | Refuse submission without falling back to another route |

A valid destination marker takes precedence over a stray `.pbxlocal.yaml` and reports a warning. For an HPC database at `/remote/root/job_database_pbx-local.db`, the exact stray path is `/remote/root/.pbxlocal.yaml`. The warning names that full path and tells you to move or delete it yourself. ParslBox never moves or deletes it automatically. The destination marker contains `local_root`, `remote_root`, and `created`. ParslBox checks the database location and the SQLite project identity derived from `created`. The marker identifies the selected database, not the host. Direct submission still requires PBS or SLURM access.

Older HPC copies without a marker use direct submission. A later successful push writes the destination marker. `pbx remote` project-management commands refuse to manage the HPC copy.

The CLI command is `pbx remote` only. `--no-local` and `no_local` were removed. Python and MCP `local_*` names are unchanged.

The `local` system profile is separate from these remote-authoring projects. It uses an ordinary workstation config and database without project markers and runs on the current Linux, WSL, or macOS host. See the [local PC workflow](local-pc-workflow.md). Remote execution still uses an HPC PBS or SLURM profile and the routing above.

### Check progress and synchronize

```bash
pbx remote status
pbx remote pull
pbx ls
```

`status` compares local and remote drift and can recommend `pull before you push` or `push to send your changes up`. `pull` brings back database statuses and scheduler IDs, not trajectories or logs. Output files remain on HPC.

Use `pbx remote push` after editing job records when a separate submission is not wanted. Push and pull refuse to overwrite a side that changed since the last sync. There is no merge. `--force` overrides drift guards when one side is deliberately authoritative, never a different database project identity.

Submission has no `--force` option. On a drift conflict, inspect `status`, pull remote progress, or deliberately use `pbx remote push --force` before retrying. Force does not bypass a project-identity mismatch. Do not overwrite a database while an allocation is writing to it unless discarding that progress is intended.

## Part 4 - Sending your input files too

Skip this part when job directories already exist on HPC. Database synchronization needs only Compute. Directory transfer additionally needs both collections, the remote extra, and `PBX_GLOBUS_CLIENT_ID`.

### Register a Native App

Register a thick client or script at <https://app.globus.org/settings/developers>. Use the auth-code redirect `https://auth.globus.org/v2/web/auth-code` and export the resulting client ID:

```bash
export PBX_GLOBUS_CLIENT_ID="<client id>"
```

The client ID identifies the application and is not a client secret. User authentication and collection permissions still apply.

### Register the collections

Install and configure [Globus Connect Personal](https://www.globus.org/globus-connect-personal) on the authoring machine when its filesystem is not already registered. Run `globusconnectpersonal -setup`, then `-start`, and record the local collection UUID. Ensure the collection shares the project paths.

Obtain the HPC collection UUID from facility documentation or <https://app.globus.org/collections>. Add both values to `.pbxlocal.yaml`:

```yaml
transfer_local: "<local collection UUID>"
transfer_remote: "<remote collection UUID>"
transfer_remote_root: null
```

A collection can publish a subtree rather than the whole filesystem. For example, a collection rooted at `/lus/flare/projects` addresses `/lus/flare/projects/ABC/you/proj1/run_a` as `/ABC/you/proj1/run_a`. Only Transfer paths use that relative form. The database and scheduler retain absolute paths.

### Detect or set the collection root

Detection runs only when selected directories are sent and no `transfer_remote_root` is recorded. The first directory push tries each prefix of `remote_root`, shallowest first. It accepts a candidate when the collection lists `job_database_pbx-local.db` at the same uncompressed byte size as the database just written through Compute. This filename-and-size match is a heuristic, not proof of the same filesystem. The detected root is saved as `transfer_remote_root` in `.pbxlocal.yaml`.

Setting `transfer_remote_root` manually skips detection and its validation check. Use the filesystem path that the collection exposes as its own `/`. Globus Connect Personal commonly serves a whole filesystem and needs no separate local root setting.

See [How the collection root is found](#how-the-collection-root-is-found) for the failure behavior.

### Push directories

```bash
pbx remote push --with-dirs
pbx remote push --with-dirs --apps lammps-kk --tags 'batch*' --sync-level mtime
pbx remote push --with-dirs --no-wait
```

Only directories for matching `Ready` and `Restart` jobs are selected by default. `--apps` and `--tags` narrow the selection, and tag globs are expanded against the database. Missing local directories are reported and skipped. Paths outside the remote project root are reported as outside and are not transferred. Transferring the project root or one of its ancestors is refused because it would include the database and metadata.

Read the selection report before submitting. Its total count covers the database, while its matched and present counts cover the selected directories. A small send count can simply mean that most jobs are `Done` or failed a filter.

Each directory is one recursive Transfer item. At the default batch size, each task contains up to 500 items. Without `--no-wait`, all tasks share one 1800-second deadline, with polling every 10 seconds. `--no-wait` returns after submission. Interrupting the client does not cancel a task already accepted by Globus. Monitor tasks at <https://app.globus.org/activity>.

The database is pushed before directory transfer. If directory transfer fails, the database can already be updated and the sync is recorded. A failure is not a rollback of the database push.

### Sync levels

| Value | Comparison |
|---|---|
| `exists` | Filename only |
| `size` | Filename and byte count |
| `mtime` | Filename, size, and modification time |
| `checksum` | Content checksum on both ends |

`checksum` is the default and reads every file on both ends. `mtime` avoids that read when large files are already present. The Transfer request also sets `verify_checksum=True`. `pbx qsub --push-dirs` always uses `checksum`; use a separate `pbx remote push` when another level is appropriate.

The selection report examines local directory existence, while `checksum` compares content on both ends for the selected transfer items. Remote output files are not pulled or merged.

## Part 5 - When something is refused

### The remote database has changed

Pull before pushing when remote work finished after the last sync. Pushing an older authoring copy would discard that work. The reverse conflict on `pbx remote pull` means local edits would be overwritten, so push first. If both sides changed, choose the authoritative side explicitly because no merge exists.

A project with no sync history and a non-empty destination is also refused because ParslBox cannot establish ownership. Use `--force` only after verifying the intended project and direction.

### A transfer makes no progress

A wrong collection root can appear as `PERMISSION_DENIED` while Globus retries the path. Check the reported `nice_status`, collection root, and collection availability. `PAUSED_BY_ADMIN`, `ENDPOINT_ERROR`, and `CONNECTION_FAILED` point to different facility or endpoint problems.

Clear a manually supplied `transfer_remote_root` and retry detection when the root is wrong. Check the task itself at <https://app.globus.org/activity> before retrying a client command.

### The database or marker is wrong

A foreign database at the remote root fails the project-identity check even with `--force`. Confirm `remote_root` and select the intended project's database instead.

For CLI commands, a directory-shaped `PBX_DB_PATH` in a marked project resolves to the wrong ordinary filename and is refused before synchronization or submission. A moved `.pbxlocal.yaml` or mismatched `.pbxremote.yaml` is also refused. Use the recorded authoring root and the explicit `job_database_pbx-local.db` filename. MCP `use_database` has the separate marked-directory behavior described above. ParslBox does not remove a stray marker automatically.

## Part 6 - Background

### Database snapshots and payloads

Push and pull use `VACUUM INTO` to create a consistent SQLite snapshot, gzip it, and transport it as base64 through Compute. Replacement removes stale `-wal` and `-shm` sidecars before installing the snapshot.

Current `parslbox/local/compute.py` sets `MAX_PAYLOAD_BYTES = 8 * 1024 * 1024` and comments a 10 MB Globus service cap. The gzip byte length is compared with that constant before base64 encoding; the base64-expanded size is not the value checked. Moving an oversized database through Transfer instead is not implemented, so the error requires manual handling.

An older local note recorded about 1.4 MB on the wire for 100,000 jobs with full-length HPC paths. The measurement was not repeated for this revision and is not a current size guarantee.

Current `ComputeClient` uses `PureSourceTextInspect`. Remote functions are shipped as source text and keep their imports inside the function bodies. The source-text path does not establish behavior for older dill-based configurations.

### Change detection

SQLite WAL mode can leave the main database file's mtime unchanged after commits. The sync guard therefore compares `MAX(timestamp)` and `COUNT(*)` with the last recorded fingerprints. Project identity is checked separately through `PRAGMA user_version`.

The timestamp has one-second resolution. The guard is intended to catch work performed between user actions, not to prove that no two changes occurred within one second.

### How the collection root is found

A Transfer collection does not expose a reliable filesystem-root field through the path used here. When detection runs, ParslBox tries candidate prefixes of `remote_root` and rewrites each candidate to a collection-relative listing path.

A directory match alone is insufficient because project names can repeat across filesystems. The heuristic also requires `job_database_pbx-local.db` at the exact uncompressed byte size of the database just written through Compute. Matching the filename and size does not prove the same filesystem. If no candidate matches, the error lists the paths tried and asks for a manual `transfer_remote_root` or a collection on the same filesystem as the endpoint.

### Limits

- One remote machine is configured per project.
- Database push and pull do not merge changes.
- Directory pull and output-file retrieval are not implemented.
- Directory transfer requires a user-registered Native App client ID in the current implementation.
- Update ParslBox in the authoring, endpoint, and any separate direct-submission environments before using the workflow.
