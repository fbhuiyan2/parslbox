# Agentic usage

ParslBox provides an MCP server and three standalone skills for AI agents:

- `parslbox-cli` covers `pbx` shell commands.
- `parslbox-api` covers the Python `ParslBox` API.
- `pbx-setup` covers installation and config authoring.

Install MCP dependencies with `pip install ".[agentic]"`. Skill sources live under [`skills/`](../skills).

## MCP server

Start the server in one of these modes:

```bash
# HTTP on the default port 9795
python -m parslbox.mcp.mcp_server

# HTTP on another port
python -m parslbox.mcp.mcp_server --port 8080

# stdio for editor and agent integration
python -m parslbox.mcp.mcp_server --stdio
```

Exposed tools are `list_systems_and_apps`, `use_database`, `add_jobs`, `submit_pbs_job`, `submit_slurm_job`, `cancel_pbs_job`, `cancel_slurm_job`, `remove_jobs`, `update_jobs`, `get_resource_requirements`, `get_command_lines`, `run_local`, `filter_jobs`, `list_jobs`, `get_job`, `get_jobs`, `local_init`, `local_status`, `local_push`, and `local_pull`.

### Database selection

The server binds to `PBX_DB_PATH` at startup. It does not follow the caller's working directory or later exports in another process. The CLI re-reads its environment on each invocation.

`use_database` changes the binding for the rest of the server session:

```text
use_database(path="/lus/flare/projects/kappa-cusic")   # or a .db file
```

For MCP `use_database`, a directory containing `.pbxlocal.yaml` or `.pbxremote.yaml` resolves to `job_database_pbx-local.db`. Any other directory resolves to `job_database_pbx.db`. The marked-directory rule is specific to MCP; CLI directory resolution appends `job_database_pbx.db`, and marked project commands refuse that wrong filename. Relative paths and missing databases are refused so a typo cannot silently open an empty project. Pass `create=true` to create an ordinary database deliberately, or `config_path` when the project declares custom apps in its own `config.yaml`.

An invalid `.pbxremote.yaml`, including a missing or mismatched database, prevents startup when that database is selected. `use_database` refuses the switch and keeps the previous binding. `create=true` does not bypass destination validation.

MCP uses the pre-existing YAML set by `PBX_CONFIG_PATH` or selected with the `config_path` field of `use_database`. It does not generate or repair that file. Tool schemas suggest built-in profile names, with `submit_pbs_job` suggesting PBS profiles and `submit_slurm_job` suggesting Slurm profiles. The scheduler-specific suggestions guide argument selection. Profile suggestions do not validate the YAML or check the live target system.

Every job tool prefixes its answer with the selected database:

```text
db: kappa-cusic (/lus/flare/projects/kappa-cusic/job_database_pbx.db)
```

Check this line before acting on a result. Call `use_database` if it names the wrong project.

### Local execution on the server host

`run_local` executes registered code on the MCP server host, never on the caller's machine. It blocks until the local runner stops, modifies job statuses, and writes logs on the server. The `config` argument defaults to `local`. Other schema fields are `run_dir`, `apps`, `tags`, `retries`, `walltime_seconds`, `dynamic`, and `loglevel`.

Inspect the active database and config binding before calling it. Pass `config_path` when the project needs its own config, because omitting it keeps the current config.

```text
use_database(params={"path": "/abs/jobs.db", "config_path": "/abs/config.yaml"})
run_local(params={"config": "local", "tags": ["local-cpu-demo"]})
```

Check the returned `db:` line before acting on the result. Local execution requires an ordinary workstation database without remote-project markers. A client request timeout does not guarantee cancellation. Inspect `list_jobs` and the server-side `log.pbx` before retrying.

`get_resource_requirements` with `system="local"` and `get_command_lines` with `system="local"` also use the server host. Sizing checks individual fit and is not proof that a job can run. Previews assume an idle server, may not predict the GPU free at dispatch, and do not reproduce environment-file or hook orchestration.

The `local_*` tools remain Globus remote-project operations. They do not invoke the workstation runner. `submit_pbs_job` and `submit_slurm_job` remain HPC scheduler interfaces. See the [local PC workflow](local-pc-workflow.md) for CLI and Python examples.

### HPC launch previews

`get_command_lines` renders HPC launch commands without running them. Slurm previews render each job independently against synthetic profile capacity with placeholder hosts. They do not reproduce cross-job packing, runtime binding, or the actual Slurm grant.

For an exact native `srun` step, the preview omits `--mem` when `<app>.<system>.slurm_step_memory_mib` is unset because runtime derives the request from the actual grant. A positive integer override adds a numeric `--mem` value in MiB. MCP prints a separate note when an exact-step preview has no override.

### Remote projects and removed arguments

The four `local_*` tools manage the authoring copy of a [remote project](remote-workflow.md). The MCP `local_init` schema asks for an absolute `directory` because the server's working directory may differ from the caller's. The Python layer normalizes relative paths with `Path(directory).absolute()` rather than rejecting them in the schema. Use absolute paths in MCP calls so the intended project root is unambiguous.

`submit_pbs_job` and `submit_slurm_job` route by the selected database:

- A valid authoring marker pushes, submits through Globus Compute, and pulls.
- A valid HPC destination marker or no marker submits directly from the server and needs scheduler access.
- An invalid destination marker refuses submission.
- A valid destination marker takes precedence over a stray authoring marker and reports a warning.

One `submit_slurm_job` batch can mix exact native `srun` steps, OpenMPI `mpirun`, MPICH `mpiexec`, and self-launching apps. PBX resolves launchers per job. Self-launching apps choose their own launch behavior, and the system/app configuration supplies the backend for prefix consumers. No special submission argument is required.

After direct submission, inspect the `apps:` summary. A missing app block or app-specific system entry does not prevent submission, but execution can fail. The summary reports `NO APP BLOCK` or `NO SYSTEM ENTRY` and can leave the executable unset. A missing top-level system block is different and raises a validation error before scheduler submission. The summary reports configuration state rather than providing a live execution check.

The `local_*` tools refuse to manage the HPC copy. `no_local` was removed from both submission tools and has no replacement argument. Python `local_*` names are unchanged. The separate `local` system profile uses an ordinary workstation database and `run_local`, not these Globus project tools.

See [`examples/chemgraph_parslbox_example/`](../examples/chemgraph_parslbox_example/) for an HTTP client example. Its checked-in client uses port 9005, so align the server and client ports rather than copying the default blindly.

### Tool arguments and failures

Each tool description ends with an argument list generated from its schema. Arguments sit inside one `params` object. The text list repeats the JSON schema because some models do not follow its `$ref` and otherwise malform the call.

`remove_jobs` and `update_jobs` accept plain IDs, ranges, or a mixture:

```python
update_jobs(params={"job_ids": [1, 2, "5-10"], "ngpus": 6})
```

One `update_jobs` call applies the same change to every ID. Ranges cannot extend past the last database ID. `remove_jobs` is all-or-nothing and names missing IDs in range notation.

Unknown arguments are rejected with the valid names:

```text
Unknown argument(s) ['nodes', 'tags']. Valid arguments: ['app', 'app_args',
'config', ..., 'ngpus', 'nnodes', ..., 'tag']
```

Schema validation prevents mistakes such as `nodes=4` being silently ignored in favor of the default `nnodes=1`.

`add_jobs` exposes `parent_tag`, but the shared validator currently adds only jobs already marked `Done` at registration. It does not enroll pending jobs with that tag or update dependencies as they finish; no matching `Done` jobs produces a warning and no tag-derived parents. The schema description says "Wait for all jobs with this tag to complete", which is broader than the implementation. Use explicit `parents` IDs for pending dependencies.

## Add the MCP server to Claude Code

The ParslBox behavior above comes from the checked-in implementation. The harness settings below are integration examples, not behavior verified by this checkout. Confirm supported keys, scope, timeout units, environment variables, skill paths, and reload commands against your installed harness's documentation.

A Claude Code user-scope example is:

```bash
claude mcp add-json parslbox -s user '{"command":"/path/to/your/parslbox_env/bin/python","args":["-m","parslbox.mcp.mcp_server","--stdio"],"cwd":"/path/to/parslbox-repo-dir"}'
```

Replace `command` with the Python from the activated ParslBox environment and `cwd` with the local checkout. Confirm the `add-json` syntax and connection-check command in your Claude Code documentation.

For project-scoped discovery, the checked-in [`.mcp.json`](../.mcp.json) is a template, not a ready-to-run configuration. Replace its `command` and `cwd` placeholders and verify that your Claude Code version accepts `mcpServers` and project-scoped discovery before launching from the checkout.

## Add the MCP server to OpenCode

The [OpenCode V2 MCP reference](https://opencode.ai/docs/mcp-servers) uses `mcp.servers` for per-server settings. This example uses the native V2 shape:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "parslbox": {
        "type": "local",
        "command": [
          "/path/to/your/parslbox_env/bin/python",
          "-m",
          "parslbox.mcp.mcp_server",
          "--stdio"
        ],
        "cwd": "/path/to/parslbox-repo-dir",
        "environment": {
          "PBX_DB_PATH": "/path/to/job_database_pbx.db",
          "PBX_CONFIG_PATH": "/path/to/config.yaml"
        },
        "timeout": {
          "startup": 30000,
          "catalog": 30000,
          "execution": 43200000
        }
      }
    }
  }
}
```

Replace the example paths with absolute values for your checkout and environment. `cwd` and `environment` are optional. The V2 shape omits `enabled`; `disabled: true` disables a server, and the default is connected. Timeout values are milliseconds. `startup` and `catalog` default to 30000, while `execution` defaults to 12 hours, or 43200000 ms.

### Environment, warm-up, and timeouts

The server reads `PBX_DB_PATH` and `PBX_CONFIG_PATH` at startup. OpenCode V2 accepts the optional per-server `environment` map shown above. Environment inheritance in other harnesses depends on that harness.

1. Set absolute `PBX_DB_PATH` and `PBX_CONFIG_PATH` values before launching the harness:

   ```bash
   export PBX_DB_PATH=/path/to/job_database_pbx.db
   export PBX_CONFIG_PATH=/path/to/config.yaml
   ```

2. Run one `pbx ls` in that shell. Cold imports and metadata lookups can be slow on shared filesystems, and the first request may otherwise hit the client timeout.

3. Allow about 120 seconds for cold starts. The following example sets `MCP_TIMEOUT` and `MCP_TOOL_TIMEOUT` to 120000. This checkout does not verify that Claude Code reads either variable, so confirm their names and units in its documentation. OpenCode V2 instead uses the per-server `timeout` object shown above:

   ```bash
   export MCP_TIMEOUT=120000
   export MCP_TOOL_TIMEOUT=120000
   ```

A combined Claude Code launch looks like this:

```bash
export PBX_DB_PATH=/path/to/job_database_pbx.db
export MCP_TIMEOUT=120000
export MCP_TOOL_TIMEOUT=120000
pbx ls
claude
```

## Install the skills

Each skill directory works on its own. The `pbx` skill covers day-to-day operations, including status reports, job updates, sizing, and submission.

The installer detects supported harnesses and symlinks by default:

```bash
scripts/install-skills.sh
scripts/install-skills.sh --harness claude,opencode
scripts/install-skills.sh --all
scripts/install-skills.sh --copy
scripts/install-skills.sh --list
scripts/install-skills.sh --check
scripts/install-skills.sh --uninstall
```

In Claude Code and OpenCode, try `/pbx what is the status of this project?` after installation. Claude Code exposes the `pbx` skill directly. For OpenCode the installer also places a command in `~/.config/opencode/commands/pbx.md` (under `$XDG_CONFIG_HOME` if set). No manual command file or settings change is needed. The command requires OpenCode 2.7.0 or later on `PATH`; older or unrecognized versions get the skill only. Rerun the installer after upgrading. If the command does not appear, use `/reload` in OpenCode or `/reload-skills` in Claude Code. Other harnesses use their own skill invocation syntax.

Symlinks track repository updates. Rerun the installer to refresh `--copy` installations. `--list` shows the OpenCode command, and `--check` reports if it is missing, stale, unmanaged, or unsupported by the detected OpenCode version. The installer leaves user-owned commands and locally edited command copies alone. `--uninstall` removes commands installed by this script that still match the installed version.

## Agent operating practices

- **Batch shared settings.** One `add_jobs` call with a `paths` list avoids repeated round trips when app, config, and resources are shared.
- **Use absolute bulk paths.** `all:<dir>` adds every subdirectory of `<dir>`. Bare `all` resolves against the server's working directory.
- **Add sequentially.** Concurrent writers contend for SQLite's single-writer lock and increase timeout risk.
- **Expect synchronous calls to time out on large batches.** Inserts commit individually, so a client timeout does not prove rollback.
- **Verify before retrying.** Query with `list_jobs` or `filter_jobs`. The `(path, in_file)` uniqueness constraint prevents duplicate rows, although re-adding an existing job reports a failure.
- **Check sync direction before pushing or pulling.** `local_status` is read-only. Push and pull refuse to overwrite a side that changed since the last sync rather than merging.
- **Use smaller batches when timeouts persist.** OpenCode V2 separates `timeout.startup`, `timeout.catalog`, and `timeout.execution` into millisecond limits rather than one metadata-only timeout.
