# Local PC workflow

Use the `local` profile to run one-node jobs directly on a Linux, WSL, or macOS laptop or workstation. No PBS or SLURM allocation is involved. The profile is separate from `pbx remote` and Globus HPC projects. Use an ordinary SQLite database with no `.pbxlocal.yaml` or `.pbxremote.yaml` marker.

Run these steps in Bash on Linux or WSL, or in Bash or Zsh on macOS. Under Windows, work inside WSL with Linux paths and runtimes, not native PowerShell.

## Isolate the config and database

Activate the ParslBox Python environment on this machine before running `pbx`. The example creates a fresh demo below `$HOME`. Choose another absolute parent if preferred. Use a new demo name if that directory already exists.

```bash
cd "$HOME"
DEMO="$PWD/pbx-local-demo"
mkdir -p "$DEMO/config" "$DEMO/db" "$DEMO/runs" "$DEMO/cpu-job" "$DEMO/gpu-job"
export PBX_CONFIG_PATH="$DEMO/config"
export PBX_DB_PATH="$DEMO/db/jobs.db"
pbx config
```

In the interactive wizard, select `local` as option 1 and select `python`. The `local` profile can coexist with HPC profiles in the same config. The exports are independent absolute paths. Repeat them in each new shell. Config generation does not probe hardware.

Generated local apps default to `launcher: direct`. Activate interpreters on this machine. Fill `executable_path` for compiled apps and use normal `environment_setup` or job environment files. Local blocks have no scheduler activation placeholder.

## Register a CPU job

Create a self-contained status script and a benign environment file. The explicit `--envfile` prevents the Python registration prompt.

```bash
cat > "$DEMO/cpu-job/status.py" <<'PY'
from parslbox.apps.utils import report_status
report_status('done')
PY
printf ':\n' > "$DEMO/env.sh"

pbx add "$DEMO/cpu-job" --app python --config local \
  --input status.py --envfile "$DEMO/env.sh" \
  --tag local-cpu-demo --nocc 0.25
```

`--nocc 0.25` requests 0.25 CPU occupancy for admission against the process-visible logical CPU count. It does not set CPU affinity.

## Preview and run

```bash
pbx ls
CPU_ID=$(pbx filter --tag local-cpu-demo)
pbx info "$CPU_ID" --req local
pbx info "$CPU_ID" --cmdline local
pbx run --config local --tags local-cpu-demo --run-dir "$DEMO/runs/cpu"
pbx ls
cat "$DEMO/cpu-job/pbx_job_${CPU_ID}.out"
cat "$DEMO/runs/cpu/log.pbx"
```

`--req` checks individual fit against the calling process and is not proof that a job can run. `--cmdline` builds a command and mask for an idle host without submitting or changing the database. It may not predict which GPU is free at dispatch and does not reproduce environment-file or hook orchestration.

The run is batch-free and blocks until the runner stops. The tag and run directory are optional. Do not pass `--ngpus` to `pbx run`. GPU resources belong to `pbx add`. Inspect `log.pbx`, per-job `.out` and `.err` files, and `pbx ls` status. `Running` can appear once the future exists even while execution is pending.

## Optional GPU registration

Use a separate directory and input so the database uniqueness constraint cannot collide with the CPU job. Run these commands only when exactly one usable GPU backend is visible.

```bash
cat > "$DEMO/gpu-job/gpu_status.py" <<'PY'
from parslbox.apps.utils import report_status
report_status('done')
PY

pbx add "$DEMO/gpu-job" --app python --config local \
  --input gpu_status.py --envfile "$DEMO/env.sh" \
  --tag local-gpu-demo --ngpus 1
GPU_ID=$(pbx filter --tag local-gpu-demo)
pbx info "$GPU_ID" --req local
pbx info "$GPU_ID" --cmdline local
pbx run --config local --tags local-gpu-demo --run-dir "$DEMO/runs/gpu"
```

The script reports status without executing a GPU kernel, so a `Done` result does not validate GPU computation.

Positive `--ngpus` and `--nocc` conflict. With both omitted, no backend means full CPU. Exactly one usable backend requests all its GPUs. Mixed backends require explicit CPU selection such as `--nocc 1`. ParslBox does not select among mixed GPU backends. A job requesting all GPUs reserves the full node and runs alone in the ParslBox queue.

## Launch and visibility limits

- Linux and WSL runtime masks expose assigned devices. CUDA uses checked UUIDs. Level Zero and ROCm selectors are verified against the hardware snapshot before GPU launch. Unsupported or ambiguous mappings fail rather than guess. CPU jobs receive masks that hide supported runtime devices.
- The masks control runtime visibility, not security isolation. Drivers and applications must honor them.
- macOS Metal requests are budgets only. ParslBox provides no device selection, pinning, or isolation. The app chooses the device and may see GPUs even for CPU-budget jobs.

`launcher` defaults to `direct` when omitted, including older YAML. Direct execution does not use MPI even when ranks are stored. Set `launcher: mpirun` per app to opt in. OpenMPI `mpirun` must be on `PATH` after environment setup, and ranks remain unpinned. Linux and WSL can add a per-rank GPU wrapper when `mpi.use_gpu_wrapper` is set. ORCA preserves its own launcher. Check the executable build for backend and launcher support.

## Stop, retry, and lifecycle

Local walltime is optional and must be positive with `--walltime-seconds`. Omission means unlimited. It is checked at runner checkpoints, not enforced as a hard deadline. Local runs reject `--respawn`. Respawn is not task retries or manual restart. `qsub` and `sbatch` remain HPC-only.

Dynamic discovery is the default. `--static` claims the initial set once. A per-user host lock allows one local runner across databases.

Ctrl-C and SIGTERM are designed to stop owned workload process groups. Reconciliation is limited to the run's `local_<uuid>` owner ID. It maps `Running` to `Killed` and never-started `Submitted` or `Resubmitted` claims back to `Ready` or `Restart`, while terminal rows stay unchanged. An external SIGKILL of the runner and daemonized children are not covered. The CLI returns 130 after Ctrl-C or 143 after SIGTERM when shutdown completes.

Setting a job back to `Ready` opens `pbx_job_<id>.out` and `.err` in write mode and overwrites them. A successful `Restart` continuation appends to those files only when the app implements its restart hook. Apps without that hook fail instead.

## Python and MCP

Python uses the instance's absolute config and database paths and blocks while code executes on this host:

```python
from parslbox.api import ParslBox

pbx = ParslBox(config_path="/abs/config.yaml", db_path="/abs/jobs.db")
result = pbx.run(config="local", tags=["local-cpu-demo"], run_dir="/abs/run")
```

The result contains `run_id`, `run_dir`, `statuses`, `interrupted`, `reason`, and `signal`. See [api-details.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/api-details.md#run) for the full signature.

MCP `run_local` also blocks, but executes on the server host with the active database and config, never on the caller's machine. Inspect the active `use_database` binding first:

```text
use_database(params={"path": "/abs/jobs.db", "config_path": "/abs/config.yaml"})
run_local(params={"config": "local", "tags": ["local-cpu-demo"]})
```

Local sizing and previews also measure the server. A client request timeout does not guarantee cancellation. Inspect status and logs before retrying. MCP `local_*` tools remain Globus remote-project operations. See [agentic_usage.md](https://github.com/fbhuiyan2/parslbox/blob/develop/docs/agentic_usage.md#local-execution-on-the-server-host).

## Verification boundary

Real Parsl static and dynamic CPU dependency runs completed. WSL2 direct CPU and CUDA Python smoke jobs reported `Done` without walltime. Runtime probes checked masks. No GPU kernel ran. WSL2 tests also checked foreground-group SIGINT (Ctrl-C) and SIGTERM during a running CPU job, including child-process shutdown, owner-scoped reconciliation, and lock release. Native Linux and macOS machines, Intel and AMD GPUs, live OpenMPI, and live Aurora were not verified here.
