# Opt-in Slurm campaign

The `slurm` branch provides `job_test/slurm/campaign.py`, `probe.py`, and `hook_app.py` for opt-in ParslBox tests on Kestrel GPU and Perlmutter. It checks central processing unit (CPU) and graphics processing unit (GPU) packing, host random-access memory (RAM) admission, Compute Unified Device Architecture (CUDA) visibility, and managed hooks. Submission requires confirmation. The guide specifies expected checks and claims no site results.

## Cases

Use a fresh absolute root for every attempt. Verify against the actual Slurm grant.

| Case | Requested allocation | Expected check |
|---|---|---|
| `pack` | One node, 64 CPUs, 2 GPUs, 16G host RAM | Concurrent pairs overlap with disjoint CPU and GPU assignments. |
| `memory` | One node, 64 CPUs, 2 GPUs, 16G host RAM | Two memory-touching jobs serialize under managed RAM admission. |
| `multi` | Two nodes, full CPUs per node, 4 GPUs per node, 16G host RAM per node | Full-node and two-node jobs report complete rank and host coverage. |
| `oversized` | One node, 32 CPUs, 1 GPU, 8G host RAM | The full-node CPU job stays `Ready` without rank files, and the fitting companion completes. |

For managed, non-exclusive shared `pack`, `verify` returns `ok: false` unless the recorded grant is partial in both CPU and GPU.

## Managed steps and integration

- The batch-time reader uses the Slurm environment and `scontrol` for actual per-host CPU/GPU/RAM grants. It refuses missing or inconsistent grants. Installed hardware is not a fallback.
- CPU, GPU, and RAM admission are independent per-host checks. Full-node plans lock hosts, and all reservations persist until named steps disappear.
- Native `srun` sets binding, memory, and GPU visibility; the ledger assigns no Linux device identifiers. Managed mode refuses Message Passing Interface (MPI) wrappers and disable rules. It supports batch-local workers and the `perlmutter-gpu-srun` profile with one manager per allocated compute node and local workers.
- Managed `slurm-probe` preprocess/postprocess hooks from `hook_app.py` run as separate exact, one-CPU/no-GPU `srun` steps. Verification requires JavaScript Object Notation (JSON) markers `hook-pre.json` and `hook-post.json` with a job host, one CPU, no CUDA devices, and step identifiers distinct from rank steps.

On Perlmutter, `perlmutter-gpu` and `perlmutter-gpu-srun` automatically use the managed app engine when the selected apps use native `srun` and none is ORCA. No YAML edit is needed. Submit native `srun` apps separately from apps that use other launchers or ORCA. For distributed workers, the outer manager `srun` is GPU-free and uses `--overlap`; application `srun` steps use `--exact` without `--overlap`. The probe commands below target only `perlmutter-gpu`, while the mixed kit covers distributed workers.

Regular Kestrel configs remain legacy pending the rollout check. The probe and mixed kits explicitly select managed mode on Kestrel, and the probe kit also does so on Perlmutter unless `--legacy` is supplied. Do not add a stanza solely to enable managed mode on Perlmutter. Existing explicit legacy remains available for diagnostic A/B comparisons.

Existing managed profiles may set `slurm_steps` fields including `cpu_bind: threads`, `runner_memory_mib: 2048`, and `worker_limit: 8`. The `*_mib` fields use mebibytes. Runner memory is reserved on the batch host, with no extra deduction for each remote worker node. The `worker_limit` cap applies to step launchers, not application ranks. For profiles that already have a stanza, `step_memory_mib` sets a profile default; `app.system.slurm_step_memory_mib` overrides it for an app.

`memory_mib` records the Slurm allocation, while `job_cgroup_memory_mib` records a readable enforced cgroup-v2 cap on the batch node. Default step memory multiplies the larger of the CPU and GPU fractions of the host grant by usable RAM after runner headroom. Usable RAM uses the lower allocation or cap when both are available. Multi-host steps use the minimum proportional default across selected hosts for uniform `--mem`. Explicit overrides must fit every selected host.

Registration writes `ROOT/config.yaml`, replacing profile `slurm_steps` and `sched_opts` and clearing the Python app memory override. Inspect that copy for effective values. Outside the campaign's explicit settings, omitting `slurm_steps` preserves legacy behavior except for the automatic Perlmutter profiles above. Exactly `{mode: legacy}` explicitly selects legacy behavior. The campaign does not auto-size `sbatch` allocations.

Install the same checkout revision in the submitting and compute environments. Use absolute `--config` and `--root` paths. Compute nodes need read access to the checkout and write access to the root. Managed registration records an absolute `hook_app.py` path and copies `probe.py` into each job directory.

## Site preflight

Use a disposable working config with `kestrel-gpu` or `perlmutter-gpu` and its `python` app configured, including `pbx_python_env_setup`. Generated configs are scaffolds. Do not edit `~/.parslbox/config.yaml` or `ROOT/config.yaml` to repair attempts.

Verify account, partition, Quality of Service (QOS), constraints, memory, and walltime. Do not guess live queue names.

- [NERSC Perlmutter running jobs](https://docs.nersc.gov/systems/perlmutter/running-jobs/) says one- or two-GPU jobs should request `shared` QOS. Confirm current CPU, memory, and walltime limits before using `--qos shared` for `pack`, `memory`, or `oversized`. Do not assume support for `multi`.
- [Kestrel running jobs](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/Running/) documents shareable GPU nodes and explicit partial-node CPU/RAM requests. It says `--exclusive` grants all node CPUs/GPUs but only requested system RAM. Verify current partition and QOS policy.
- Debug limits are site-specific for jobs, nodes, GPUs, and walltime. Verify eligibility before selecting a debug queue.

## Command interface

Run from the repository root. `|` marks choices and square brackets mark options. `--mpi-check` is limited to `multi`.

```text
python job_test/slurm/campaign.py plan --site kestrel|perlmutter --case pack|memory|multi|oversized --root /absolute/fresh/path --config /absolute/config.yaml --account PROJECT --partition PARTITION [--qos QOS] [--exclusive] [--legacy] [--mpi-check]
python job_test/slurm/campaign.py register --site kestrel|perlmutter --case pack|memory|multi|oversized --root /absolute/fresh/path --config /absolute/config.yaml --account PROJECT --partition PARTITION [--qos QOS] [--exclusive] [--legacy] [--mpi-check]
python job_test/slurm/campaign.py submit --root /absolute/fresh/path --confirm
python job_test/slurm/campaign.py verify --root /absolute/fresh/path
```

`ROOT` is the fresh absolute path. `plan` prints JSON without creating the root. `register` creates the root and artifacts. Use a fresh root for every attempt.

`submit` checks the Git revision and writes `submission-started.json` before submission. The campaign normalizes the batch identifier in the ParslBox Python application programming interface (API) result, stores it in `submission.json`, and uses it for grant/rank comparisons. A changed checkout needs a new root. Scheduler acceptance does not prove probe execution.

Run `verify` after batch output is complete. It exits nonzero on failed checks. For `multi`, `--mpi-check` adds communicator and `allreduce` checks to two-node jobs. Build or load `mpi4py` in the compute environment against the MPI stack used by `srun`, with a matching Process Management Interface (PMI). Verify MPI/PMI compatibility before submission. Default probes record rank launch and omit MPI collective checks.

## Evidence and scope

| Artifact | Evidence |
|---|---|
| `ROOT/campaign.json` | Site, case, mode, allocation, jobs, dependencies, and revision |
| `ROOT/jobs.db` | ParslBox states, including oversized `Ready` |
| `ROOT/JOB/probe-rank-*.json` | Rank host/batch/step, timing, affinity, CUDA, optional MPI, errors, and memory |
| `ROOT/JOB/hook-pre.json`, `ROOT/JOB/hook-post.json` | Managed one-CPU, no-GPU preprocess/postprocess steps |
| `ROOT/run/slurm_grant.json` | Managed actual per-host CPU/GPU/RAM grant |
| `ROOT/submission-started.json`, `ROOT/submission.json`, `ROOT/run/submit.sh` | Intent, normalized API response, and rendered batch |
| `ROOT/run/log.pbx`, `ROOT/run/pbx_scheduler.out`, and job stdout/stderr | Dispatch, step, application, and scheduler diagnostics |

Each rank records CPU affinity, `CUDA_VISIBLE_DEVICES`, and universally unique identifiers (UUIDs) for CUDA devices. For every expected visible device, the probe performs a four-byte driver allocation, write, host readback, and free. Device-memory capacity is not measured.

CUDA visibility, UUIDs, and driver operations do not certify device cgroup isolation on all sites. Slurm `--mem` and case-table figures describe host RAM allocation, while readable cgroup-v2 `memory.max` data describe enforced caps. Neither describes video random-access memory (VRAM). Coverage is CUDA only, with no AMD or Intel GPU claims. Unreadable cgroup-v2 memory evidence produces a `verify` note.

No custom LAMMPS case is included. Separate reruns may use the same configured environment, outside campaign verification.

## Exclusivity, legacy baselines, and failures

Exclusivity changes the grant. Use `--exclusive` only for `pack` and `multi`, and inspect managed `slurm_grant.json`. The driver rejects it for `memory`, `oversized`, debug partitions, and `shared` QOS.

Use a separate fresh root for `--legacy` diagnostic comparisons. Legacy can fail, especially CPU/GPU isolation. Differences do not establish root causes.

No automatic status resets occur. Preserve roots, rank files, databases, and logs. After timeouts or uncertain submission, inspect submission records, database, read-only scheduler state, and logs before retrying. Use a fresh root for authorized reruns instead of resetting `Failed`, `Killed`, or `Ready` jobs.
