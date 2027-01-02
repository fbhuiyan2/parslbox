# Targeted Slurm campaign

The `job_test/slurm` kit provides `campaign.py`, `probe.py`, and `hook_app.py` for targeted ParslBox tests on Kestrel GPU and Perlmutter GPU. It checks central processing unit (CPU) and graphics processing unit (GPU) packing, host random-access memory (RAM) admission, Compute Unified Device Architecture (CUDA) visibility, and hooks. Submission requires confirmation. The checks are targeted and do not establish universal enforcement or scaling behavior.

`--site kestrel` selects `kestrel-gpu`, and `--site perlmutter` selects `perlmutter-gpu`. CPU profiles are outside this kit's scope.

## Cases

Use a fresh absolute root for every attempt. Verify against the actual Slurm grant.

| Case | Requested allocation | Expected check |
|---|---|---|
| `pack` | One node, 64 CPUs, 2 GPUs, 16G host RAM | Concurrent pairs report disjoint CPU and GPU selections. |
| `memory` | One node, 64 CPUs, 2 GPUs, 16G host RAM | Two memory-touching jobs serialize under RAM admission. |
| `multi` | Two nodes, full CPUs per node, 4 GPUs per node, 16G host RAM per node | Full-node and two-node jobs report complete rank and host coverage. |
| `oversized` | One node, 32 CPUs, 1 GPU, 8G host RAM | The full-node CPU job stays `Ready` without rank files, and the fitting companion completes. |

The `memory` case sets the app-level `slurm_step_memory_mib` override to 9 GiB (9216 MiB). The kit is self-contained and needs no engine options.

For non-exclusive shared `pack`, `verify` returns `ok: false` unless the recorded grant is partial in both CPU and GPU.

## `srun` steps and integration

- Every Slurm profile retains one native exact application engine for a prefix-consuming app whose resolved Message Passing Interface (MPI) backend is `srun`. The resolved `mpi.backend: srun` always selects that engine for the app, with no YAML selector or mode stanza. Supported native application options keep their existing meaning.
- Each `pbx run` creates one `ResourceManager` per Slurm allocation. The batch-time reader uses the Slurm environment and `scontrol` for actual per-host CPU/GPU/RAM grants. It refuses missing or inconsistent grants. Installed hardware is not a fallback. All jobs share the manager's existing reservation and packing rules.
- Native application and hook steps use `--exact` without `--overlap`. Slurm selects CPU and GPU IDs, and app CPU binding uses Slurm thread binding. ParslBox does not assign Linux device identifiers for these steps.
- The `hook_app.py` preprocess/postprocess hooks run as separate exact, one-CPU/no-GPU `srun` steps. Verification requires JavaScript Object Notation (JSON) markers `hook-pre.json` and `hook-post.json` with a job host, one CPU, no CUDA devices, and step identifiers distinct from rank steps.
- `--site perlmutter` now uses the default distributed `SrunLauncher` layout of `perlmutter-gpu`, with workers distributed across the allocated nodes. The separate `perlmutter-gpu-simple` profile selects batch-local `SimpleLauncher` placement for other workflows. The outer distributed worker `srun` step is GPU-free and uses `--overlap`.
- `create_parsl_future` selects each job's launch path independently of worker placement. Prefix-consuming apps use an exact `srun` step for resolved `mpi.backend: srun` or an `mpirun`/`mpiexec` prefix for OpenMPI/MPICH. Self-launching apps use no ParslBox MPI prefix. No new YAML keys or required API changes are introduced for mixed launcher batches.
- `AppBase.SELF_LAUNCHES_MPI` is optional for built-in and custom apps and defaults to `False`. An app class can set `SELF_LAUNCHES_MPI = True` when it needs no ParslBox MPI prefix. ORCA uses this capability for internal OpenMPI. Existing prefix consumers require no changes. Reservations coordinate packing but do not alone establish launcher enforcement or isolation. PBS and workstation behavior remain unchanged.
- Native app commands accept at most one `--mpi` override. They do not accept raw resource overrides, wrapper settings, or `disable` rules. The optional app-level `slurm_step_memory_mib` setting remains available.

Registration reads the working input YAML without modifying it and writes `ROOT/config.yaml` and the case artifacts. Inspect the root copy for effective values. The campaign does not auto-size `sbatch` allocations.

Use the current ParslBox version from the same checkout revision in the submitting and compute environments. Use absolute `--config` and `--root` paths. Compute nodes need read access to the checkout and write access to the root. Registration records an absolute `hook_app.py` path and copies `probe.py` into each job directory.

## Site preflight

Use a working input config with `kestrel-gpu` or `perlmutter-gpu` and its `python` app configured, including `pbx_python_env_setup`. Generated configs are scaffolds. Do not edit `~/.parslbox/config.yaml` or `ROOT/config.yaml` to repair attempts.

Verify account, partition, Quality of Service (QOS), constraints, memory, and walltime. Do not guess live queue names. Before using this kit, migrate retired `perlmutter-gpu-srun` system and app YAML keys to `perlmutter-gpu` without overwriting existing entries.

- [NERSC Perlmutter running jobs](https://docs.nersc.gov/systems/perlmutter/running-jobs/) says one- or two-GPU jobs should request `shared` QOS. Confirm current CPU, memory, and walltime limits before using `--qos shared` for `pack`, `memory`, or `oversized`. Do not assume support for `multi`.
- [Kestrel running jobs](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/Running/) documents shareable GPU nodes and explicit partial-node CPU/RAM requests. It says `--exclusive` grants all node CPUs/GPUs but only requested system RAM. Verify current partition and QOS policy.
- Debug limits are site-specific for jobs, nodes, GPUs, and walltime. Verify eligibility before selecting a debug queue.

## Command interface

Run from the repository root. `|` marks choices and square brackets mark options. `--mpi-check` is limited to `multi`.

```text
python job_test/slurm/campaign.py plan --site kestrel|perlmutter --case pack|memory|multi|oversized --root /absolute/fresh/path --config /absolute/config.yaml --account PROJECT --partition PARTITION [--qos QOS] [--exclusive] [--mpi-check]
python job_test/slurm/campaign.py register --site kestrel|perlmutter --case pack|memory|multi|oversized --root /absolute/fresh/path --config /absolute/config.yaml --account PROJECT --partition PARTITION [--qos QOS] [--exclusive] [--mpi-check]
python job_test/slurm/campaign.py submit --root /absolute/fresh/path --confirm
python job_test/slurm/campaign.py verify --root /absolute/fresh/path
```

`ROOT` is the fresh absolute path. `plan` prints JSON without creating the root. `register` creates the root and artifacts. Use a fresh root for every attempt.

`submit` checks the Git revision and writes `submission-started.json` before submission. The campaign normalizes the batch identifier in the ParslBox Python application programming interface (API) result, stores it in `submission.json`, and uses it for grant/rank comparisons. A changed checkout needs a new root. Scheduler acceptance does not prove probe execution.

Run `verify` after batch output is complete. It exits nonzero on failed checks. For `multi`, `--mpi-check` adds communicator and `allreduce` checks to two-node jobs. Build or load `mpi4py` in the compute environment against the MPI stack used by `srun`, with a matching Process Management Interface (PMI). Verify MPI/PMI compatibility before submission. Default probes record rank launch and omit MPI collective checks.

## Evidence and scope

| Artifact | Evidence |
|---|---|
| `ROOT/campaign.json` | Site, case, allocation, jobs, dependencies, and revision |
| `ROOT/jobs.db` | ParslBox states, including oversized `Ready` |
| `ROOT/JOB/probe-rank-*.json` | Rank host/batch/step, timing, affinity, CUDA, optional MPI, errors, and memory |
| `ROOT/JOB/hook-pre.json`, `ROOT/JOB/hook-post.json` | Exact one-CPU, no-GPU preprocess/postprocess steps |
| `ROOT/run/slurm_grant.json` | Actual per-host CPU/GPU/RAM grant |
| `ROOT/submission-started.json`, `ROOT/submission.json`, `ROOT/run/submit.sh` | Intent, normalized API response, and rendered batch |
| `ROOT/run/log.pbx`, `ROOT/run/pbx_scheduler.out`, and job stdout/stderr | Dispatch, step, application, and scheduler diagnostics |

Two earlier two-node mixed smoke tests passed on Perlmutter GPU with distributed workers (formerly `perlmutter-gpu-srun`) and batch-local workers (formerly `perlmutter-gpu`). The passes correspond to the layouts now selected by `perlmutter-gpu` and `perlmutter-gpu-simple`, respectively. The smoke tests provide limited evidence and do not establish universal enforcement, isolation, or scaling behavior. The Perlmutter passes do not live-validate the new CPU profiles. The new mixed-launcher path has not been validated on HPC systems, and no mixed-launcher isolation result is claimed for this kit.

Each rank records CPU affinity, `CUDA_VISIBLE_DEVICES`, and universally unique identifiers (UUIDs) for CUDA devices. For every expected visible device, the probe performs a four-byte driver allocation, write, host readback, and free. Device-memory capacity is not measured.

CUDA visibility, UUIDs, and driver operations do not certify device cgroup isolation on all sites. Slurm `--mem` and case-table figures describe host RAM allocation, while readable cgroup-v2 `memory.max` data describe enforced caps. Neither describes video random-access memory (VRAM). Coverage is CUDA only, with no AMD or Intel GPU claims. Unreadable cgroup-v2 memory evidence produces a `verify` note.

No custom LAMMPS case is included. Separate reruns may use the same configured environment, outside campaign verification.

## Exclusivity and failures

Exclusivity changes the grant. Use `--exclusive` only for `pack` and `multi`, and inspect `slurm_grant.json`. The driver rejects it for `memory`, `oversized`, debug partitions, and `shared` QOS.

No automatic status resets occur. Preserve roots, rank files, databases, and logs. After timeouts or uncertain submission, inspect submission records, database, read-only scheduler state, and logs before retrying. Use a fresh root for authorized reruns instead of resetting `Failed`, `Killed`, or `Ready` jobs.
