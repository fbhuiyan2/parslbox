# Mixed Slurm smoke test

Copy the whole `parslbox/job_test/slurm_mixed/` directory to compute-visible project storage. Use the current ParslBox version from the same checkout revision in the login and batch environments. Pass a working site `--config` with correct Message Passing Interface (MPI) and Python setup and a configured LAMMPS executable. `--lammps-app` optionally overrides auto-selection. The runner needs no existing test database, manual per-step commands, or example inputs.

## Sites and worker placement

Available sites are `--site kestrel` for `kestrel-gpu`, `--site kestrel-cpu` for `kestrel-cpu`, `--site perlmutter` for `perlmutter-gpu`, and `--site perlmutter-cpu` for `perlmutter-cpu`. The `--site kestrel` and `--site perlmutter` selections retain their GPU meanings.

`kestrel-cpu`, `perlmutter-cpu`, and `perlmutter-gpu` use distributed `SrunLauncher` workers, with one manager per allocated node. On `--site kestrel-cpu`, `--site perlmutter-cpu`, and `--site perlmutter`, optional `--simple-workers` selects batch-local `SimpleLauncher` placement. The corresponding profiles are `kestrel-cpu-simple`, `perlmutter-cpu-simple`, and `perlmutter-gpu-simple`, respectively. Other profiles, including `kestrel-gpu`, are unchanged.

For distributed runs, the outer manager `srun` step is GPU-free and uses `--overlap`. Application `srun` steps use `--exact` without `--overlap`. The resolved `mpi.backend: srun` always selects the same native exact application engine, with no YAML selector or mode stanza. Submit native `srun` apps separately from apps that use other launchers or ORCA.

## Configuration and submission

The working input YAML is read-only. The kit writes a private config copy under the fresh root. With `--simple-workers`, the private copy uses matching simple system and app keys when present and falls back to the corresponding base key when a matching simple key is absent.

`perlmutter-gpu-srun` is retired. Migrate its system and app YAML keys to `perlmutter-gpu` without overwriting existing entries. To retain the former batch-local `perlmutter-gpu` configuration, move its system and app keys to `perlmutter-gpu-simple` instead.

For CPU sites, configure `lammps` or a CPU-capable `lammps-kk` with a real executable. GPU sites require a GPU-capable LAMMPS build. Set `executable_path` to a single-token executable path or name, not a placeholder or a multiword command. Use an absolute path when it contains a slash. Use an executable wrapper for a multiword Shifter command.

Replace every placeholder with a value authorized for the selected site. The following Perlmutter GPU example uses the default distributed workers.

```bash
cd /path/to/parslbox
ACCOUNT=YOUR_PROJECT_ACCOUNT
STORE=/path/to/compute-visible/project
CONFIG=/path/to/working/perlmutter-gpu/config.yaml
QOS=YOUR_ELIGIBLE_QOS
cp -a job_test/slurm_mixed "$STORE/"
python "$STORE/slurm_mixed/campaign.py" --confirm \
  --root "$STORE/perlmutter-gpu-run" --site perlmutter \
  --config "$CONFIG" --account "$ACCOUNT" --qos "$QOS"
```

For Kestrel CPU, use a matching config, a fresh root, and an explicitly permitted CPU partition. `--partition` is required for both Kestrel sites. `--qos` is optional on Kestrel.

```bash
CPU_CONFIG=/path/to/working/kestrel-cpu/config.yaml
python "$STORE/slurm_mixed/campaign.py" --confirm \
  --root "$STORE/kestrel-cpu-run" --site kestrel-cpu \
  --config "$CPU_CONFIG" --account "$ACCOUNT" \
  --partition YOUR_PERMITTED_CPU_PARTITION
```

Perlmutter makes `--partition` optional. Omitting `--qos` on Perlmutter retains the kit's historical `regular` default for Quality of Service (QoS). Supply an eligible QoS explicitly rather than assuming your account can use `regular` or another QoS. Choose a partition and QoS that permit the requested two full nodes. See the [NERSC running-jobs documentation](https://docs.nersc.gov/systems/perlmutter/running-jobs/).

## Allocation and workloads

Every `--confirm` attempt makes one submission only after preflight. `--root` must be a nonexistent leaf under an existing compute-visible parent. Use a fresh root for every attempt. Its path cannot contain whitespace because of worker path quoting.

All sites request 2 nodes for 20 minutes, 32 GiB host RAM per node, and the full profile CPU count.

| Site | CPUs per node | GPUs per node |
|---|---:|---:|
| `kestrel` | 128 | 4 NVIDIA |
| `kestrel-cpu` | 104 | 0 |
| `perlmutter` | 128 | 4 NVIDIA |
| `perlmutter-cpu` | 128 | 0 |

GPU runs retain the existing case shapes and require NVIDIA hardware. `--site kestrel-cpu` selects CPU-only execution on the explicit permitted CPU partition. `--site perlmutter-cpu` also selects CPU-only execution.

CPU runs register six workloads, covering Python and CPU-enabled LAMMPS at sub-node, full-node, and two-node shapes, followed by the analysis job. In `same_host_subnode_overlap`, `cpu_cpu` must be `true`; `gpu_gpu` and `cpu_gpu` are `null` because they are not applicable.

## Steps and reports

Runner RAM headroom remains on the batch node, with no extra deduction for each remote worker node.

The final registered Python analysis job has all workload jobs as parents and writes `report.in-batch.json` when eligible. After batch exit, the launcher writes definitive `report.json` even when a workload job fails. Inspect `ok`, `errors`, `first_actionable_error`, `requested`, `actual_grant`, `analysis_job`, `jobs`, `pairs`, `same_host_subnode_overlap`, and `distributed_workers`.

For distributed runs, `distributed_workers` records manager registrations and worker startup logs by host. Its `full_node_checks` record the full-node application step's CPU, GPU, and RAM allocation reported by Slurm while the GPU-free worker step is active. `requested_mib_per_node` is the expected per-node request, and `allocated_mib_total` is the reported Slurm step allocation. Neither is an enforced memory cap. `actual_grant` separately records the host allocation and any readable batch-node cgroup-v2 cap. GPU identities come from the rank probe.

Recover an existing attempt with `python "$STORE/slurm_mixed/campaign.py" --report-only --root /path/to/existing/run`. Report-only mode never resubmits or changes scheduler state and keeps artifacts.

LAMMPS rank binding is sampled before `exec`. The analysis infers LAMMPS timing from `lammps-start.txt` and `lammps-end.txt`, and MPI size from `log.lammps`.

Two earlier two-node Perlmutter GPU smoke tests passed with distributed workers (formerly `perlmutter-gpu-srun`) and batch-local workers (formerly `perlmutter-gpu`). The passes correspond to the layouts now selected by `perlmutter-gpu` and `perlmutter-gpu-simple`, respectively. No live validation is claimed for the new CPU profiles or restored CPU cases. The Perlmutter passes do not establish universal resource enforcement or scaling behavior. The kit tests sub-node jobs inside full-node batches, not Slurm allocations of fractional nodes.
