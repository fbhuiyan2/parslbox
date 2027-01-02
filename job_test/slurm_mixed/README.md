# Mixed Slurm smoke test

Copy the whole `parslbox/job_test/slurm_mixed/` directory to compute-visible project storage. Use a Python environment with ParslBox from the updated `slurm` branch on a Slurm login node. Pass a working site `--config` with correct MPI/Python setup and a configured GPU-enabled `lammps-kk` or `lammps` GPU package. `--lammps-app` optionally overrides auto-selection. The runner needs no existing test database, manual per-step commands, or example inputs.

On Perlmutter, `perlmutter-gpu` uses batch-local workers, while `perlmutter-gpu-srun` starts one manager per allocated compute node with local workers. Both automatically use the managed app engine when selected apps use native `srun` and none is ORCA, without a YAML edit. Submit native `srun` apps separately from apps that use other launchers or ORCA. Regular Kestrel configs remain legacy pending the rollout check, while this kit explicitly selects managed mode on Kestrel.

```bash
cd /path/to/parslbox
ACCOUNT=PROJECT_ACCOUNT
STORE=/path/to/compute-visible/project
CONFIG=/path/to/working/perlmutter/config.yaml
cp -a job_test/slurm_mixed "$STORE/"
python "$STORE/slurm_mixed/campaign.py" --confirm \
  --root "$STORE/perlmutter-distributed-run" --site perlmutter --distributed-workers \
  --config "$CONFIG" --account "$ACCOUNT" --qos holiday_gpu
```

The example uses `--qos holiday_gpu` under this project's authorization and site confirmation. It is not a general Perlmutter default. Verify current authorization and site policy before reuse, or omit `--qos` for the kit's `regular` default when appropriate. Kestrel requires `--partition`; Perlmutter makes it optional. Do not use `shared`, because two full GPU nodes are required. See the [NERSC running-jobs documentation](https://docs.nersc.gov/systems/perlmutter/running-jobs/).

For `--site perlmutter --distributed-workers`, the kit selects `perlmutter-gpu-srun`. When corresponding distributed entries are absent from the provided YAML, it copies the base working `perlmutter-gpu` profile and available Python/LAMMPS app entries into the new campaign copy only. The input YAML remains unchanged. The kit explicitly removes `slurm_steps` from the Perlmutter campaign profile to test the automatic upgrade behavior. Do not add a stanza to enable this behavior.

Each `--confirm` attempts a single submission only after preflight. The allocation request is 2 nodes for 20 minutes, with 128 Slurm CPUs, 4 NVIDIA GPUs, and 32 GiB host RAM per node. NVIDIA hardware is required. Check lower effective account or site limits. `--root` must be a nonexistent leaf under an existing compute-visible parent. Its path cannot contain whitespace because of worker path quoting.

The outer manager `srun` is GPU-free and uses `--overlap`; application `srun` steps use `--exact` without `--overlap`. Runner RAM headroom remains on the batch node, with no extra deduction for each remote worker node.

The final registered Python analysis job has all workload jobs as parents and writes `report.in-batch.json` when eligible. After batch exit, the launcher writes definitive `report.json` even when a workload job fails. Inspect `ok`, `errors`, `first_actionable_error`, `requested`, `actual_grant`, `analysis_job`, `jobs`, `pairs`, `same_host_subnode_overlap`, and, for distributed runs, `distributed_workers`. Recover with `python "$STORE/slurm_mixed/campaign.py" --report-only --root "$STORE/perlmutter-distributed-run"`. Recovery never resubmits or changes scheduler state and keeps artifacts.

For distributed runs, `distributed_workers` records manager registrations and worker startup logs by host. Its `full_node_checks` record the full-node application step's CPU, GPU, and RAM allocation reported by Slurm while the GPU-free worker step is active. `requested_mib_per_node` is the expected per-node request, and `allocated_mib_total` is the reported Slurm step allocation; neither is an enforced memory cap. `actual_grant` separately records the host allocation and any readable batch-node cgroup-v2 cap. GPU identities still come from the rank probe.

LAMMPS rank binding is sampled before `exec`. The analysis infers LAMMPS timing from `lammps-start.txt` and `lammps-end.txt`, and MPI size from `log.lammps`. No live validation is claimed, including for distributed workers. The kit tests sub-node jobs inside a full-node batch, not a Slurm allocation of fractional nodes.
