# Mixed Slurm smoke test

Copy the whole `parslbox/job_test/slurm_mixed/` directory to compute-visible project storage. Use a Python environment with ParslBox from the updated `slurm` branch on a Slurm login node. Pass a working site `--config` with correct MPI/Python setup and a configured GPU-enabled `lammps-kk` or `lammps` GPU package. `--lammps-app` optionally overrides auto-selection. The runner needs no existing test database, manual per-step commands, or example inputs.

```bash
cd /path/to/project
SITE=kestrel
ACCOUNT=your_account
PARTITION=gpu-h100s
STORE=/path/to/compute-visible/project
cp -a parslbox/job_test/slurm_mixed "$STORE/"
python "$STORE/slurm_mixed/campaign.py" --confirm \
  --root "$STORE/${SITE}-run" --site "$SITE" \
  --config /path/to/working/config.yaml \
  --account "$ACCOUNT" --partition "$PARTITION"
```

For Kestrel, `--partition` is required; use account `bpms` and partition `gpu-h100s` if appropriate. On Perlmutter, use the project account. `--partition` is optional, so omit it for the default partition and specify it only if the site or account requires one. QoS defaults to `regular`. See the [NERSC running-jobs documentation](https://docs.nersc.gov/systems/perlmutter/running-jobs/). Do not use `shared`, because two full GPU nodes are required.

Each `--confirm` attempts a single submission only after preflight. The allocation request is 2 nodes for 20 minutes, with 128 Slurm CPUs, 4 NVIDIA GPUs, and 32 GiB host RAM per node. NVIDIA hardware is required. Check lower effective account or site limits. `--root` must be a nonexistent leaf under an existing compute-visible parent. Its path cannot contain whitespace because of worker path quoting.

The final registered Python analysis job has all workload jobs as parents and writes `report.in-batch.json` when eligible. After batch exit, the launcher writes definitive `report.json` even when a workload job fails. Inspect `ok`, `errors`, `first_actionable_error`, `requested`, `actual_grant`, `analysis_job`, `jobs`, `pairs`, and `same_host_subnode_overlap`. Recover with `python "$STORE/slurm_mixed/campaign.py" --report-only --root "$STORE/${SITE}-run"`. Recovery never resubmits or changes scheduler state and keeps artifacts.

LAMMPS rank binding is sampled before `exec`. The analysis infers LAMMPS timing from `lammps-start.txt` and `lammps-end.txt`, and MPI size from `log.lammps`. No live validation is claimed. The kit tests sub-node jobs inside a full-node batch, not a Slurm allocation of fractional nodes.
