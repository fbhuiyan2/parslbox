# Getting Started with ParslBox on Kestrel (GPU)

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, creates an isolated configuration, and submits one Python affinity test to Slurm.

You need a Kestrel account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in Bash on a Kestrel GPU login node. Installation requires internet access and a Python package index. Replace every placeholder before submitting.

The checked-in profile defines 128 CPUs and 4 NVIDIA H100 GPUs per node. GPU nodes are shared. See the [Kestrel system page](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/) and [Running on Kestrel](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/Running/) for current partitions and policies.

## 1. Prepare the workspace and install ParslBox

Set your project and account, then create a fresh workspace. Record the printed path. The partition below is the confirmed Kestrel GPU example, but your project must be eligible to use it.

```bash
export PROJECT_DIR="/kfs2/projects/YOUR_PROJECT"
export KESTREL_ACCOUNT="YOUR_KESTREL_ACCOUNT"
export KESTREL_PARTITION="gpu-h100s"
cd "$PROJECT_DIR"
export WORK=$(mktemp -d "$PROJECT_DIR/parslbox-tutorial.XXXXXX")
echo "$WORK"
cd "$WORK"
module purge
module reset
module load python/3.13.12
python3 --version
python3 -m venv "$WORK/.venv"
source "$WORK/.venv/bin/activate"
git clone https://github.com/fbhuiyan2/parslbox.git "$WORK/parslbox"
python -m pip install "$WORK/parslbox"
cd "$WORK"
command -v python pbx
python -c 'import parslbox; print(parslbox.__file__)'
```

ParslBox requires Python 3.11, 3.12, or 3.13. The Python and `pbx` paths should be under `$WORK/.venv`. Resolve any installation or import error before continuing.

## 2. Configure ParslBox

The two environment variables keep the tutorial config and database inside `$WORK`, separate from any shared home configuration.

```bash
export PBX_CONFIG_PATH="$WORK"
export PBX_DB_PATH="$WORK"
pbx config "$WORK"
echo "$WORK/.venv/bin/activate"
```

Select the `kestrel-gpu` and `python` menu entries. The wizard creates `$WORK/config.yaml` and `$WORK/job_database_pbx.db`. If you reuse an existing config instead, work on a copy and merge blocks without duplicating top-level keys.

Edit `$WORK/config.yaml`. Keep the generated Slurm template and `kestrel-gpu.mpi` settings. Add `sched_opts` to the existing `kestrel-gpu` block without removing its other keys or directives. Replace both `source` placeholders with the absolute activation path printed above.

```yaml
kestrel-gpu:
  pbx_python_env_setup: |
    module purge
    module reset
    module load python/3.13.12
    source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
  sched_opts: |
    #SBATCH --mem=64G
python:
  kestrel-gpu:
    environment_setup: |
      module purge
      module reset
      module load python/3.13.12
      source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
```

The YAML example requests 64 GiB per node for routine submissions. Keep any generated directives and add the memory line rather than replacing them. The value is an example, not a PBX default. The tested command below explicitly supplies `--sched-opts '#SBATCH --mem=32G'`. The CLI value overrides the YAML value for this submission and preserves the tested 32 GiB request. For a one-off override, use `--sched-opts '#SBATCH --mem=64G'` or another eligible value.

Custom Slurm templates and profile defaults from `get_default_sched_opts()` can also supply directives. Generated configs may include profile defaults, and empty or absent YAML `sched_opts` uses the selected profile fallback. For the same directive, precedence is `CLI/API > selected system YAML sched_opts or profile fallback > template`.

The batch script runs `pbx_python_env_setup` before `pbx run`. ParslBox then runs the Python app's `environment_setup` before the test script. The resolved `mpi.backend: srun` selects the common application path for this Slurm profile without a YAML selector or stanza. Existing native configurations with `mpi.backend: srun` and supported options work unchanged.

Mixed launchers can share one Slurm batch and its allocation-wide resource reservations, while worker placement remains profile-specific. See [applications](apps.md) and the [resource-manager reference](../parslbox/resource_manager/README.md#mixed-launchers-in-one-slurm-allocation) for launch details. The new mixed-launcher path has not been validated on HPC systems.

```bash
test -f "$WORK/.venv/bin/activate" && echo "Activation file exists"
pbx ls
```

## 3. Register and submit the affinity test

Create a job directory and copy the test from the clone.

```bash
mkdir "$WORK/first-job"
cp "$WORK/parslbox/job_test/hello_affinity.py" "$WORK/first-job/hello_affinity.py"
pbx add "$WORK/first-job" --app python --config kestrel-gpu \
  --nnodes 1 --ngpus 1 --ranks-per-node 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID. The registration requests one node, one GPU, and one rank. The Slurm grant below is a separate batch request, so the app does not consume all four granted GPUs. `--envfile pass` skips a per-job environment file but keeps the configured app setup. Confirm project eligibility before submitting.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "Slurm run directory: $RUN_DIR"
pbx sbatch --config kestrel-gpu --job-name pbx-first --queue "$KESTREL_PARTITION" \
  --select 1 --walltime 15 --project "$KESTREL_ACCOUNT" \
  --apps python --tags first-test --rundir "$RUN_DIR" \
  --sched-opts '#SBATCH --gpus=4' \
  --sched-opts '#SBATCH --ntasks-per-node=1' \
  --sched-opts '#SBATCH --cpus-per-task=128' \
  --sched-opts '#SBATCH --mem=32G'
```

The tested grant shape is 128 CPUs, 4 GPUs, and 32 GiB host RAM. Separately, the guide walks through a 15-minute example using that grant shape. The registered app requests one GPU and one rank. The values are example requests, not universal partition limits. `--queue` becomes `#SBATCH --partition`, and `--select` is the Slurm node count. Record the printed Slurm batch ID separately from the ParslBox job ID. PBX has no built-in universal 32 or 64 GiB default. The 32 GiB memory request is explicit. If the final batch script has no memory directive, Slurm chooses the site or partition default.

The shared manager uses the actual per-host CPU, GPU, and RAM grants from this batch allocation, not `DRAM_PER_NODE`. Slurm must report enough memory for admission. An explicit batch `--mem` is not required when the site default is usable and reported. Native application and hook steps use `--exact` without `--overlap`. For these steps, Slurm selects CPU and GPU IDs, and app CPU binding uses Slurm thread binding.

Batch `--mem` is per node, not an app-step limit. Native app-step memory defaults to the larger of the step's CPU and GPU fractions of the usable per-host grant. Set `<app>.<system>.slurm_step_memory_mib` to override that request in MiB per node.

## 4. Monitor and verify

Replace the placeholders with the recorded IDs.

```bash
PBX_JOB_ID="YOUR_PARSLBOX_JOB_ID"
BATCH_ID="YOUR_SLURM_BATCH_ID"
squeue -j "$BATCH_ID"
pbx ls --tag first-test
pbx info "$PBX_JOB_ID" --status --sched-job-id
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.out"
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.err"
```

`squeue` reads the Slurm allocation identified by `BATCH_ID`. `pbx info` reads the ParslBox job identified by `PBX_JOB_ID` and can display its scheduler ID. A successful test has ParslBox status `Done`.

The script prints its host, `CUDA_VISIBLE_DEVICES`, and CPU affinity before calling `report_status("done")`. It reports device visibility rather than universally unique identifiers (UUIDs) for the GPUs and runs no GPU kernel or numerical check. A missing report marks the Python job `Failed`.

The walkthrough is limited to the one-GPU, one-rank affinity check with the stated batch grant. It does not claim or validate full-node, fractional, concurrent, or mixed-launcher HPC launching.

The Kestrel CPU cutover has not been validated across apps and launcher combinations. Profiles without separate live results remain unverified by this walkthrough.

If the test stalls, read `$RUN_DIR/pbx_scheduler.out` and the app output files. Cancel an active allocation with `pbx scancel "$BATCH_ID"`. In later shells, restore `WORK`, reload Python, activate `.venv`, and re-export both `PBX_*` paths.

## 5. Optional LAMMPS setup

The following block preserves the existing Kestrel Kokkos LAMMPS module and binary path. Add it to `$WORK/config.yaml` only if you need LAMMPS.

```yaml
lammps-kk:
  kestrel-gpu:
    executable_path: "/nopt/nlr/apps/kestrel-gpu/software/lammps/builds/lammps-22Jul2025/build-kokkos-double/lmp"
    environment_setup: |
      module purge
      module reset
      module load lammps/22Jul2025-kokkos-double
      # Build-specific workaround, separate from Slurm launch debugging.
      unset MPICH_GPU_SUPPORT_ENABLED
```

The `unset MPICH_GPU_SUPPORT_ENABLED` line is a build-specific workaround for this LAMMPS/Cray MPICH combination. It does not establish numerical equivalence.

A known Kestrel caveat affects mixed one-GPU LAMMPS launches. The launch caveat is distinct from the MPICH unset. Register LAMMPS jobs with `--app lammps-kk` and use app and batch requests confirmed for that job.

## References

- [LAMMPS on Kestrel](https://natlabrockies.github.io/HPC/Documentation/Applications/lammps) and [Kestrel MPI guide](https://natlabrockies.github.io/HPC/Documentation/Development/Programming_Models/mpi)
- ParslBox [configuration](config-file.md), [commands](commands.md), [applications](apps.md), and [custom apps](apps.md#custom-apps).
