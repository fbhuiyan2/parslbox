# Getting Started with ParslBox on Perlmutter

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, creates an isolated configuration, and submits one Python affinity test to Slurm with `pbx sbatch`.

You need a NERSC account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in Bash on a Perlmutter login node. Installation requires internet access and a Python package index. Replace every placeholder before submitting.

## 1. Prepare the workspace and install ParslBox

Set your compute-visible project directory, account, partition, and Quality of Service (QoS). Use only a GPU partition and QoS confirmed for your project. Then create a fresh workspace and record the printed path.

```bash
export PROJECT_DIR="/absolute/path/to/your/compute-visible/project"
export NERSC_ACCOUNT="YOUR_NERSC_PROJECT"
export NERSC_PARTITION="YOUR_PROJECT_ELIGIBLE_GPU_PARTITION"
export NERSC_QOS="YOUR_ACCOUNT_ELIGIBLE_QOS"
cd "$PROJECT_DIR"
export WORK=$(mktemp -d "$PROJECT_DIR/parslbox-tutorial.XXXXXX")
echo "$WORK"
cd "$WORK"
module load python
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

Select the `perlmutter-gpu` and `python` menu entries. The wizard creates `$WORK/config.yaml` and `$WORK/job_database_pbx.db`. If you reuse an existing config instead, work on a copy and merge blocks without duplicating top-level keys.

Edit `$WORK/config.yaml`. Keep the generated Slurm template, `perlmutter-gpu.sched_opts`, and `perlmutter-gpu.mpi` settings. Replace both `source` placeholders with the absolute activation path printed above.

```yaml
perlmutter-gpu:
  pbx_python_env_setup: |
    module purge
    module reset
    module load python
    source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
python:
  perlmutter-gpu:
    environment_setup: |
      module purge
      module reset
      module load python
      source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
```

The batch script runs `pbx_python_env_setup` before `pbx run`. ParslBox then runs the Python app's `environment_setup` before the test script. The resolved `mpi.backend: srun` always selects the same native exact application engine, with no YAML selector or mode stanza. Supported native application options keep their existing meaning.

`perlmutter-gpu` now uses distributed `SrunLauncher` workers, with one manager per allocated node. To use batch-local `SimpleLauncher` workers instead, select `perlmutter-gpu-simple` consistently in the wizard, YAML, and commands. The outer distributed worker step is GPU-free and uses `--overlap`. Application and hook steps use `--exact` without `--overlap`.

`perlmutter-gpu-srun` is retired. Migrate its system and app YAML keys to `perlmutter-gpu` without overwriting existing entries. Move former batch-local `perlmutter-gpu` keys to `perlmutter-gpu-simple` to retain that layout. Keep ORCA and other launcher types separate from native `srun` apps. OpenMPI, MPICH, PBS, and workstation behavior is unchanged.

```bash
test -f "$WORK/.venv/bin/activate" && echo "Activation file exists"
```

## 3. Register and submit the affinity test

Create a job directory and copy the test from the clone.

```bash
mkdir "$WORK/first-job"
cp "$WORK/parslbox/job_test/hello_affinity.py" "$WORK/first-job/hello_affinity.py"
pbx add "$WORK/first-job" --app python --config perlmutter-gpu \
  --nnodes 1 --ngpus 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID. The app request is one node, one GPU, and one rank, while the Slurm grant below separately requests 128 CPUs, 4 GPUs, and 32G RAM. The app step requests one GPU from that grant. `--envfile pass` skips a per-job environment file but keeps the configured app setup.

The `srun` path reads actual per-host CPU, GPU, and RAM grants. Application and hook steps use `--exact` without `--overlap`. Slurm selects CPU and GPU IDs, and app CPU binding uses Slurm thread binding.

`pbx sbatch` requires `--queue` and writes its value verbatim as `#SBATCH --partition`. Do not omit it or leave it empty with the stock template. Create a fresh run directory and submit with your confirmed placeholders replaced.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "Slurm run directory: $RUN_DIR"
pbx sbatch --config perlmutter-gpu --job-name pbx-first --queue "$NERSC_PARTITION" \
  --select 1 --walltime 15 --project "$NERSC_ACCOUNT" \
  --apps python --tags first-test --rundir "$RUN_DIR" \
  --sched-opts "#SBATCH --qos=$NERSC_QOS" \
  --sched-opts '#SBATCH --constraint=gpu' \
  --sched-opts '#SBATCH --gpus-per-node=4' \
  --sched-opts '#SBATCH --ntasks-per-node=1' \
  --sched-opts '#SBATCH --cpus-per-task=128' \
  --sched-opts '#SBATCH --mem=32G'
```

The generated profile also supplies `constraint=gpu` and `gpus-per-node=4`. Matching CLI directives override those keys rather than adding duplicates. The CPU, GPU, memory, and walltime values are example requests, not universal policy limits. Record the printed Slurm batch ID separately from the ParslBox job ID.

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

Two earlier two-node mixed smoke tests passed on Perlmutter GPU with distributed workers (formerly `perlmutter-gpu-srun`) and batch-local workers (formerly `perlmutter-gpu`). The passes correspond to the layouts now selected by `perlmutter-gpu` and `perlmutter-gpu-simple`, respectively. The Perlmutter passes do not live-validate the new CPU profiles or establish universal resource enforcement and scaling behavior.

If the test stalls, read `$RUN_DIR/pbx_scheduler.out` and the app output files. Cancel an active allocation with `pbx scancel "$BATCH_ID"`. In later shells, restore `WORK`, reload Python, activate `.venv`, and re-export both `PBX_*` paths.

## 5. Optional LAMMPS with Shifter

NERSC distributes software through [Shifter](https://docs.nersc.gov/development/containers/shifter/how-to-use/). Pre-pull the image before submission and verify access for your project.

```bash
shifterimg pull docker:nersc/lammps_all:25.04
```

The image with `--module=mpich,gpu` worked in a live Perlmutter campaign, but first use is not guaranteed to pull it. For a multiword Shifter command, create `$WORK/lammps-shifter` with the following content, then run `chmod +x "$WORK/lammps-shifter"`.

```bash
#!/bin/bash
exec shifter --image=docker:nersc/lammps_all:25.04 --module=mpich,gpu lmp "$@"
```

Add the following block to `$WORK/config.yaml`.

```yaml
lammps-kk:
  perlmutter-gpu:
    executable_path: "/absolute/path/to/your/tutorial-workspace/lammps-shifter"
```

Register with `--app lammps-kk` and supply an input file. The single-token executable path points to the wrapper, which supplies the multiword Shifter command. Use a GPU-capable LAMMPS build and reuse only partition, QoS, and resource values confirmed for that job.

## References

- [Running jobs on Perlmutter](https://docs.nersc.gov/systems/perlmutter/running-jobs/) and [NERSC queues and QoS policy](https://docs.nersc.gov/jobs/policy/)
- ParslBox [configuration](config-file.md), [commands](commands.md), [applications](apps.md), and [custom apps](apps.md#custom-apps).
