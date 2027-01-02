# Getting Started with ParslBox on Perlmutter

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, configures Perlmutter, and submits one Python test job to Slurm. Unlike the ALCF systems in the other guides, Perlmutter uses Slurm, so this page uses `pbx sbatch` (or `pbx scancel`) instead of `pbx qsub` (or `qsub`/`qdel`).

You need a NERSC account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in a Bash shell on a Perlmutter login node. Installation requires internet access and a Python package index. Replace the project and account placeholders before submitting.

## 1. Prepare the workspace and install ParslBox

Set your project directory and NERSC account, then create a fresh workspace on scratch (or another project directory that is visible from compute nodes). The random suffix avoids replacing an existing workspace. Record the printed workspace path.

```bash
export PROJECT_DIR="$SCRATCH"  # e.g. /pscratch/sd/<user>; a CFS project path works too
export NERSC_ACCOUNT="YOUR_NERSC_PROJECT"
cd "$PROJECT_DIR"
export WORK=$(mktemp -d "$PROJECT_DIR/parslbox-tutorial.XXXXXX")
echo "$WORK"
cd "$WORK"
```

Load the NERSC-provided `python` module and check the Python version. ParslBox requires Python 3.11, 3.12, or 3.13.

```bash
module load python
python3 --version
```

Create a virtual environment, install from the public repository, and verify the installation from outside the source clone.

```bash
python3 -m venv "$WORK/.venv"
source "$WORK/.venv/bin/activate"
git clone https://github.com/fbhuiyan2/parslbox.git "$WORK/parslbox"
python -m pip install "$WORK/parslbox"
cd "$WORK"
command -v python
command -v pbx
python -c 'import parslbox; print(parslbox.__file__)'
pbx --help
```

The Python and `pbx` paths should be under `$WORK/.venv`. Resolve any installation or import error before continuing.

## 2. Configure ParslBox

```bash
export PBX_DB_PATH="$WORK"  # Keep this tutorial's job database in the workspace.
echo "$WORK/.venv/bin/activate"
```

For a first-time setup, run `pbx config`. Accept the default home location and select the `perlmutter-gpu` and `python` menu entries. (Select `perlmutter-cpu` instead if you only need CPU nodes.)

If `~/.parslbox/config.yaml` already exists, skip the wizard and reuse the file. Use the [configuration reference](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md) to add any missing Perlmutter or Python settings.

Open `~/.parslbox/config.yaml` in a text editor. Keep the generated scheduler template, `perlmutter-gpu.sched_opts`, and `perlmutter-gpu.mpi` settings. Edit or add the two setup blocks below without duplicating top-level keys. Replace each `source` placeholder with the absolute activation path printed above, not `$WORK`.

```yaml
perlmutter-gpu:
  pbx_python_env_setup: |
    module purge
    module reset
    module load python
    source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
  # Keep the generated sched_opts and mpi entries here.
```

```yaml
python:
  perlmutter-gpu:
    environment_setup: |
      module purge
      module reset
      module load python
      source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
```

The Slurm batch script runs `perlmutter-gpu.pbx_python_env_setup` to reset the module environment, load `python`, and activate the virtual environment before calling `pbx run`. ParslBox then runs `python.perlmutter-gpu.environment_setup` before launching the test script, so the test uses the Python interpreter from that same virtual environment.

Keep `module purge` at the top of each app's `environment_setup` to clear inherited modules and avoid conflicts when the app loads the modules it needs.

The generated `perlmutter-gpu` entry already requests GPU nodes (`#SBATCH --constraint=gpu` and `#SBATCH --gpus-per-node=4`). For 80 GB HBM nodes, override `sched_opts` with `#SBATCH --constraint=gpu&hbm80g`. Add `#SBATCH --qos=regular` (or another QoS) through `sched_opts` or with `--sched-opts` at submission time; NERSC jobs without an explicit QoS default to `debug` (30-minute limit). Perlmutter jobs are selected primarily by `--constraint` and QoS; some Slurm partitions still exist (for example `gpu_ss11` for GPU nodes and `regular_milan_ss11` for CPU nodes), so check `sinfo` if in doubt. GPU jobs are charged to the GPU allocation of your project.

### Pointing an app at a Shifter image (LAMMPS example)

NERSC distributes ready-made software stacks as [Shifter](https://docs.nersc.gov/development/containers/shifter/how-to-use/) images. To run LAMMPS from the `nersc/lammps_all` image, point `executable_path` at `shifter` with the image and the in-image command, exactly as in this working configuration:

```yaml
lammps-kk:
  perlmutter-gpu:
    executable_path: "shifter --image=docker:nersc/lammps_all:25.04 --module=mpich,gpu lmp"
```

ParslBox writes the `executable_path` string into the generated job script, which the shell then parses, so spaces in the value are fine; `--module=mpich,gpu` gives the container access to Cray MPICH and the NVIDIA driver. The image is pulled automatically on first use (`shifterimg pull docker:nersc/lammps_all:25.04` pre-stages it). If a validator or test harness requires the executable to be a single path token, wrap the command in a small shell script and point `executable_path` at the wrapper instead.

Check the activation file and run `pbx ls`. Confirm that both edited blocks contain the absolute path printed above. Login-node checks do not validate the compute-node environment.

```bash
test -f "$WORK/.venv/bin/activate" && echo "Activation file exists"
pbx ls
```

## 3. Register and submit the test job

Create a job directory and copy the affinity-reporting script from the clone.

```bash
mkdir "$WORK/first-job"
cp "$WORK/parslbox/job_test/hello_affinity.py" "$WORK/first-job/hello_affinity.py"
pbx add "$WORK/first-job" --app python --config perlmutter-gpu \
  --nnodes 1 --ngpus 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID printed by `pbx add` or shown by `pbx ls`. The job should be `Ready`. The request uses one node and one GPU, and Python defaults to one MPI rank per node. `--envfile pass` skips the per-job environment file but still runs the app setup in `config.yaml`. Use `--envfile` with a file path if a Python job needs a different environment.

The script prints its host, GPU affinity mask, and CPU affinity before calling `report_status("done")`. It does not perform a GPU calculation. Python jobs must report `done` or `failed`. A missing report or an execution error results in `Failed`.

Create a fresh run directory inside the workspace. `pbx sbatch` invokes Slurm from this run directory, so the submission happens there.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "Slurm run directory: $RUN_DIR"
pbx sbatch --config perlmutter-gpu --job-name pbx-first --queue gpu_ss11 \
  --select 1 --walltime 15 --project "$NERSC_ACCOUNT" \
  --sched-opts '#SBATCH --qos=debug' \
  --apps python --tags first-test --rundir "$RUN_DIR"
```

`--queue` is the Slurm partition (`gpu_ss11` for GPU nodes, `regular_milan_ss11` for CPU nodes; partition names change, so check `sinfo`). `--select 1` requests one node and `--walltime 15` requests 15 minutes; the `debug` QoS allows up to 8 nodes for 30 minutes, which covers this test. QoS can also be set in `perlmutter-gpu.sched_opts` in `config.yaml`. The generated `--constraint=gpu` and `--gpus-per-node=4` directives come from the built-in defaults (or your `sched_opts`); override them with additional `--sched-opts` flags if needed. Record the printed Slurm job ID. It identifies the batch allocation, not the ParslBox job.

## 4. Monitor and verify the test

Replace the placeholders with the recorded IDs.

```bash
export PBX_JOB_ID="YOUR_PARSLBOX_JOB_ID"
export SLURM_JOB_ID="YOUR_SLURM_JOB_ID"
squeue -j "$SLURM_JOB_ID"
pbx ls --tag first-test
pbx info "$PBX_JOB_ID" --status --sched-job-id
```

`squeue` shows the Slurm allocation, while `pbx ls` and `pbx info` show the application job in the ParslBox database. Once the test finishes, inspect its output and error files.

```bash
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.out"
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.err"
```

A successful test has ParslBox status `Done` and output containing host and GPU affinity information. The test covers host and affinity reporting, not GPU computation.

If the test does not finish, read `$RUN_DIR/pbx_scheduler.out` for Slurm startup problems and the app `.out` and `.err` files above. Cancel an active allocation with `pbx scancel "$SLURM_JOB_ID"` if needed.

## Next steps and references

For other applications, follow the references below and use a fresh project-local run directory for each submission. In later shells, set `WORK` to the recorded workspace, then run `module load python`, `source "$WORK/.venv/bin/activate"`, and `export PBX_DB_PATH="$WORK"` before using `pbx`.

- [Running jobs on Perlmutter](https://docs.nersc.gov/systems/perlmutter/running-jobs/)
- [NERSC queues and QoS policy](https://docs.nersc.gov/jobs/policy/)
- [Using Shifter at NERSC](https://docs.nersc.gov/development/containers/shifter/how-to-use/)
- ParslBox references include [configuration](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md), [commands](https://github.com/fbhuiyan2/parslbox/blob/main/docs/commands.md), [applications and status reporting](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md), and [custom applications](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md#custom-apps).
