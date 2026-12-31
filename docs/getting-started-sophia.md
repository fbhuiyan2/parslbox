# Getting Started with ParslBox on Sophia

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, configures Sophia, and submits one Python test job to PBS.

You need a Sophia account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in a Bash shell on a Sophia login node. Installation requires internet access and a Python package index. Replace the project and account placeholders before submitting.

## 1. Prepare the workspace and install ParslBox

Set your allocated project directory and PBS account, then create a fresh workspace on Eagle. The random suffix avoids replacing an existing workspace. Record the printed workspace path.

```bash
export PROJECT_DIR="/absolute/path/to/your/allocated/project"
export PBS_ACCOUNT="YOUR_PBS_PROJECT_ACCOUNT"
cd "$PROJECT_DIR"
export WORK=$(mktemp -d "$PROJECT_DIR/parslbox-tutorial.XXXXXX")
echo "$WORK"
cd "$WORK"
```

Load the Sophia `conda` module, activate the base environment, and check the Python version. ParslBox requires Python 3.11, 3.12, or 3.13.

```bash
module use /soft/modulefiles
module load conda
conda activate base
python3 --version
```

Create a virtual environment that inherits packages from the Conda base, install from the public repository, and verify the installation from outside the source clone.

```bash
python3 -m venv "$WORK/.venv" --system-site-packages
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

For a first-time setup, run `pbx config`. Accept the default home location and select the `sophia` and `python` menu entries.

If `~/.parslbox/config.yaml` already exists, skip the wizard and reuse the file. Use the [configuration reference](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md) to add any missing Sophia or Python settings.

Open `~/.parslbox/config.yaml` in a text editor. Keep the generated scheduler template, `sophia.sched_opts`, and `sophia.mpi` settings. Edit or add the two setup blocks below without duplicating top-level keys. Replace each `source` placeholder with the absolute activation path printed above, not `$WORK`.

```yaml
sophia:
  pbx_python_env_setup: |
    module purge
    module reset
    module use /soft/modulefiles
    module load conda
    conda activate base
    source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
  # Keep the generated sched_opts and mpi entries here.
```

```yaml
python:
  sophia:
    environment_setup: |
      module purge
      module reset
      module use /soft/modulefiles
      module load conda
      conda activate base
      source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
```

The PBS job script runs `sophia.pbx_python_env_setup` to load `conda`, activate the base environment, and activate the virtual environment before calling `pbx run`. ParslBox then runs `python.sophia.environment_setup` before launching the test script, so the test uses the Python interpreter from that same virtual environment.

Keep `module purge` at the top of each app's `environment_setup` to clear inherited modules and avoid conflicts when the app loads the modules it needs.

For this Eagle-based example, preserve the generated `#PBS -l filesystems=home:eagle` directive in `sophia.sched_opts`. Adjust it if the job needs other filesystems.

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
pbx add "$WORK/first-job" --app python --config sophia \
  --nnodes 1 --ngpus 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID printed by `pbx add` or shown by `pbx ls`. The job should be `Ready`. The registered test requests one node and one GPU, and Python defaults to one MPI rank per node. `--envfile pass` skips the per-job environment file but still runs the app setup in `config.yaml`. Use `--envfile` with a file path if a Python job needs a different environment.

The script prints its host, GPU affinity mask, and CPU affinity before calling `report_status("done")`. It does not perform a GPU calculation. Python jobs must report `done` or `failed`. A missing report or an execution error results in `Failed`.

Create a fresh run directory inside the project workspace. `pbx qsub` invokes PBS from this run directory, so the submission happens there.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "PBS run directory: $RUN_DIR"
pbx qsub --config sophia --job-name pbx-first --queue by-gpu \
  --select 1 --walltime 15 --project "$PBS_ACCOUNT" \
  --apps python --tags first-test --rundir "$RUN_DIR"
```

On Sophia's `by-gpu` queue, `--select 1` requests one GPU, not one PBS node. Valid `select` values are 1, 2, 4, or 8 GPUs on the same node. The queue accepts walltimes from 5 minutes to 24 hours, and `--walltime 15` requests 15 minutes. The app and tag filters select the registered test job. Record the printed PBS job ID. It identifies the PBS allocation, not the ParslBox job.

## 4. Monitor and verify the test

Replace the placeholders with the recorded IDs. Keep the full PBS ID as printed by the scheduler.

```bash
export PBX_JOB_ID="YOUR_PARSLBOX_JOB_ID"
export PBS_JOB_ID="YOUR_PBS_JOB_ID"
qstat "$PBS_JOB_ID"
pbx ls --tag first-test
pbx info "$PBX_JOB_ID" --status --sched-job-id
```

`qstat` shows the PBS allocation, while `pbx ls` and `pbx info` show the application job in the ParslBox database. Once the test finishes, inspect its output and error files.

```bash
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.out"
cat "$WORK/first-job/pbx_job_${PBX_JOB_ID}.err"
```

A successful test has ParslBox status `Done` and output containing host and affinity information. The test covers host and affinity reporting, not GPU computation.

If the test does not finish, read `$RUN_DIR/pbx_scheduler.out` for PBS startup problems and the app `.out` and `.err` files above. Cancel an active allocation with `pbx qdel "$PBS_JOB_ID"` if needed.

## Next steps and references

For other applications, follow the references below and use a fresh project-local run directory for each submission. In later shells, set `WORK` to the recorded workspace, then run `module use /soft/modulefiles`, `module load conda`, and `conda activate base`. Run `source "$WORK/.venv/bin/activate"` and `export PBX_DB_PATH="$WORK"` before using `pbx`.

- [Sophia Python environments](https://docs.alcf.anl.gov/sophia/data-science/python/)
- [Running jobs on Sophia](https://docs.alcf.anl.gov/sophia/queueing-and-running-jobs/running-jobs/)
- [Sophia machine overview](https://docs.alcf.anl.gov/sophia/)
- ParslBox references include [configuration](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md), [commands](https://github.com/fbhuiyan2/parslbox/blob/main/docs/commands.md), [applications and status reporting](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md), and [custom applications](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md#custom-apps).
