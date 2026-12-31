# Getting Started with ParslBox on Crux

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, configures Crux, and submits one Python test job to PBS.

You need a Crux account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in a Bash shell on a Crux login node. Installation requires internet access and a Python package index. Replace the project and account placeholders before submitting.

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

ALCF does not currently provide prebuilt Conda environments on Crux. Users can create local environments, and the guide uses uv instead of a site Conda module. ParslBox requires Python 3.11, 3.12, or 3.13.

Check for an existing uv installation. Skip the installer when `uv --version` already works.

```bash
uv --version
```

If uv is unavailable, run the official installer. On Linux, it defaults to `$HOME/.local/bin` and may update shell profiles to add that directory to `PATH`. The following commands also update the current shell and verify the installation.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

Create a virtual environment with uv, install from the public repository, and verify the installation from outside the source clone.

```bash
uv venv -p 3.11.9 "$WORK/.venv"
source "$WORK/.venv/bin/activate"
python --version
git clone https://github.com/fbhuiyan2/parslbox.git "$WORK/parslbox"
uv pip install "$WORK/parslbox"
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

For a first-time setup, run `pbx config`. Accept the default home location and select the `crux` and `python` menu entries.

If `~/.parslbox/config.yaml` already exists, skip the wizard and reuse the file. Use the [configuration reference](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md) to add any missing Crux or Python settings.

Open `~/.parslbox/config.yaml` in a text editor. Keep the generated scheduler template, `crux.sched_opts`, and `crux.mpi` settings. Edit or add the two setup blocks below without duplicating top-level keys. Replace each `source` placeholder with the absolute activation path printed above, not `$WORK`.

```yaml
crux:
  pbx_python_env_setup: |
    module purge
    module reset
    source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
  # Keep the generated sched_opts and mpi entries here.
```

```yaml
python:
  crux:
    environment_setup: |
      module purge
      module reset
      source /absolute/path/to/your/tutorial-workspace/.venv/bin/activate
```

The PBS job script runs `crux.pbx_python_env_setup` to clear and reset modules and activate the virtual environment before calling `pbx run`. ParslBox then runs `python.crux.environment_setup` before launching the test script, so the test uses the Python interpreter from that same virtual environment. uv is not needed inside the allocation after the virtual environment has been created.

Keep `module purge` at the top of each app's `environment_setup` to clear inherited modules and avoid conflicts when the app loads the modules it needs.

For this Eagle-based example, preserve the generated `#PBS -l filesystems=home:eagle` directive in `crux.sched_opts`. Adjust it if the job needs other filesystems.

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
pbx add "$WORK/first-job" --app python --config crux \
  --nnodes 1 --nocc 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID printed by `pbx add` or shown by `pbx ls`. The job should be `Ready`. On CPU-only Crux, `--nnodes 1 --nocc 1` requests one full CPU node, and Python defaults to one MPI rank per node. `--envfile pass` skips the per-job environment file but still runs the app setup in `config.yaml`. Use `--envfile` with a file path if a Python job needs a different environment.

The test script calls `report_status("done")` after it finishes. Python jobs must report `done` or `failed`. A missing report or an execution error results in `Failed`.

Create a fresh run directory inside the project workspace. `pbx qsub` invokes PBS from this run directory, so the submission happens there.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "PBS run directory: $RUN_DIR"
pbx qsub --config crux --job-name pbx-first --queue debug \
  --select 1:system=crux --walltime 15 --project "$PBS_ACCOUNT" \
  --apps python --tags first-test --rundir "$RUN_DIR"
```

`--select 1:system=crux` requests one Crux node. The `:system=crux` qualifier follows ALCF's official Crux example, and `--walltime 15` requests 15 minutes. The `debug` queue accepts 1–4 nodes and walltimes from 5 minutes to 2 hours. The app and tag filters select the registered test job. Record the printed PBS job ID. It identifies the PBS allocation, not the ParslBox job.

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

A successful test has ParslBox status `Done` and output containing host and CPU-affinity information, with no GPU IDs expected on Crux. The test covers host and CPU-affinity reporting, not GPU computation.

If the test does not finish, read `$RUN_DIR/pbx_scheduler.out` for PBS startup problems and the app `.out` and `.err` files above. Cancel an active allocation with `pbx qdel "$PBS_JOB_ID"` if needed.

## Next steps and references

For other applications, follow the references below and use a fresh project-local run directory for each submission. In later shells, set `WORK` to the recorded workspace, then run `source "$WORK/.venv/bin/activate"` and `export PBX_DB_PATH="$WORK"` before using `pbx`. If you need the `uv` executable itself, ensure `$HOME/.local/bin` is on `PATH`. uv is not needed to run an already-created virtual environment.

- [Crux Python environments](https://docs.alcf.anl.gov/crux/data-science/python/)
- [Running jobs on Crux](https://docs.alcf.anl.gov/crux/queueing-and-running-jobs/running-jobs/)
- [Crux machine overview](https://docs.alcf.anl.gov/crux/)
- uv references include [installation](https://docs.astral.sh/uv/getting-started/installation/) and the [installer reference](https://docs.astral.sh/uv/reference/installer/).
- ParslBox references include the [README uv section](https://github.com/fbhuiyan2/parslbox/blob/main/README.md#uv), [configuration](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md), [commands](https://github.com/fbhuiyan2/parslbox/blob/main/docs/commands.md), [applications and status reporting](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md), and [custom applications](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md#custom-apps).
