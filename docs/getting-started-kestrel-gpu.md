# Getting Started with ParslBox on Kestrel (GPU)

ParslBox manages application jobs in a database and runs them within scheduler allocations. The tutorial installs `pbx`, configures Kestrel for the GPU partitions, and submits one Python test job to Slurm.

You need a Kestrel account, a project allocation, and a writable project directory accessible from compute nodes. Run the commands in a Bash shell on a Kestrel **GPU** login node (`kl5.hpc.nlr.gov` or `kl6.hpc.nlr.gov`, also reachable as `kestrel-gpu.hpc.nlr.gov`). Installation requires internet access and a Python package index. Replace the project and account placeholders before submitting.

Kestrel GPU nodes have 4 NVIDIA H100 SXM (80 GB) GPUs, 128 cores, and at least 350 GB of RAM. The GPU nodes are shared, so always request the GPUs, CPUs, and memory your job needs explicitly; do not assume a whole node is reserved. See the [Kestrel system page](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/) and [Running on Kestrel](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/Running/) for the partition list and limits.

## 1. Prepare the workspace and install ParslBox

Set your allocated project directory and Slurm account, then create a fresh workspace. The random suffix avoids replacing an existing workspace. Record the printed workspace path. The example uses Kestrel's project filesystem; adjust the path to your allocation's project directory.

```bash
export PROJECT_DIR="/kfs2/projects/YOUR_PROJECT"
export KESTREL_ACCOUNT="YOUR_KESTREL_ACCOUNT"
cd "$PROJECT_DIR"
export WORK=$(mktemp -d "$PROJECT_DIR/parslbox-tutorial.XXXXXX")
echo "$WORK"
cd "$WORK"
```

Kestrel login nodes load a default conda module, which you do not need here. Reset the module environment and load the Python module. ParslBox requires Python 3.11, 3.12, or 3.13.

```bash
module purge
module reset
module load python/3.13.12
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

For a first-time setup, run `pbx config`. Accept the default home location and select the `kestrel-gpu` and `python` menu entries.

If `~/.parslbox/config.yaml` already exists, skip the wizard and reuse the file. Use the [configuration reference](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md) to add any missing Kestrel or Python settings.

Open `~/.parslbox/config.yaml` in a text editor. Keep the generated scheduler template and the `kestrel-gpu.mpi` settings. Kestrel uses Slurm, so the template contains `#SBATCH` directives (not PBS); do not replace it with `qsub`-style directives. The generated configuration ships without GPU-specific `sched_opts` because Kestrel's GPU nodes are shared; GPU counts and core/memory counts are requested per job at submit time (see step 3).

The following is a working `kestrel-gpu` setup, copied verbatim from a configuration that has run GPU jobs on Kestrel. Use it as the reference; replace the `source` path with your own virtual environment activation path printed above, not `/home/fhbhuiyan/.venvs/parslbox/bin/activate`.

```yaml
kestrel-gpu:
  pbx_python_env_setup: |
    module purge
    module reset
    module load python/3.13.12
    source /home/fhbhuiyan/.venvs/parslbox/bin/activate
  # sched_opts: |
  #   #SBATCH --mem=128G
  #   #SBATCH --gres=gpu:4
  mpi:
    backend: srun
    env_setup: |              # Shell commands to make MPI available
      # module load openmpi   # (runs before app's environment_setup)
    # use_gpu_wrapper: false   # Generate per-rank GPU assignment wrapper
    use_hostlist: true         # Explicitly pass hostlist to MPI
    # use_short_hostnames: false  # Strip domain from hostnames
    cpu_bind_method: cores     # Options: none, rankfile, list, depth, depth <N>, cores, threads (srun)
    # add: []                  # Additional MPI flags to append
    # disable: []              # MPI flags to remove
```

```yaml
python:
  kestrel-gpu:
    # Python app uses the Python interpreter from environment
    environment_setup: |
      # Start with purge & reset so worker subprocesses
      # get a clean module environment (avoids subtle errors).
      module purge
      module reset
      module load python/3.13.12
      source /home/fhbhuiyan/.venvs/parslbox/bin/activate
    # Optional: Override system MPI settings for this app
    # mpi:
    #   cpu_bind_method: rankfile
```

The Slurm batch script runs `kestrel-gpu.pbx_python_env_setup` to reset the environment, load the Python module, and activate the virtual environment before calling `pbx run`. ParslBox then runs `python.kestrel-gpu.environment_setup` before launching the test script, so the test uses the Python interpreter from that same virtual environment.

Keep `module purge` at the top of each app's `environment_setup` to clear inherited modules and avoid conflicts when the app loads the modules it needs. The `module reset` call restores Kestrel's default module set after the purge.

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
pbx add "$WORK/first-job" --app python --config kestrel-gpu \
  --nnodes 1 --ngpus 1 --input hello_affinity.py \
  --envfile pass --tag first-test
pbx ls --tag first-test
```

Record the ParslBox job ID printed by `pbx add` or shown by `pbx ls`. The job should be `Ready`. The request uses one node and one GPU. `--envfile pass` skips the per-job environment file but still runs the app setup in `config.yaml`. Use `--envfile` with a file path if a Python job needs a different environment.

The script prints its host, GPU affinity mask, and CPU affinity before calling `report_status("done")`. It does not perform a GPU calculation. Python jobs must report `done` or `failed`. A missing report or an execution error results in `Failed`.

Create a fresh run directory inside the project workspace. `pbx sbatch` invokes Slurm from this run directory, so the submission happens there.

```bash
cd "$WORK"
export RUN_DIR=$(mktemp -d "$WORK/pbxrun.XXXXXX")
echo "Slurm run directory: $RUN_DIR"
pbx sbatch --config kestrel-gpu --job-name pbx-first --queue gpu-h100s \
  --select 1 --walltime 15 --project "$KESTREL_ACCOUNT" \
  --apps python --tags first-test --rundir "$RUN_DIR" \
  --sched-opts '#SBATCH --gpus-per-node=1' \
  --sched-opts '#SBATCH --ntasks-per-node=1' \
  --sched-opts '#SBATCH --cpus-per-task=32' \
  --sched-opts '#SBATCH --mem=32G'
```

`--select 1` requests one node, and `--walltime 15` requests 15 minutes (the `gpu-h100s` partition accepts walltimes up to 4 hours; use `gpu-h100` or `gpu-h100l` for longer runs). The `--sched-opts` flags are required on Kestrel because the GPU nodes are shared and neither CPUs, memory, nor GPUs are granted implicitly; here the job requests one quarter of a node (1 GPU, 32 of 128 cores, 32 GB of RAM). For larger runs, scale `--gpus-per-node`/`--cpus-per-task`/`--mem` to the job, or use `--exclusive` when the job needs the whole node (the `debug` GPU partition forbids `--exclusive` and is limited to one job per user, at most 2 nodes, 4 GPUs, half a node, and 1 hour). The `--gpus-per-node=N` form is equivalent to `--gpus=N` for a single-node job. The app and tag filters select the registered test job. Record the printed Slurm job ID. It identifies the Slurm allocation, not the ParslBox job.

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

A successful test has ParslBox status `Done` and output containing host and affinity information. The test covers host and affinity reporting, not GPU computation.

If the test does not finish, read `$RUN_DIR/pbx_scheduler.out` for Slurm startup problems and the app `.out` and `.err` files above. Cancel the allocation with `pbx scancel "$SLURM_JOB_ID"` if needed.

## 5. Running LAMMPS (kokkos) on the GPU nodes

Kestrel provides a LAMMPS build with the Kokkos CUDA backend for the H100 nodes. The build is a double-precision Kokkos 4.x binary at `/nopt/nlr/apps/kestrel-gpu/software/lammps/builds/lammps-22Jul2025/build-kokkos-double/lmp` (LAMMPS 22 July 2025, Kokkos 4.6.2, CUDA 12). Load it with the `lammps/22Jul2025-kokkos-double` module; do not use a CPU LAMMPS module for GPU runs. The `kestrel-gpu` ParslBox configuration wires this module into the built-in `lammps-kk` app, which launches LAMMPS as `lmp -k on g <ngpus> -sf kk -pk kokkos ...` (one rank per GPU).

Important: the module sets `MPICH_GPU_SUPPORT_ENABLED=1`, which makes Kokkos hand device buffers straight to Cray MPICH. With this build, multi-GPU runs through the CUDA-aware path fail inside the interconnect (`cuIpcOpenMemHandle: invalid argument` / `MPIDI_CRAY_Common_lmt_import_mem ... Invalid count`). The working configuration unsets the variable so Kokkos stages the halo exchange through host memory; results are identical and single-node and two-node 4-GPU runs were verified with it. Your `lammps-kk.kestrel-gpu` block should look exactly like this:

```yaml
lammps-kk:
  kestrel-gpu:
    executable_path: "/nopt/nlr/apps/kestrel-gpu/software/lammps/builds/lammps-22Jul2025/build-kokkos-double/lmp"
    environment_setup: |
      # Start with purge & reset so worker subprocesses
      # get a clean module environment (avoids subtle errors).
      module purge
      module reset
      module load lammps/22Jul2025-kokkos-double
      # The lammps module sets MPICH_GPU_SUPPORT_ENABLED=1, which makes Kokkos
      # pass device buffers straight to Cray MPICH (GTL/cuIpcOpenMemHandle fails
      # on this build). Unset it so Kokkos stages halo exchange through host.
      unset MPICH_GPU_SUPPORT_ENABLED
    # Optional: Override system MPI settings for this app
    # mpi:
    #   cpu_bind_method: rankfile
```

Register and submit a LAMMPS job the same way as the Python test, selecting the `lammps-kk` app:

```bash
mkdir "$WORK/first-lammps"
cp /path/to/your/in.friction "$WORK/first-lammps/in.friction"
pbx add "$WORK/first-lammps" --app lammps-kk --config kestrel-gpu \
  --nnodes 1 --ngpus 4 --input in.friction --tag lammps-test
pbx ls --tag lammps-test
```

For the submission, scale `--gpus-per-node`/`--ntasks-per-node` to the job (e.g. 4 GPUs with 4 ranks on one node) and keep `--project` pointing at your allocation. Multi-node LAMMPS jobs need one node count in `--select` and matching per-node flags. Note that the `lammps-kk` entry for `kestrel-cpu` ships as a placeholder and has not been validated on the CPU nodes; use the `kestrel-gpu` system for GPU runs.

## Next steps and references

For other applications, follow the references below and use a fresh project-local run directory for each submission. In later shells, set `WORK` to the recorded workspace, then run `module purge`, `module reset`, `module load python/3.13.12`, `source "$WORK/.venv/bin/activate"`, and `export PBX_DB_PATH="$WORK"` before using `pbx`.

- [Kestrel system overview](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/)
- [Running on Kestrel (partitions, GPU and example jobs)](https://natlabrockies.github.io/HPC/Documentation/Systems/Kestrel/Running/)
- [LAMMPS on Kestrel](https://natlabrockies.github.io/HPC/Documentation/Applications/lammps)
- [Kestrel MPI guide](https://natlabrockies.github.io/HPC/Documentation/Development/Programming_Models/mpi)
- ParslBox references include [configuration](https://github.com/fbhuiyan2/parslbox/blob/main/docs/config-file.md), [commands](https://github.com/fbhuiyan2/parslbox/blob/main/docs/commands.md) (including `pbx sbatch` and `pbx scancel`), [applications and status reporting](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md), and [custom applications](https://github.com/fbhuiyan2/parslbox/blob/main/docs/apps.md#custom-apps).
