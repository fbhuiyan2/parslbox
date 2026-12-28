# `job_test/` smoke-test kit

Small workloads check a fresh ParslBox installation, MPI setup, and scheduler wiring before real job preparation. The Python affinity test is the quickest check. LAMMPS and VASP cases additionally need their applications and input files configured.

## Quick start

Run from this directory so the generator can find its accompanying scripts. This example targets Polaris; replace the settings for your system:

```bash
CONFIG_NAME="polaris"
QUEUE="prod"
SELECT="2:ncpus=64:ngpus=4"
PROJECT="myproject"

python create_test_jobs.py "$CONFIG_NAME" --python hello_affinity.py 3 --tag firstrun
pbx ls -t firstrun
pbx qsub -c "$CONFIG_NAME" -N firstrun -q "$QUEUE" \
  --select "$SELECT" -T 15 -A "$PROJECT" -t firstrun
```

The generator writes `tests/python/` relative to the current directory and varies GPU shapes across single-GPU, multi-GPU, and one- or two-node jobs. One node does not fit every generated shape. This two-node Polaris example accommodates the largest shape; adjust it for your system and queue. Each job's `.out` file should include its hostname, visible GPU IDs, and CPU affinity. `hello_affinity.py` reports `Done` through `report_status("done")`.

`--project/-A` is optional when the site does not require an account. The other submission flags shown above are required. For SLURM, use a partition for `QUEUE` and a node count such as `SELECT="2"`.

## Contents

### `create_test_jobs.py`

Register generated LAMMPS, Python, Julia, or VASP jobs with varied resources and parent dependencies. Run `python create_test_jobs.py --help` for all flags and examples.

- `--lammps N` copies the LAMMPS `friction` example. The script derives its location from `lammps-kk`'s `executable_path`; use `--lmp-exm-dir` when auto-detection fails.
- `--python SCRIPT N` and `--julia SCRIPT N` use the accompanying environment scripts. Run from this directory so those files resolve.
- `--vasp N` copies the minimal inputs in `vasp_original_files/`.
- Generated jobs live under `tests/<app>/<job_name>/` relative to the current directory.

### Affinity scripts

`hello_affinity.py` and `hello_affinity_julia.jl` print hostname, GPU visibility, and CPU affinity. Their `*_env.sh` files provide the job environment. Both are suitable as `--input` targets for the corresponding `python` or `julia` app.

### `vasp_original_files/`

Contains `INCAR`, `KPOINTS`, `POSCAR`, and `POTCAR` for smoke tests only. Do not use this input set for production DFT work.

### `test_dynamic_jobs/`

`test_dynamic_orchestrator.py` creates spawner jobs. Each spawner adds five `hello_affinity.py` children through the Python API while running. Use `--ngpus` or `--nocc` to choose its resources, and see `--help` for `--njobs` and `--tag`.

Every child requests one GPU and is hardcoded to the tag `dynamic_test`, even when a custom `--tag` is used for parents. Submission filters must not exclude those children, and the allocation must have GPU capacity for them. A custom parent tag does not propagate to the children.

With dynamic submission, the default, the same run can discover the children when its filters include them. With `--static`, the initial claim excludes them and they remain `Ready` for a later run.

## Cleanup

Remove only the test registrations, then remove generated files when they are no longer needed:

```bash
pbx rm $(pbx filter -t firstrun)
```

`pbx rm all` deletes every job in the selected database, including non-test jobs. It asks for confirmation.
