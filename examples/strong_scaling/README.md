# LAMMPS strong scaling with ParslBox

The scripts register LAMMPS jobs at several GPU or core counts and register a Python analysis job. Strong scaling keeps the problem size fixed while increasing resources.

## Files

- `lammps_strong_scale_orchestrator.py` creates directories, copies inputs, and registers jobs through `ParslBox.add_jobs()`.
- `plot_strong-scale-results.py` reads `log.lammps` files and writes plots, CSV data, and a summary.
- `python_env-setup.sh` supplies environment settings for the analysis job.

## Quick start

Copy the scripts and your LAMMPS input, structure, and force-field files into one working directory. The orchestrator requires `plot_strong-scale-results.py` and `python_env-setup.sh` in that directory. Run it from that directory because it resolves these files from the shell's current working directory, not from the script's own location.

```bash
python lammps_strong_scale_orchestrator.py polaris \
  --gpus 1 2 4 --fstruct data.lmp --ff pair_coeff.dat

QUEUE="prod"                  # replace with your PBS queue
SELECT="2:ncpus=64:ngpus=4"  # two Polaris GPU nodes
WALLTIME="4h"
PROJECT="myproject"           # replace with your account

pbx ls -t strong_scale
pbx qsub --config polaris --job-name strong_scale --queue "$QUEUE" \
  --select "$SELECT" --walltime "$WALLTIME" --project "$PROJECT" \
  --tags strong_scale
```

Replace the example settings with values for the target system and size the allocation for the registered jobs. The tag selects both the LAMMPS jobs and the analysis job. `--project/-A` is optional; omit it when the site does not require an account. The other submission flags shown here are required. For SLURM, use `pbx sbatch`, a partition for `--queue`, and a node count such as `SELECT="2"` for `--select`.

The orchestrator prints a bare `pbx qsub` hint. The hint is misleading with the current CLI and will not submit a valid job by itself.

## Orchestrator arguments

```text
python lammps_strong_scale_orchestrator.py <config_name> \
  (--gpus N [N ...] | --cores N [N ...]) \
  --fstruct FILE --ff FILE [--in FILE] [--rankspercore N] [--tag TAG]
```

- `--gpus` and `--cores` are required and mutually exclusive. Provide at least two positive scale points.
- `--fstruct` and `--ff` are required. `--in` defaults to `in.lammps`.
- `--rankspercore` defaults to `1` for CPU scaling. `--tag` defaults to `strong_scale`.
- Counts above the system's GPUs or cores per node must be multiples of that per-node value. The script calculates the node count with ceiling division.

CPU mode still registers the app as `lammps-kk`, not the plain `lammps` app. The target configuration therefore needs a suitable Kokkos LAMMPS executable even for `--cores` runs.

Examples:

```bash
python lammps_strong_scale_orchestrator.py polaris \
  --gpus 1 2 4 --fstruct data.lmp --ff pair_coeff.dat --in in.friction

python lammps_strong_scale_orchestrator.py crux \
  --cores 1 8 64 --fstruct data.lmp --ff pair_coeff.dat --rankspercore 2
```

## Registered jobs and dependencies

For each scale point, the script creates `<count>gpu/` or `<count>core/`, copies the three input files, and registers a `lammps-kk` job. GPU jobs receive `ngpus` and `nnodes`. CPU jobs use fractional `node_occupancy` below one node, or whole-node resource settings otherwise.

The script does not pass parent IDs between LAMMPS jobs. They are independent registrations, not a sequential chain. The analysis job receives only the last LAMMPS job as its parent. It is therefore not guaranteed to wait for every scale point. Add the required parent dependencies explicitly if the analysis must wait for all logs.

The analysis job uses the `python` app, `node_occupancy=0.1`, the same tag, and `python_env-setup.sh` as its environment file.

## Analysis

Run the analysis manually when needed:

```bash
python plot_strong-scale-results.py \
  --base-dir . --output-prefix strong_scaling --mode auto
```

`--mode` accepts `gpu`, `core`, or `auto`. Auto-detection looks for directories ending in `gpu` or `core`. The default output prefix is `strong_scaling` and produces:

- `strong_scaling_performance.png`
- `strong_scaling_efficiency.png`
- `strong_scaling_data.csv`
- `strong_scaling_summary.txt`

The plots are saved at 300 DPI. The analyzer searches each `log.lammps` from the bottom for a line like:

```text
Performance: 2.215 ns/day, 10.834 hours/ns, 25.639 timesteps/s, 63.483 katom-step/s
```

It records ns/day, hours/ns, timesteps/s, and atom-step/s, normalizing the atom-step prefix to katom-step/s. It also reads the last `timestep` value.

Speedup is performance divided by the first successfully parsed scale point. Efficiency is speedup divided by `count / baseline_count`, multiplied by 100. The baseline is not required to be one GPU or core.

## Environment and troubleshooting

`python_env-setup.sh` sets `PYTHONPATH`, `MPLBACKEND=Agg`, and `MPLCONFIGDIR`. Its module loads and package installations are commented examples, not completed setup. Install matplotlib, numpy, and pandas and uncomment site-appropriate commands before running the analysis.

If analysis finds no data, check that every expected directory contains a readable `log.lammps` with the performance line. Use `pbx ls --status Failed` and the individual job logs to diagnose registration or execution failures. Check dependencies with `pbx info <ids> --parents` when analysis starts before all expected logs are available.
