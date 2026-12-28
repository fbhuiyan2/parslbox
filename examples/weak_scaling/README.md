# LAMMPS weak scaling with ParslBox

The scripts replicate a small LAMMPS structure, register jobs at several GPU or core counts, and register a Python analysis job. Weak scaling aims to keep work per compute unit approximately constant while total system size grows.

## Files

- `lammps_weak_scale_orchestrator.py` parses the structure, chooses replication factors, creates directories, and registers jobs through `ParslBox.add_jobs()`.
- `plot_weak-scale-results.py` reads the resulting logs and writes plots, CSV data, and a summary.
- `python_env-setup.sh` supplies environment settings for the analysis job.

## Quick start

Copy the scripts and your input, structure, and force-field files into one working directory. The orchestrator requires `plot_weak-scale-results.py` and `python_env-setup.sh` in that directory. Run it from that directory because it resolves these files from the shell's current working directory, not from the script's own location.

```bash
python lammps_weak_scale_orchestrator.py polaris \
  --gpus 1 2 4 --fstruct small.lmp --ff pair_coeff.dat

QUEUE="prod"                  # replace with your PBS queue
SELECT="2:ncpus=64:ngpus=4"  # two Polaris GPU nodes
WALLTIME="4h"
PROJECT="myproject"           # replace with your account

pbx ls -t weak_scale
pbx qsub --config polaris --job-name weak_scale --queue "$QUEUE" \
  --select "$SELECT" --walltime "$WALLTIME" --project "$PROJECT" \
  --tags weak_scale
```

Replace the example settings with values for the target system and size the allocation for the registered jobs. The tag selects both the LAMMPS jobs and the analysis job. `--project/-A` is optional; omit it when the site does not require an account. The other submission flags shown here are required. For SLURM, use `pbx sbatch`, a partition for `--queue`, and a node count such as `SELECT="2"` for `--select`.

The orchestrator prints a bare `pbx qsub` hint. The hint is misleading with the current CLI and will not submit a valid job by itself.

## Orchestrator arguments

```text
python lammps_weak_scale_orchestrator.py <config_name> \
  (--gpus N [N ...] | --cores N [N ...]) \
  --fstruct FILE --ff FILE [--in FILE] [--natoms-per-unit N] \
  [--rankspercore N] [--tag TAG]
```

- `--gpus` and `--cores` are required and mutually exclusive. Provide at least two positive scale points.
- `--fstruct` and `--ff` are required. `--in` defaults to `in.lammps`.
- `--natoms-per-unit` defaults to `250` and must be positive.
- `--rankspercore` defaults to `1` for CPU scaling. `--tag` defaults to `weak_scale`.
- Counts above the system's GPUs or cores per node must be multiples of that per-node value. The script calculates the node count with ceiling division.

CPU mode still registers the app as `lammps-kk`, not the plain `lammps` app. The target configuration therefore needs a suitable Kokkos LAMMPS executable even for `--cores` runs.

Examples:

```bash
python lammps_weak_scale_orchestrator.py polaris \
  --gpus 1 2 4 --fstruct small.lmp --ff pair_coeff.dat \
  --natoms-per-unit 500

python lammps_weak_scale_orchestrator.py crux \
  --cores 1 8 64 --fstruct small.lmp --ff pair_coeff.dat \
  --rankspercore 2 --tag my_weak_scaling_test
```

## Replication and input requirements

For scale count N, the target is `natoms_per_unit * N` atoms. The script computes `scale_factor = target_atoms / initial_atoms`, starts with a cubic estimate, and searches nearby integer `nx`, `ny`, and `nz` values. It selects the factors minimizing:

```text
abs(initial_atoms * nx * ny * nz - target_atoms)
```

Replication is therefore approximate. If the target does not exceed the initial atom count, the script uses `1 1 1`. It prints the selected factors, actual atom count, and target for every scale point.

The parser reads the first recognizable atom count and all three box-bound pairs. It warns at 100 atoms or more and at box volume 1,000,000 or more. The parser treats them as warnings, not hard input limits.

For replication to be inserted, the input needs a line beginning with `read_data`. The script inserts `replicate nx ny nz` immediately after the first such line when any factor exceeds one. It does not reject an existing `replicate` command or prove that the input is suitable. Use a valid LAMMPS data file, periodic boundaries appropriate for replication, and an input without conflicting replication commands.

Each scale directory receives the original structure and force-field files plus a modified input file. The structure itself is not rewritten. LAMMPS performs replication when it reads the modified input.

## Registered jobs and dependencies

GPU jobs receive `ngpus` and `nnodes`. CPU jobs use fractional `node_occupancy` below one node, or whole-node resource settings otherwise. Every LAMMPS job uses `lammps-kk` and the selected tag.

The script does not pass parent IDs between LAMMPS jobs. They are independent registrations, not a sequential chain. The analysis job receives only the last LAMMPS job as its parent. It is therefore not guaranteed to wait for every scale point. Add the required parent dependencies explicitly if the analysis must wait for all logs.

The analysis job uses the `python` app, `node_occupancy=0.1`, the same tag, and `python_env-setup.sh` as its environment file.

## Analysis

Run the analysis manually when needed:

```bash
python plot_weak-scale-results.py \
  --base-dir . --output-prefix weak_scaling --mode auto
```

`--mode` accepts `gpu`, `core`, or `auto`. Auto-detection looks for directories ending in `gpu` or `core`. The default output prefix is `weak_scaling` and produces:

- `weak_scaling_performance.png`
- `weak_scaling_efficiency.png`
- `weak_scaling_system_size.png`
- `weak_scaling_data.csv`
- `weak_scaling_summary.txt`

The plots are saved at 300 DPI. The analyzer searches each `log.lammps` from the bottom for a line like:

```text
Performance: 2.215 ns/day, 10.834 hours/ns, 25.639 timesteps/s, 63.483 katom-step/s
```

It records ns/day, hours/ns, timesteps/s, and atom-step/s, normalizing the atom-step prefix to katom-step/s. Weak-scaling efficiency is performance at a scale point divided by performance at the first successfully parsed scale point, multiplied by 100. The baseline is not required to be one GPU or core.

The system-size analysis uses atom counts extracted from the logs. Check those values against the orchestrator's replication report before interpreting the system-size plot. Approximate replication and communication overhead can both affect the results.

## Environment and troubleshooting

`python_env-setup.sh` sets `PYTHONPATH`, `MPLBACKEND=Agg`, and `MPLCONFIGDIR`. Its module loads and package installations are commented examples, not completed setup. Install matplotlib, numpy, and pandas and uncomment site-appropriate commands before running the analysis.

If the parser reports a missing atom count or incomplete box bounds, check the data-file header. If analysis finds no performance data, check every expected `log.lammps`. Use `pbx ls --status Failed` and the individual job logs for execution failures. Check dependencies with `pbx info <ids> --parents` when analysis starts before all expected logs are available.

## Citation

The original example included the following placeholder. No replacement citation is asserted here:

```text
[ParslBox citation information]
```
