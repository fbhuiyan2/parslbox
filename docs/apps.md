# ParslBox applications

ParslBox ships eight built-in apps and loads custom apps from `config.yaml`.

## Built-in apps

| App | Identifier | MPI | Input required | Default input | Success check |
|---|---|---|---|---|---|
| LAMMPS (Kokkos) | `lammps-kk` | Yes | Yes | `in.lammps` | `Total wall time:` in `log.lammps` |
| LAMMPS (plain) | `lammps` | Yes | Yes | `in.lammps` | `Total wall time:` in `log.lammps` |
| VASP | `vasp` | Yes | No | None | No execution error |
| ORCA | `orca` | Internal OpenMPI | Yes | `input.inp` | `****ORCA TERMINATED NORMALLY****` in any `.out` file |
| Python | `python` | Yes, 1 rank/node by default | Yes | None | `PBX_JOB_STATUS_REPORT` |
| Julia | `julia` | Yes, 1 rank/node by default | Yes | None | `PBX_JOB_STATUS_REPORT` |
| GROMACS | `gromacs` | Yes | Yes | `topol.tpr` | Final `mdrun` segment finished without a time-limit or signal stop, and no execution error |
| Quantum ESPRESSO | `qe` | Yes | Yes | None | `JOB DONE.` without a recognized stopped-early line, and no execution error |

## App-specific behavior

**ORCA** manages parallelism through its bundled OpenMPI and sets `SELF_LAUNCHES_MPI = True` on `OrcaApp`. pbx does not wrap it in `mpirun` or another ParslBox MPI prefix. It writes a `.nodes` file and passes `--host` to ORCA. Set `%pal nprocs N end` in the input and put ORCA's directory first on `PATH` so its bundled MPI is selected. Most `mpi:` settings do not affect this launch path. `use_short_hostnames` controls the hostnames written to the nodes file and host argument.

**Python and Julia** launch through `mpiexec` or `srun` with one rank per node by default. The scripts remain constrained to their assigned nodes whether or not they use `mpi4py` or `MPI.jl`. Both apps export `PBX_MPI_PREFIX` for scripts that launch nested MPI subprocesses.

**VASP** reads `INCAR`, `POSCAR`, `POTCAR`, and `KPOINTS` from the job directory, so no `--input` value is needed. If `executable_path` is empty, it selects `vasp_gpu` when GPUs are assigned and `vasp_std` otherwise. Its success check reports `Failed` on an execution error and `Done` otherwise. It does not inspect `OUTCAR`.

**LAMMPS (Kokkos)** uses identifier `lammps-kk`. The default is one rank per GPU. `--ranks-per-node/-rpn` overrides that ratio. Kokkos binds one GPU per MPI rank, and `-k on g N` expresses GPUs per node rather than additional devices per rank. Use one rank per GPU to drive every assigned GPU. Sharing and multi-GPU block assignments do not give a rank multiple Kokkos devices. pbx warns when ranks outnumber GPUs and when GPU blocks are uneven. `ranks_per_node` is capped by usable cores at `pbx add`; `pbx update` does not repeat that cap.

**LAMMPS (plain)** uses identifier `lammps` and runs without Kokkos. CPU jobs run `lmp -in <input>`. GPU jobs use the GPU package with `lmp -sf gpu -pk gpu N -in <input>`. In `-pk gpu N`, `N` is the number of GPUs visible per rank, taken from the Slurm step or workstation launcher, or calculated from the MPI wrapper and node resources for other backends. The GPU package requires a LAMMPS build with that package.

On a GPU system, omitting `--nocc` can assign all GPUs even when `--ngpus 0` is given. Set `--nocc 1.0` for a CPU-only job. `OMP_NUM_THREADS=1` is applied after `environment_setup`, so setting it there has no effect. Restart is not implemented. Success requires `log.lammps`, so moving the log with an input `log` command causes `Failed`. Execution errors are ignored when the success marker is present.

**GROMACS** runs `gmx_mpi mdrun` on a prebuilt `.tpr`; pbx does not run `gmx grompp`. The command sets `-deffnm`, `-s`, and `-cpi`. Do not override those flags, `-noappend`, or `-g` through `--args`, because the success check depends on the resulting log name. Extra `mdrun` flags are allowed.

The default `-ntomp` is calculated from a nominal core share and ranks per node. It is not guaranteed to match every rank's exact allotment when GPU/rank blocks are uneven. CPU jobs are assumed to hold the whole node because occupancy is not passed to the app, so pass `-ntomp` through `--args` when `--nocc` is below 1 or the nominal share is unsuitable. GPU jobs receive `-nb gpu` unless `-nb` is supplied. A user-supplied `-ntomp` or `-nb` replaces the default.

Every launch passes `-cpi <name>.cpt`. GROMACS starts from step 0 when no checkpoint exists, and `restart()` returns an empty patch so a `Restart` job re-runs the same command and can resume. A non-zero exit is `Failed`. A run stopped by `-maxh` or a signal is also `Failed` even if the log contains `Finished mdrun`. The launch safeguard refuses multiple ranks only when the executable's basename is exactly `gmx`, because that build can ignore the launcher and start independent simulations. It does not detect every thread-MPI build or other executable names. Point `executable_path` at `gmx_mpi` or use one rank.

**Quantum ESPRESSO** covers only `pw.x`, not `ph.x` or other QE programs. It runs `pw.x -in <input> > <output>.out`, replacing the input extension with `.out`. Input is required. Put flags such as `-nk` in `--args`.

`pw.x` can print `JOB DONE.` and exit zero after SCF non-convergence or a time limit. The success check therefore also rejects `convergence NOT achieved`, `Maximum CPU time exceeded`, and `Program stopped by user request`. Ion-relaxation non-convergence is not detected. A non-zero exit is `Failed`. `OMP_NUM_THREADS=1` is applied after `environment_setup`, which prevents configuring hybrid MPI+OpenMP runs there. Restart is not implemented.

The command and status-check descriptions above are derived from the checked-in source and unit tests. Site behavior remains unverified. Those tests do not show that plain LAMMPS, GROMACS, or QE has run on an HPC system or that its flags suit a target installation. Check program documentation and adjust unfixed flags through `--args`.

## Script-driven status reporting

Python and Julia scripts must report the final status. A missing report file after execution marks the job `Failed`. The report is `PBX_JOB_STATUS_REPORT` in the job directory and contains `Done` or `Failed`. pbx deletes it after reading.

### Python

```python
from parslbox.apps.utils import report_status

# Do work, then report the outcome.
if success:
    report_status("done")
else:
    report_status("failed")
```

`report_status()` accepts `done` or `failed`, case-insensitively, and raises `ValueError` for other values.

### Julia

```julia
open("PBX_JOB_STATUS_REPORT", "w") do f
    write(f, "Done")   # or "Failed"
end
```

### Nested MPI from Python or Julia

Use the exported launch prefix to retain pbx's resource binding:

```python
import os
import subprocess

mpi = os.environ.get("PBX_MPI_PREFIX", "")
subprocess.run(f"{mpi} ./my_mpi_binary input.dat", shell=True, check=True)
```

## Custom apps

Registration and per-system configuration are separate YAML blocks:

```yaml
custom_apps:
  my_app:
    module: "/path/to/my_app.py"
    class: "MyAppClass"

my_app:
  polaris:
    executable_path: "/path/to/exe"
    environment_setup: |
      module purge
      module reset
      module load my_module
  aurora-tile:
    executable_path: "/path/to/exe-aurora"
    environment_setup: |
      module purge
      module reset
      module load other_module
```

After registration, use `pbx add /path/to/job --app my_app --config polaris`.

### Write the class

Inherit from `AppBase` in `parslbox/apps/appbase.py` and provide:

| Attribute or method | Purpose |
|---|---|
| `INPUT_REQUIRED: bool` | Whether `--input/-i` is mandatory at registration. |
| `DFLT_INPUT: str \| None` | Default input when `--input` is omitted. |
| `get_command_template(**kwargs) -> str` | Construct the shell command. |

Optional overrides include:

| Method or attribute | Purpose |
|---|---|
| `get_default_ranks_per_node(...)` | Change the default rank policy. |
| `get_additional_setup(**kwargs)` | Add environment or shell setup before the command. |
| `preprocess(...)` | Prepare files or validate input before execution. |
| `check_success(...)` | Determine final status. |
| `postprocess(...)` | Clean up or analyze output after success. |
| `restart(job_dict)` | Handle a `Restart` job. See the contract below. |
| `min_remaining_walltime(job_dict) -> int` | Set a remaining-walltime floor for dispatch in seconds. Default `0` disables the gate. |
| `RUN_HOOKS_ON_COMPUTE: bool` | Run `preprocess` and `postprocess` on the assigned compute node instead of in the head-node orchestrator. Default `False`. Does not change `restart()`. |
| `SELF_LAUNCHES_MPI: bool` | Optional for built-in or custom apps that launch their own ranks and need no ParslBox MPI prefix. Default `False` leaves existing prefix consumers unchanged. |

A self-launching app still receives its resource assignment and must launch within it. The capability adds no YAML key and requires no submission API change.

A `restart()` result may patch only `in_file`, `env_file`, and `tag`. Other non-resource keys are logged and dropped. Resource fields (`ngpus`, `num_nodes`, `node_occupancy`, `ranks_per_node`, `mpi_opts`) are forbidden because resources are assigned before the hook runs and mark the job `Failed`. Returning `None` or `{}` re-runs unchanged. The base implementation raises `NotImplementedError`, which also marks the job `Failed`. `preprocess()` runs after either a successful patched or unmodified restart.

The walltime floor applies to both `Ready` and `Restart` jobs before `restart()` is called. A job below the floor stays in its current state for a later run. `LammpsKkRestart` sets a 3600-second floor.

Set `RUN_HOOKS_ON_COMPUTE = True` when hooks need node-local files or heavy job dependencies. The app is instantiated again on the compute node, so `__init__` must be side-effect-free. Hook arguments and return values pass through temporary JSON and `PBX_HOOK_RETURN` files in the job directory.

See [`parslbox/apps/EXAMPLE_NEW_APP.py`](https://github.com/fbhuiyan2/parslbox/blob/develop/parslbox/apps/EXAMPLE_NEW_APP.py) and the [included custom apps](https://github.com/fbhuiyan2/parslbox/blob/develop/parslbox/apps/custom_apps/README.md) for complete examples.

### Module paths

`module:` accepts an absolute file path, `~`, a path relative to the config directory, or an installed Python module name. Built-in names take precedence, and a conflicting custom app is not loaded. Custom classes must inherit `AppBase` and define the required attributes and method above.
