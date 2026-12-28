# Custom applications

Register custom classes in `config.yaml` under `custom_apps`, then configure each app and system in a separate top-level block. See [`docs/apps.md`](../../../docs/apps.md#custom-apps) for the complete interface.

## `lammps-kk-restart`

`LammpsKkRestart` extends `lammps-kk` with checkpoint-based restart handling for `Restart` jobs, including jobs in a `--respawn` chain.

Each job directory needs:

- `in.lammps` for the initial link.
- `in.restart_template.lammps` with `variable sim_total_steps equal <int>`, `variable link equal <<PBX_LINK>>`, `variable remaining_steps_2_run equal <<PBX_REMAINING_STEPS>>`, and `variable restart_file string <<PBX_RESTART_FILE>>`.
- The usual `read_restart ${restart_file}`, `dump_link-${link}.lammpsdump`, and `run ${remaining_steps_2_run}` commands using those variables.

At each restart, the app renames `log.lammps` to `log_link-<N-1>.lammps`, selects the highest-step `restart.<step>` file, and clamps the remaining step count at zero. It substitutes the three placeholders, writes `in.restart_link-<N>.lammps`, and patches `in_file`. A missing template, checkpoint, or `sim_total_steps` declaration fails the restart.

After a successful final job, `postprocess()` appends `dump_link-*.lammpsdump` files to `dump.lammpsdump` in numeric order. It does not delete the source files. `RUN_HOOKS_ON_COMPUTE = True` runs preprocess and postprocess hooks on the assigned compute node. It does not move `restart()` off the orchestrator.

```yaml
custom_apps:
  lammps-kk-restart:
    module: "/path/to/parslbox/parslbox/apps/custom_apps/lammps_kk_restart.py"
    class: "LammpsKkRestart"

lammps-kk-restart:
  <system_name>:
    executable_path: "/path/to/lmp"
    environment_setup: |
      module purge
      module reset
      module load lammps/kokkos
```

The app declares a 3600-second remaining-walltime floor. Current dispatch code applies that floor to both `Ready` and `Restart` jobs before calling `restart()`. A job below the floor stays in its current state for a later run.

## `lammps-cpu`

`LammpsBasicApp` runs standard CPU LAMMPS without Kokkos flags. It is useful on CPU-only systems or when Kokkos is unavailable. Its command ends in `-in <input>`, and its success check requires `Total wall time:` in `log.lammps`. Execution errors are ignored when that marker is present.

```yaml
custom_apps:
  lammps-cpu:
    module: "/path/to/parslbox/parslbox/apps/custom_apps/lammps_cpu.py"
    class: "LammpsBasicApp"

lammps-cpu:
  lcrc-improv:
    executable_path: "/path/to/lmp"
    environment_setup: |
      module purge
      module reset
      module load lammps
      export OMP_NUM_THREADS=1
      export OMP_PROC_BIND=spread
      export OMP_PLACES=cores
```

Add a job through the CLI, not through YAML:

```bash
pbx add /path/to/job_dir --app lammps-cpu --config lcrc-improv \
  --input in.lammps --nnodes 2 --ranks-per-node 64
```

## Write another custom app

Create a Python class that inherits `AppBase` and defines `INPUT_REQUIRED`, `DFLT_INPUT`, and `get_command_template(**kwargs)`. Optional overrides include `get_default_ranks_per_node()`, `get_additional_setup()`, `preprocess()`, `check_success()`, `postprocess()`, `restart(job_dict)`, `min_remaining_walltime(job_dict)`, and `RUN_HOOKS_ON_COMPUTE`.

A restart patch may change only `in_file`, `env_file`, and `tag`. Unknown non-resource keys are logged and dropped. Resource fields such as `ngpus`, `num_nodes`, `node_occupancy`, `ranks_per_node`, and `mpi_opts` are forbidden because resources are assigned before `restart()` runs. Returning `None` or `{}` re-runs the job unchanged. The base implementation raises `NotImplementedError`, which marks the job `Failed`.

Registration and per-system configuration are separate:

```yaml
custom_apps:
  my-app:
    module: "/path/to/my_app.py"
    class: "MyApp"

my-app:
  <system_name>:
    executable_path: "/path/to/executable"
    environment_setup: |
      module purge
      module reset
```

Module paths may be absolute, use `~`, be relative to the config directory, or name an installed Python module. Built-in names take precedence, so custom apps cannot override any of the eight built-in identifiers. Custom classes must inherit `AppBase` and implement its required interface. See `lammps_cpu.py` and `lammps_kk_restart.py` for complete examples.
