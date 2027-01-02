# ParslBox resource manager

The resource manager assigns and tracks nodes, CPU cores, GPUs, and RAM. MPI command builders translate each assignment into launch prefixes, and apps launch their commands. Slurm profiles retain the common application path below for prefix-consuming apps whose resolved MPI backend is `srun`. PBS and workstation behavior is unchanged.

## Core modules

- `models.py` defines `NodeResource`, `JobResourceSpec`, and `ResourceAssignment`. The latter stores per-rank GPU and CPU assignments, hostnames, and environment exports.
- `resource_manager.py` initializes nodes, assigns resources, manages the backlog, and tracks node health.
- `rank_distribution.py` defines how GPUs and cores are divided among ranks. Scheduler placement and `pbx info` previews use the same code.
- `cpu_affinity.py` optionally prefers cores in a GPU's affinity group. Affinity strings use colon-separated groups of comma-separated ranges, such as `"0-15,128-143:16-31,144-159"`.
- `mpi_config.py` loads system and app MPI settings. `mpi_command_builder.py` defines `MPICommandBuilder`, which builds only OpenMPI and MPICH commands.
- The native `srun` module is `slurm_steps.py`.

## Job types and rank distribution

The following assignment rules describe explicit resource-assignment paths such as OpenMPI and MPICH. They do not describe CPU and GPU ID selection in the common Slurm `srun` application path. Single-node jobs can share resources in the explicit assignment path. Multi-node jobs receive exclusive nodes there.

`JobResourceSpec.detect_job_type(system_config)` returns:

| Type | Condition |
|---|---|
| `subnode_cpu` | One node and `node_occupancy < 1.0` |
| `subnode_gpu` | One node and fewer GPUs than the system provides |
| `fullnode_cpu` | Full-node CPU or multi-node CPU |
| `fullnode_gpu` | Full-node GPU or multi-node GPU |

Multi-node jobs require completely free nodes and use `node_occupancy = 1.0`. CPU occupancy controls the cores owned by a single-node CPU job. GPU jobs also receive CPU blocks, with affinity preferred when configured.

Rank assignment follows these rules:

- With no more ranks than GPUs, GPUs are distributed in blocks, remainder first.
- With more ranks than GPUs, ranks round-robin over GPUs and share the corresponding CPU block.
- CPU-only ranks receive disjoint contiguous core blocks when cores are sufficient.
- When CPU ranks outnumber cores, each rank receives the whole owned set in the assignment. The launch binding may not be able to express that set.

`ranks_per_node` is capped by usable hardware threads at `pbx add`. `pbx update` does not repeat that cap. Exceeding the job's GPUs or cores produces a warning rather than a failure. Uneven GPU blocks also produce a warning because an app using one GPU count for every rank can only use the smallest block.

For OpenMPI and MPICH, `rankfile` and `list` can represent the assigned set. `depth` expresses exclusive cores per rank instead, and `depth <N>` uses the configured N. Native `srun` application steps use Slurm thread binding for app CPU binding.

## MPI command generation

`MPICommandBuilder` retains the OpenMPI and MPICH launch behavior, including configured binding and host options, `disable` and `add`, and optional GPU wrappers. The common Slurm `srun` path uses native Slurm placement and binding instead of a GPU wrapper.

| Backend | Base layout and binding behavior |
|---|---|
| OpenMPI `mpirun` | `-np <total_ranks>`. The default `cpu_bind_method: none` adds `--map-by ppr:<ranks_per_node>:node`. `rankfile` and `list` generate a rankfile and use `--map-by rankfile:file=...`. `depth` uses `--map-by core:PE=N --bind-to core`. `use_hostlist` adds `-H`. |
| MPICH `mpiexec` | `-n <total_ranks> --ppn <ranks_per_node>`. `list` uses `--cpu-bind list:...`, `rankfile` uses `--rankfile`, and `depth` uses `--cpu-bind depth --depth N`. `use_hostlist` adds `-hosts`. |
| SLURM `srun` | `--nodes <nodes> --ntasks <total_ranks> --ntasks-per-node <ranks_per_node>`. Application and hook steps use `--exact` without `--overlap`. See the common application path below. |

Rankfiles contain per-rank host and CPU-slot information. GPU wrappers for OpenMPI and MPICH export per-rank visibility variables, including `CUDA_VISIBLE_DEVICES` and, where applicable, `ZE_AFFINITY_MASK`.

For non-srun single-node GPU assignments, `ResourceAssignment.get_env_vars()` exports the distinct assigned GPU IDs through `CUDA_VISIBLE_DEVICES` and `ZE_AFFINITY_MASK`. Tile mode formats the Intel value as `physical.tile`. The method returns no GPU environment variables for srun or multi-node assignments.

### Common Slurm `srun` application path

Every Slurm profile retains this application path for a prefix-consuming app whose resolved MPI backend is `srun`. The resolved `mpi.backend: srun` always selects the same native exact application engine for that app, with no YAML selector or mode stanza. Supported native application options keep their existing meaning.

Slurm must report enough memory for admission. If the final batch script has no memory directive, Slurm chooses site or partition defaults. An explicit batch `--mem` is unnecessary when that default is usable and reported. Native application and hook steps use `--exact` without `--overlap`. Hooks remain separate one-CPU, no-GPU steps. For these native steps, Slurm selects CPU and GPU IDs, and app CPU binding uses Slurm thread binding. ParslBox does not assign Linux GPU device IDs for these steps.

Batch `--mem` is per node, not an app-step limit. For every Slurm job, the shared allocator tracks a fractional memory budget by applying the larger of the reserved CPU and GPU fractions to usable per-host RAM. `<app>.<system>.slurm_step_memory_mib` optionally replaces that budget with a positive integer in MiB per node. Only the exact `srun` renderer passes the budget to Slurm as a step `--mem` request. For self-launching apps and apps using OpenMPI or MPICH prefixes, the tracked budget is not a hard launcher limit. PBX has no built-in universal 32 or 64 GiB batch-memory default. The getting-started guides request 32 GiB explicitly as an example.

Native `srun` app requests require uniform GPU/rank ratios, so either the GPU count or the rank count must divide the other. CPU oversubscription is not permitted.

SimpleLauncher placement is batch-local. `kestrel-cpu`, `perlmutter-cpu`, and `perlmutter-gpu` use distributed `SrunLauncher` workers across their allocated nodes. `kestrel-cpu-simple`, `perlmutter-cpu-simple`, and `perlmutter-gpu-simple` opt into batch-local `SimpleLauncher` placement. Other profiles, including `kestrel-gpu`, are unchanged.

For distributed workers, the outer worker `srun` step is GPU-free and uses `--overlap`. Native application and hook steps use `--exact` without `--overlap`. Disjoint exact application and hook steps can run concurrently without sharing resources.

`perlmutter-gpu-srun` is retired. Migrate its system and app YAML keys to `perlmutter-gpu` without overwriting existing entries. To retain the former batch-local `perlmutter-gpu` configuration, move its system and app keys to `perlmutter-gpu-simple` instead.

### Mixed launchers in one Slurm allocation

`pbx run` creates one `ResourceManager` per Slurm allocation and initializes it from `slurm_grant`. The manager reads actual per-host CPU, GPU, and RAM grants, not installed hardware or `DRAM_PER_NODE`. Every job in the allocation shares its existing reservation and packing rules, regardless of application launcher. Profile-specific Parsl worker placement remains independent of per-job launch selection.

`create_parsl_future` selects each job's application launch path:

- A prefix-consuming app with resolved `mpi.backend: srun` receives an exact `srun` step.
- A prefix-consuming OpenMPI or MPICH app receives an `mpirun` or `mpiexec` prefix.
- An app class with `SELF_LAUNCHES_MPI = True` receives no ParslBox MPI prefix and launches its own ranks.

`AppBase.SELF_LAUNCHES_MPI` is optional for built-in and custom apps and defaults to `False`. ORCA sets `SELF_LAUNCHES_MPI = True` for its internal OpenMPI launch. A self-launching app still receives its assignment and must launch within it. Existing prefix consumers require no changes. No new YAML keys or required API changes are introduced for mixed launcher batches.

CPU, GPU, and RAM reservations coordinate packing across these launch paths. They do not by themselves establish launcher enforcement or isolation. Native `srun` steps carry explicit Slurm step requests. Enforcement for MPI-prefix and self-launching apps remains launcher- and site-specific. OpenMPI and MPICH retain their prefix launch paths. PBS and workstation behavior remain unchanged.

Two earlier two-node mixed smoke tests passed on Perlmutter GPU with distributed workers (formerly `perlmutter-gpu-srun`) and batch-local workers (formerly `perlmutter-gpu`). The passes correspond to the layouts now selected by `perlmutter-gpu` and `perlmutter-gpu-simple`, respectively. The Perlmutter passes do not live-validate the new CPU profiles or establish universal resource enforcement, isolation, or scaling behavior. The new mixed-launcher path has not been validated on HPC systems.

### Memory accounting limitation

The 1024 MiB (1 GiB) `_RUNNER_MEMORY_MIB` value is PBX admission headroom on the batch host only, not a Slurm request or per-manager allocation. Memory used by distributed Parsl workers has no separate PBX allowance and can contribute to a node out-of-memory (OOM) event if actual combined usage approaches the enforced job limit. No OOM failure was observed in the reported tests.

For OOM troubleshooting, check Slurm accounting and job logs for OOM evidence. Raise the batch per-node `--mem` request if eligible allocatable RAM remains. If the allocation is already at its limit, choose a higher-memory node or profile, or a partition with more memory. If an app sets `slurm_step_memory_mib` and an exact `srun` step reaches its memory limit, review that cap too.

## Overrides

MPI settings live under `<system>.mpi` and `<app>.<system>.mpi`, not `mpi_overrides`. App values take precedence over system values, which take precedence over system-class and backend defaults. Scalar values replace lower-priority values.

Native `srun` app commands accept only `--mpi` overrides, limited to one per command. They do not accept raw resource overrides, wrapper settings, or `disable` rules. The optional per-app `slurm_step_memory_mib` setting remains available under `<app>.<system>`.

For OpenMPI and MPICH, an app's `disable` or `add` list replaces the corresponding lower-priority list.

```yaml
sophia:
  mpi:
    backend: openmpi
    cpu_bind_method: rankfile
    use_gpu_wrapper: true
    use_hostlist: true
    disable: ["-H"]
    add: ["--bind-to core"]

vasp:
  sophia:
    executable_path: "/path/to/vasp_gpu"
    mpi:
      cpu_bind_method: depth
      add: ["--map-by core:PE={cores_per_rank}"]
```

Other supported keys include `mpi_cmd`, `use_hostlist_slots`, `use_short_hostnames`, and `env_setup`. `env_setup` runs before the app's `environment_setup`.

For OpenMPI and MPICH, `disable` accepts exact flags or substrings. Matching removes the flag and its following value when present. The special value `gpu-wrapper` suppresses the wrapper. `add` appends items after template substitution and splits each item on spaces.

Template variables are `{rankfile_path}`, `{wrapper_path}`, `{hostlist}`, `{total_ranks}`, `{ranks_per_node}`, and `{cores_per_rank}`. Rankfiles and wrappers are generated on demand when their variables are used.

For example, an OpenMPI 4.x configuration can replace the default rankfile mapping:

```yaml
lammps:
  lcrc-swing:
    mpi:
      disable: ["--map-by"]
      add: ["--rankfile {rankfile_path}"]
```

Check the resulting command with `pbx info <ids> --cmdline <system>` before submitting a site-specific OpenMPI or MPICH override.

## Node health

Node health escalation counts distinct job IDs with node-suspicious errors, not consecutive failure events. Job-specific or unrecognized errors do not count against a node. One job cannot suspect or quarantine a node by itself, even when it spans several nodes or is retried.

The default tracker marks a node `SUSPECTED` at two distinct failing jobs and `QUARANTINED` at four. System configs can override the threshold and quarantine duration. `free_resources_with_health_check(job_id, job_succeeded, error_message)` records the outcome before freeing resources. `get_node_health_summary()` reports node and system health for recovery and scheduling decisions.
