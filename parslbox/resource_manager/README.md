# ParslBox resource manager

The resource manager assigns nodes, CPU cores, and GPUs, then builds the MPI launch prefix for each job. Single-node jobs can share resources. Multi-node jobs receive exclusive nodes.

## Core modules

- `models.py` defines `NodeResource`, `JobResourceSpec`, and `ResourceAssignment`. The latter stores per-rank GPU and CPU assignments, hostnames, and environment exports.
- `resource_manager.py` initializes nodes, assigns resources, manages the backlog, and tracks node health.
- `rank_distribution.py` defines how GPUs and cores are divided among ranks. Scheduler placement and `pbx info` previews use the same code.
- `cpu_affinity.py` optionally prefers cores in a GPU's affinity group. Affinity strings use colon-separated groups of comma-separated ranges, such as `"0-15,128-143:16-31,144-159"`.
- `mpi_config.py` loads system and app MPI settings. `mpi_command_builder.py` constructs OpenMPI, MPICH, and srun commands.

## Job types and rank distribution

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

For oversubscribed CPU jobs, `rankfile` and `list` can represent the assigned set. srun uses `mask_cpu`. `depth` expresses exclusive cores per rank instead, and `depth <N>` uses the configured N. `cores` and `threads` are srun-native methods. `none` adds no explicit binding in the normal configured path, but sub-node srun still applies `mask_cpu`.

## MPI command generation

`MPICommandBuilder` starts with the launcher and rank layout, adds configured binding and host options, applies `disable` and `add`, and appends a GPU wrapper when enabled for OpenMPI or MPICH. srun uses native SLURM binding instead of a wrapper.

| Backend | Base layout and binding behavior |
|---|---|
| OpenMPI `mpirun` | `-np <total_ranks>`. The default `cpu_bind_method: none` adds `--map-by ppr:<ranks_per_node>:node`. `rankfile` and `list` generate a rankfile and use `--map-by rankfile:file=...`. `depth` uses `--map-by core:PE=N --bind-to core`. `use_hostlist` adds `-H`. |
| MPICH `mpiexec` | `-n <total_ranks> --ppn <ranks_per_node>`. `list` uses `--cpu-bind list:...`, `rankfile` uses `--rankfile`, and `depth` uses `--cpu-bind depth --depth N`. `use_hostlist` adds `-hosts`. |
| SLURM `srun` | `-N <nodes> -n <total_ranks> --ntasks-per-node <ranks_per_node>` and `--overlap`. Sub-node jobs use `--cpus-per-task` with `mask_cpu`. GPU jobs use `--gpus-per-node` and assignment-derived `map_gpu` or `mask_gpu`. `use_hostlist` adds `--nodelist`. |

Rankfiles contain per-rank host and CPU-slot information. GPU wrappers for OpenMPI and MPICH export per-rank visibility variables, including `CUDA_VISIBLE_DEVICES` and, where applicable, `ZE_AFFINITY_MASK`.

For non-srun single-node GPU assignments, `ResourceAssignment.get_env_vars()` exports the distinct assigned GPU IDs through `CUDA_VISIBLE_DEVICES` and `ZE_AFFINITY_MASK`. Tile mode formats the Intel value as `physical.tile`. The method returns no GPU environment variables for srun or multi-node assignments.

### SLURM sub-node allocations (untested)

The srun sub-node path assumes whole-node batch allocations in several places. It uses the system's `GPUS_PER_NODE`, numbers cores from zero through `CORES_PER_NODE`, and starts CPU workers from `MAX_WORKERS_PER_NODE * nodes` rather than the cores held by the batch.

Shared-node systems can instead provide fewer GPUs and a different core set. On Kestrel, Anvil, Delta, Expanse, Bridges-2, and Midway3, the site's `ConstrainDevices` setting affects interpretation of GPU IDs, not CPU partitions. Validate both the visible GPUs and the core set for shared allocations. Use whole-node allocations until the target system has been checked.

## Overrides

MPI settings live under `<system>.mpi` and `<app>.<system>.mpi`, not `mpi_overrides`. App values take precedence over system values, which take precedence over system-class and backend defaults. Scalar values replace lower-priority values. An app's `disable` or `add` list replaces the corresponding lower-priority list.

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

`disable` accepts exact flags or substrings. Matching removes the flag and its following value when present. The special value `gpu-wrapper` suppresses the wrapper. `add` appends items after template substitution and splits each item on spaces.

Template variables are `{rankfile_path}`, `{wrapper_path}`, `{hostlist}`, `{total_ranks}`, `{ranks_per_node}`, and `{cores_per_rank}`. Rankfiles and wrappers are generated on demand when their variables are used.

For example, an OpenMPI 4.x configuration can replace the default rankfile mapping:

```yaml
lammps:
  lcrc-swing:
    mpi:
      disable: ["--map-by"]
      add: ["--rankfile {rankfile_path}"]
```

Check the resulting command with `pbx info <ids> --cmdline <system>` before submitting a site-specific override.

## Node health

Node health escalation counts distinct job IDs with node-suspicious errors, not consecutive failure events. Job-specific or unrecognized errors do not count against a node. One job cannot suspect or quarantine a node by itself, even when it spans several nodes or is retried.

The default tracker marks a node `SUSPECTED` at two distinct failing jobs and `QUARANTINED` at four. System configs can override the threshold and quarantine duration. `free_resources_with_health_check(job_id, job_succeeded, error_message)` records the outcome before freeing resources. `get_node_health_summary()` reports node and system health for recovery and scheduling decisions.
