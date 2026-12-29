from functools import cached_property
from pathlib import Path
import shlex
import socket
import sys

from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.executors.high_throughput.executor import DEFAULT_LAUNCH_CMD
from parsl.launchers import SimpleLauncher

from parslbox.system_configs.local_provider import WorkstationProvider

from parslbox.system_configs.base_sysconf import SystemConfig
from parslbox.utils import local_hardware


LOCAL_PROFILE = "local"


class LocalSystemConfig(SystemConfig):
    SYSTEM_NAME = "Local workstation"
    SCHEDULER = None
    MPI_BACKEND = "openmpi"
    MPI_CMD_TO_USE = "mpirun"

    @cached_property
    def hardware(self) -> local_hardware.LocalHardware:
        return local_hardware.detect_local_hardware()

    @property
    def CORES_PER_NODE(self) -> int:
        return self.hardware.logical_cpus

    @property
    def GPUS_PER_NODE(self) -> int:
        backends = self.hardware.gpu_backends
        return len(backends[0].devices) if len(backends) == 1 else 0

    @property
    def GPU_TYPE(self) -> str | None:
        backends = self.hardware.gpu_backends
        return backends[0].backend if len(backends) == 1 else None

    @property
    def MAX_WORKERS_PER_NODE(self) -> int:
        return self.CORES_PER_NODE

    def detect_resources(self) -> tuple[int, int]:
        return 1, self.GPUS_PER_NODE

    def _get_node_hostnames(self, num_nodes: int) -> list[str]:
        return [socket.gethostname()]

    def get_config(self, run_dir: Path, retries: int = 0, max_workers: int | None = None) -> Config:
        # Dynamic discovery can add work even if only one job is initially Ready.
        # ResourceManager, not the number of initial rows, controls admission.
        workers = self.MAX_WORKERS_PER_NODE
        python = shlex.quote(sys.executable)
        return Config(
            executors=[HighThroughputExecutor(
                label="htex_local",
                # Parsl's ZMQ URL builder requires a numeric bind address.
                address="127.0.0.1",
                max_workers_per_node=workers,
                cores_per_worker=1,
                cpu_affinity="none",
                prefetch_capacity=0,
                launch_cmd=DEFAULT_LAUNCH_CMD.replace(
                    "process_worker_pool.py",
                    f"{python} -m parsl.executors.high_throughput.process_worker_pool", 1,
                ).replace("--logdir={logdir}", '--logdir="{logdir}"'),
                # Parsl starts the interchange in our foreground process group.
                # Detach it before importing its entry point: terminal Ctrl-C
                # must reach the runner, not the peer needed by Parsl cleanup.
                interchange_launch_cmd=[
                    sys.executable, "-c",
                    "import os, runpy; os.setsid(); "
                    "runpy.run_module('parsl.executors.high_throughput.interchange', run_name='__main__')",
                ],
                provider=WorkstationProvider(
                    init_blocks=1, min_blocks=1, max_blocks=1, launcher=SimpleLauncher(),
                    worker_init=f"export PARSL_CORES={self.CORES_PER_NODE}",
                ),
            )],
            run_dir=str(run_dir), retries=retries, strategy=None, usage_tracking=0,
        )
