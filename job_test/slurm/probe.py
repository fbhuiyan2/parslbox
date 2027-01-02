"""Record per-rank affinity and exercise every visible CUDA device."""

import argparse
import ctypes as C
import json
import os
import socket
import time
from pathlib import Path

from parslbox.apps.utils import report_status


class GPUOps:
    def __init__(self):
        try:
            self.lib = C.CDLL('libcuda.so.1')
        except OSError:
            self.lib = None

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f'{name} failed with CUDA driver status {code}')

    def exercise(self, expected):
        if self.lib is None:
            if not expected:
                return []
            raise RuntimeError('CUDA driver library unavailable')
        code = self.lib.cuInit(0)
        if code == 100 and not expected:  # CUDA_ERROR_NO_DEVICE
            return []
        if code:
            raise RuntimeError(f'cuInit failed with CUDA driver status {code}')
        count = C.c_int()
        self.call('cuDeviceGetCount', C.byref(count))
        if count.value != expected:
            raise RuntimeError(f'Expected {expected} usable CUDA devices, found {count.value}')
        uuids = []
        for ordinal in range(count.value):
            device = C.c_int()
            uuid = (C.c_ubyte * 16)()
            ctx = C.c_void_p()
            pointer = C.c_uint64()
            self.call('cuDeviceGet', C.byref(device), ordinal)
            self.call('cuDeviceGetUuid', C.byref(uuid), device)
            self.call('cuDevicePrimaryCtxRetain', C.byref(ctx), device)
            try:
                self.call('cuCtxSetCurrent', ctx)
                self.call('cuMemAlloc_v2', C.byref(pointer), C.c_size_t(4))
                try:
                    self.call('cuMemsetD8_v2', pointer, C.c_ubyte(117), C.c_size_t(4))
                    result = (C.c_ubyte * 4)()
                    self.call('cuMemcpyDtoH_v2', C.byref(result), pointer, C.c_size_t(4))
                    if list(result) != [117] * 4:
                        raise RuntimeError('CUDA device memory readback failed')
                finally:
                    self.call('cuMemFree_v2', pointer)
            finally:
                self.call('cuCtxSetCurrent', C.c_void_p())
                self.call('cuDevicePrimaryCtxRelease', device)
            uuids.append(bytes(uuid).hex())
        return uuids


def memory_evidence():
    try:
        lines = Path('/proc/self/cgroup').read_text().splitlines()
        relative = next(line.split(':', 2)[2] for line in lines if line.startswith('0::'))
        start = Path('/sys/fs/cgroup') / relative.lstrip('/')
    except (OSError, StopIteration):
        return {}
    data = {}
    for directory in (start, *start.parents):
        if not directory.is_relative_to('/sys/fs/cgroup'):
            break
        if (directory / 'memory.max').is_file():
            data[str(directory)] = {name: (directory / name).read_text().strip()
                                    for name in ('memory.max', 'memory.peak', 'memory.events')
                                    if (directory / name).is_file()}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', type=int, required=True)
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--touch-mib', type=int, default=0)
    parser.add_argument('--mpi-check', action='store_true')
    args = parser.parse_args()
    host = os.environ.get('SLURMD_NODENAME') or socket.gethostname()
    rank = int(os.environ['SLURM_PROCID'])
    stamp = time.time()
    evidence = {'host': host, 'rank': rank, 'step': os.environ.get('SLURM_STEP_ID'),
                'batch': os.environ.get('SLURM_JOB_ID'), 'start': stamp,
                'cpus': sorted(os.sched_getaffinity(0)), 'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES')}
    try:
        evidence['uuid'] = GPUOps().exercise(args.cuda)
        if args.mpi_check:
            from mpi4py import MPI

            world = MPI.COMM_WORLD
            expected = int(os.environ['SLURM_STEP_NUM_TASKS'])
            if world.rank != rank or world.size != expected:
                raise RuntimeError(f'MPI communicator mismatch for Slurm rank {rank}')
            if world.allreduce(rank) != expected * (expected - 1) // 2:
                raise RuntimeError('MPI allreduce returned the wrong result')
            evidence['mpi_size'] = world.size
        data = bytearray(args.touch_mib * (1 << 20))
        for page in range(0, len(data), 4096):
            data[page] = 1
        evidence['memory'] = memory_evidence()
        time.sleep(args.seconds)
    except Exception as exc:
        evidence['error'] = str(exc)
        raise
    finally:
        evidence['end'] = time.time()
        Path(f'probe-rank-{rank}.json').write_text(json.dumps(evidence, indent=2) + '\n')
    if rank == 0:
        report_status('done')


if __name__ == '__main__':
    main()
