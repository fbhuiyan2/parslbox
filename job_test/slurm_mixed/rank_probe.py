"""Record Python rank evidence, or measure a LAMMPS rank immediately before exec."""

import ctypes as C
import json
import os
import re
import subprocess
import time
import sys
from pathlib import Path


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


def live_step_evidence(batch, step):
    # Only one rank per node in full-node cases queries the controller.
    output = subprocess.run(['scontrol', '-o', 'show', 'step', batch], check=True,
                            capture_output=True, text=True, timeout=10).stdout
    fields = [dict(re.findall(r'(?:^|\s)([\w]+)=([^\s]+)', line)) for line in output.splitlines()]
    active = [row for row in fields if row.get('State') == 'RUNNING']
    return {'application': next((row for row in active if row.get('StepId') == f'{batch}.{step}'), {}),
            'workers': [row for row in active if row.get('Name') == 'pbx-workers']}


def main():
    case = json.loads(Path('case.json').read_text())
    rank = int(os.environ['SLURM_PROCID'])
    evidence = {'host': os.environ['SLURMD_NODENAME'], 'rank': rank,
                'step': os.environ['SLURM_STEP_ID'], 'batch': os.environ['SLURM_JOB_ID'],
                'cpus': sorted(os.sched_getaffinity(0)), 'cuda_visible': os.getenv('CUDA_VISIBLE_DEVICES')}
    path = Path(f'rank-{rank}.json')
    lammps = case['workload'] == 'lammps'
    try:
        if lammps and len(sys.argv) < 2:
            raise ValueError('Missing the LAMMPS executable')
        evidence['uuid'] = GPUOps().exercise(case['gpus_per_rank'])
        evidence['memory'] = memory_evidence()
        if case.get('inspect_worker_step') and os.environ.get('SLURM_LOCALID') == '0':
            try:
                evidence['live_steps'] = live_step_evidence(evidence['batch'], evidence['step'])
            except (OSError, subprocess.SubprocessError) as exc:
                evidence['live_step_error'] = str(exc)
        evidence['start'] = time.time()
        if lammps:
            # Keep the Slurm task PID, environment and any inherited PMI descriptors.
            path.write_text(json.dumps(evidence) + '\n')
            os.execvp(sys.argv[1], sys.argv[1:])
        else:
            time.sleep(case['hold_seconds'])
            evidence['end'] = time.time()
    except Exception as exc:
        evidence['error'] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(evidence) + '\n')
    if rank == 0:
        from parslbox.apps.utils import report_status

        report_status('done')


if __name__ == '__main__':
    main()
