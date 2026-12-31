"""Probe app with no-GPU compute hooks before and after each test step."""

import json
import os
import sys

from parslbox.apps.python import PythonApp


class SlurmProbe(PythonApp):
    RUN_HOOKS_ON_COMPUTE = True

    @staticmethod
    def _write(job_path, phase):
        # The probe lives in the job directory used by the hook runner.
        sys.path.insert(0, str(job_path))
        try:
            from probe import GPUOps

            devices = GPUOps().exercise(0)
        finally:
            sys.path.pop(0)
        data = {
            'host': os.environ['SLURMD_NODENAME'], 'step': os.environ['SLURM_STEP_ID'],
            'cpus': sorted(os.sched_getaffinity(0)), 'cuda_devices': devices,
        }
        (job_path / f'hook-{phase}.json').write_text(json.dumps(data, indent=2) + '\n')

    def preprocess(self, job_id, job_path, db_path, app_config, config_name):
        self._write(job_path, 'pre')

    def postprocess(self, job_id, job_path, db_path):
        self._write(job_path, 'post')
