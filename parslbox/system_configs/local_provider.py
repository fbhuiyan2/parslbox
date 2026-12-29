"""Parsl's local provider with a directly owned, reapable worker process group."""

import os
import shlex
import subprocess
import threading
from pathlib import Path

from parsl.jobs.states import JobState, JobStatus
from parsl.providers import LocalProvider
from parsl.providers.errors import SubmitException

from parslbox.utils.local_processes import stop_process_group


class WorkstationProvider(LocalProvider):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock = threading.Lock()
        self._stopped = False

    def submit(self, command, tasks_per_node, job_name="parsl.localprovider"):
        with self._lock:
            if self._stopped:
                return None
            script = Path(self.script_dir).resolve() / f"{job_name}.sh"
            launch = self.launcher(command, tasks_per_node, self.nodes_per_block)
            script.write_text(f"{self.worker_init}\nexport JOBNAME={shlex.quote(job_name)}\nexec {launch}\n")
            try:
                with open(f"{script}.out", "w") as stdout, open(f"{script}.err", "w") as stderr:
                    proc = subprocess.Popen(
                        ["/bin/bash", str(script)], start_new_session=True,
                        stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    )
            except OSError as exc:
                raise SubmitException(job_name, str(exc)) from exc
            job_id = str(proc.pid)
            self.resources[job_id] = {"process": proc, "script_path": str(script), "cancelled": False}
            return job_id

    def status(self, job_ids):
        with self._lock:
            statuses = []
            for job_id in job_ids:
                resource = self.resources[job_id]
                rc = resource["process"].poll()
                if resource["cancelled"]:
                    state = JobState.CANCELLED
                elif rc is None:
                    state = JobState.RUNNING
                else:
                    state = JobState.COMPLETED if rc == 0 else JobState.FAILED
                script = resource["script_path"]
                statuses.append(JobStatus(state, exit_code=rc, stdout_path=f"{script}.out",
                                          stderr_path=f"{script}.err"))
            return statuses

    def _cancel(self, job_ids):
        for job_id in job_ids:
            resource = self.resources[job_id]
            if not resource["cancelled"]:
                stop_process_group(resource["process"])
                resource["cancelled"] = True
        return [True] * len(job_ids)

    def cancel(self, job_ids):
        with self._lock:
            return self._cancel(job_ids)

    def stop(self):
        """Stop all groups and prevent any further worker starts during cleanup."""
        with self._lock:
            self._stopped = True
            self._cancel(list(self.resources))
