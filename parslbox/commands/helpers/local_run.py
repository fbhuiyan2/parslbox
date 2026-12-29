"""Workstation-only run ownership, cancellation and process lifecycle."""

from contextlib import contextmanager, redirect_stdout
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

from parslbox.commands.helpers.run_cmd_helpers import get_default_run_dir
from parslbox.database import database
from parslbox.local.project import PROJECT_FILE, REMOTE_PROJECT_FILE


class LocalRunError(ValueError):
    pass


class LocalRunStopped(BaseException):
    """Unwind dispatch without turning interruption into a job failure."""


class WorkstationRun:
    def __init__(self, db_path, config_path, run_dir=None, walltime_seconds=None, respawn=None):
        if respawn is not None:
            raise LocalRunError("--respawn is only for HPC scheduler runs, not local.")
        if walltime_seconds is not None and walltime_seconds <= 0:
            raise LocalRunError("Local --walltime-seconds must be positive when supplied.")
        self.db_path = Path(db_path).resolve()
        self.config_path = Path(config_path).resolve()
        directories = {Path(db_path).absolute().parent, self.db_path.parent}
        markers = (directory / name for directory in directories for name in (PROJECT_FILE, REMOTE_PROJECT_FILE))
        if any(marker.exists() or marker.is_symlink() for marker in markers):
            raise LocalRunError("Local execution needs an ordinary workstation database, not a remote-project database.")
        self.owner = f"local_{uuid4().hex}"
        default_dir = get_default_run_dir()
        self.run_dir = Path(run_dir or default_dir.with_name(f"{default_dir.name}_{self.owner}")).resolve()
        self.walltime_seconds = walltime_seconds
        self.deadline = None
        self.reason = None
        self.received_signal = None
        self.status_buffer = None
        self.dfk = None
        self.provider = None

    def checkpoint(self):
        if self.reason is None and self.deadline is not None and time.time() >= self.deadline:
            self.reason = "walltime"
        if self.reason is not None:
            raise LocalRunStopped(self.reason)

    def _signal(self, signum, frame):
        # No DB, Parsl or subprocess operations inside a signal handler.
        self.received_signal = signum
        self.reason = f"signal {signal.Signals(signum).name}"

    @contextmanager
    def _own_workstation(self):
        import fcntl

        # All databases share this lock on the current host. Never unlink a
        # flock file: another runner could then lock a different inode.
        lock_path = Path.home() / ".parslbox" / f"workstation-{socket.gethostname().encode().hex()}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise LocalRunError("Another local ParslBox run is using this workstation.") from exc
            prior = {}
            try:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    prior[sig] = signal.signal(sig, self._signal)
                yield
            finally:
                for sig, handler in prior.items():
                    signal.signal(sig, handler)

    def _cleanup(self, reconcile):
        try:
            if self.provider is not None:
                self.provider.stop()
            if self.status_buffer is not None:
                self.status_buffer.flush_all()
                if reconcile:
                    counts = database.reconcile_workstation_run(self.db_path, self.owner)
                    logging.getLogger(__name__).info("Local shutdown (%s): %s", self.reason or "error", counts)
        finally:
            if self.dfk is not None:
                self.dfk.cleanup()

    def execute(self, **options):
        from parslbox.commands.run import _run_engine
        from parslbox.system_configs.local import LOCAL_PROFILE

        interrupted = False
        with self._own_workstation():
            complete = False
            try:
                _run_engine(config_name=LOCAL_PROFILE, run_dir=self.run_dir, local_run=self,
                            walltime_seconds=self.walltime_seconds, **options)
                self.checkpoint()
                complete = True
            except LocalRunStopped:
                interrupted = True
            finally:
                self._cleanup(reconcile=not complete)
        rows = database.get_jobs_by_sched_id(self.db_path, self.owner)
        counts = {}
        for row in rows:
            status = row["status"]
            counts[status] = counts.get(status, 0) + 1
        return {"run_id": self.owner, "run_dir": str(self.run_dir), "statuses": counts,
                "interrupted": interrupted, "reason": self.reason,
                "signal": self.received_signal}


def run_in_subprocess(**payload):
    """Give Python/MCP calls isolated Parsl globals, logs and signal ownership."""
    # A private lifetime pipe also covers abrupt API/MCP host exit. The child
    # observes EOF and shuts down, rather than continuing after losing its owner.
    read_fd, write_fd = os.pipe()
    try:
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", __name__, str(read_fd)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                start_new_session=True, pass_fds=(read_fd,),
            )
        finally:
            os.close(read_fd)
        try:
            output, error = proc.communicate(json.dumps(payload, default=str))
        except BaseException:
            # Close the lifetime pipe rather than signaling before the child
            # has installed its handlers.
            os.close(write_fd)
            write_fd = None
            proc.communicate()
            raise
    finally:
        if write_fd is not None:
            os.close(write_fd)
    if proc.returncode:
        raise LocalRunError(error.strip() or f"Local runner exited with status {proc.returncode}.")
    return json.loads(output)


def _main():
    from click.exceptions import Exit

    payload = json.load(sys.stdin)
    options = payload.pop("options")
    try:
        run = WorkstationRun(**payload)
        if len(sys.argv) > 1:
            def watch_parent(fd):
                with os.fdopen(fd, "rb") as pipe:
                    pipe.read()
                if run.reason is None:
                    run.reason = "API/MCP host exited"

            threading.Thread(target=watch_parent, args=(int(sys.argv[1]),), daemon=True).start()
        # Keep the protocol stdout clean without buffering the run's log in the
        # caller. Full diagnostics are written to log.pbx by the engine.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
            result = run.execute(**options)
    except Exit as exc:
        print(f"Local runner exited with status {exc.exit_code}. See {run.run_dir / 'log.pbx'}.", file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
