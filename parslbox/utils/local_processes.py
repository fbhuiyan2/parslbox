"""Process groups for workstation workers and subprocess hooks (not HPC)."""

import os
import signal
import subprocess
import time

import psutil


def stop_process_group(proc: subprocess.Popen) -> None:
    """Stop the owned group, including ordinary grandchildren and MPI ranks.

    Snapshot descendants before signaling, so a child that started a separate
    group can also be stopped after reparenting. Jobs must not daemonize and
    detach from their ancestry before shutdown.
    """
    descendants = []
    if proc.returncode is None:
        try:
            descendants = psutil.Process(proc.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            pass

    def send(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        for child in descendants:
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass

    send(signal.SIGTERM)
    # Don't just wait for the group leader: it can exit before a child that
    # ignores TERM. Leave a short grace window for MPI and normal teardown.
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            if not any(child.is_running() for child in descendants):
                break
        proc.poll()
        time.sleep(0.05)
    send(signal.SIGKILL)
    proc.wait(timeout=5)
    for child in descendants:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                child.wait(timeout=5)
        except psutil.NoSuchProcess:
            pass
