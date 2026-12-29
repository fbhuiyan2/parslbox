import asyncio
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from parslbox.api import ParslBox
from parslbox.apps.app_registry import get_app_instance
from parslbox.commands.helpers import local_launch, local_run
from parslbox.database import database
from parslbox.system_configs.local import LocalSystemConfig
from parslbox.system_configs.local_provider import WorkstationProvider
from parslbox.utils import local_hardware as hw


@pytest.fixture
def setup_local(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(hw, "detect_local_hardware", lambda: hw.LocalHardware("linux", 8, ()))
    config_path = tmp_path / "config.yaml"
    config_path.write_text("python:\n  local:\n    launcher: direct\n")
    return ParslBox(db_path=tmp_path / "jobs.db", config_path=config_path)


def add(pbx, app="python", ngpus=0, nocc=1.0, nodes=1, ranks=1):
    path = pbx.db_path.parent / f"job-{len(pbx.list_jobs()) + 1}"
    path.mkdir()
    return database.add_job(pbx.db_path, str(path), app, nodes, ngpus, nocc,
                            tag="test", in_file="job.in", mpi_opts="--mca example yes", ranks_per_node=ranks)


def test_api_uses_explicit_config_and_database(setup_local, monkeypatch):
    seen = {}
    monkeypatch.setattr(local_run, "run_in_subprocess", lambda **kwargs: seen.update(kwargs) or {"ok": True})
    assert setup_local.run("local", apps=["python"], dynamic=False) == {"ok": True}
    assert seen["db_path"] == setup_local.db_path
    assert seen["config_path"] == setup_local.config_path
    assert seen["walltime_seconds"] is None and not seen["options"]["dynamic"]
    with pytest.raises(NotImplementedError):
        setup_local.run("aurora-tile")


def test_no_local_run_in_remote_projects(setup_local):
    for marker in (".pbxlocal.yaml", ".pbxremote.yaml"):
        path = setup_local.db_path.parent / marker
        path.touch()
        with pytest.raises(local_run.LocalRunError, match="ordinary workstation database"):
            local_run.WorkstationRun(setup_local.db_path, setup_local.config_path)
        path.unlink()


def test_local_runner_lock_and_unique_ids(setup_local):
    a = local_run.WorkstationRun(setup_local.db_path, setup_local.config_path)
    b = local_run.WorkstationRun(setup_local.db_path.with_name("second.db"), setup_local.config_path)
    assert a.owner != b.owner and a.run_dir != b.run_dir
    sigint = signal.getsignal(signal.SIGINT)
    with a._own_workstation():
        with pytest.raises(local_run.LocalRunError, match="Another local"):
            with b._own_workstation():
                pytest.fail("second runner acquired lock")
    assert signal.getsignal(signal.SIGINT) is sigint
    with b._own_workstation():
        pass


def test_local_cleanup_stops_worker_before_owner_scoped_reconcile(setup_local, monkeypatch):
    from parslbox.commands import run as run_cmd
    from parslbox.database.status_buffer import StatusBuffer

    pbx = setup_local
    a, b, other, restart = [add(pbx) for _ in range(4)]
    database.update_jobs(pbx.db_path, [other], sched_job_id="pbs.owner", status="Running")
    database.update_jobs(pbx.db_path, [restart], status="Restart")
    run = local_run.WorkstationRun(pbx.db_path, pbx.config_path)
    events = []

    def engine(**kwargs):
        assert kwargs["walltime_seconds"] is None
        run.provider = SimpleNamespace(stop=lambda: events.append("workers stopped"))
        run.dfk = SimpleNamespace(cleanup=lambda: events.append("parsl cleaned"))
        run.status_buffer = StatusBuffer(pbx.db_path)
        database.claim_jobs(pbx.db_path, [a, b], [restart], run.owner)
        run.status_buffer.add_status_update(a, status="Running")
        signal.raise_signal(signal.SIGTERM)
        run.checkpoint()

    monkeypatch.setattr(run_cmd, "_run_engine", engine)
    result = run.execute()
    assert result["interrupted"] and result["signal"] == signal.SIGTERM
    assert result["statuses"] == {"Killed": 1}
    assert events == ["workers stopped", "parsl cleaned"]
    assert [pbx.get_job(j)["status"] for j in (a, b, other, restart)] == ["Killed", "Ready", "Running", "Restart"]


def test_local_deadline_does_not_need_batch_grace(setup_local):
    runner = local_run.WorkstationRun(setup_local.db_path, setup_local.config_path, walltime_seconds=1)
    runner.deadline = time.time() - 1
    with pytest.raises(local_run.LocalRunStopped, match="walltime"):
        runner.checkpoint()


def test_workstation_worker_group_is_reaped(tmp_path):
    from parsl.launchers import SimpleLauncher

    provider = WorkstationProvider(launcher=SimpleLauncher())
    provider.script_dir = str(tmp_path)
    jid = provider.submit("sleep 60", 1)
    proc = provider.resources[jid]["process"]
    try:
        assert os.getpgid(proc.pid) == proc.pid
        assert provider.status([jid])[0].state.name == "RUNNING"
    finally:
        provider.stop()
    assert proc.poll() is not None
    assert provider.submit("sleep 60", 1) is None
    assert provider.status([jid])[0].state.name == "CANCELLED"


def test_local_preview_matches_direct_assignment_without_changing_db(setup_local):
    jid = add(setup_local, nocc=0.25, ranks=8)
    job = setup_local.get_job(jid)
    profile = LocalSystemConfig()
    app = get_app_instance("python")
    assignment = profile.create_resource_manager().assign_resources(job)
    launch = local_launch.LocalLaunch(profile)
    commands = launch.prepare(app, {"launcher": "direct"}, job, assignment, {})
    assert commands["PBX_CORES_PER_NODE"] == "2" and commands["PBX_RANKS_PER_NODE"] == "1"
    assert commands["PBX_LOCAL_GPU_ENV"]["CUDA_VISIBLE_DEVICES"] == ""
    row, = setup_local.command_lines("local", [jid])["jobs"]
    assert row["error"] is None
    assert row["command"].splitlines()[-1] == "python job.in"
    assert setup_local.get_job(jid) == job


def test_local_preview_mpi_preflight_and_orca_internal_launch(setup_local):
    pbx = setup_local
    pbx.config_path.write_text("python:\n  local:\n    launcher: mpirun\norca:\n  local:\n    launcher: mpirun\n")
    py, orca = add(pbx, ranks=3), add(pbx, "orca", ranks=3, nocc=0.5)
    py_row, orca_row = pbx.command_lines("local", [py, orca])["jobs"]
    assert "mpirun --host localhost --bind-to none --oversubscribe -n 3 --mca example yes python" in py_row["command"]
    assert "mpirun" not in orca_row["command"] and "slots=4" in orca_row["command"]
    profile = LocalSystemConfig()
    job = pbx.get_job(py)
    commands = local_launch.LocalLaunch(profile).prepare(get_app_instance("python"), {"launcher": "mpirun"},
        job, profile.create_resource_manager().assign_resources(job), {})
    assert "command -v mpirun" in commands["PBX_LOCAL_PREFLIGHT"]


def test_local_cuda_uuid_and_rank_masks(setup_local, monkeypatch):
    devices = tuple(hw.GPUDevice(f"{i:032x}", f"GPU{i}") for i in (2, 1))
    gpu = hw.GPUProbe("cuda", "available", devices)
    monkeypatch.setattr(hw, "detect_local_hardware", lambda: hw.LocalHardware("wsl", 8, (gpu,)))

    def mask_probe(backend, env=None):
        assert backend == "cuda"
        ids = set(env["CUDA_VISIBLE_DEVICES"].split(","))
        return hw.GPUProbe(backend, "available", tuple(d for d in devices
            if f"GPU-{local_launch.UUID(d.identity)}" in ids))

    monkeypatch.setattr(hw, "_probe_gpu", mask_probe)
    job = setup_local.get_job(add(setup_local, ngpus=2, ranks=2))
    profile = LocalSystemConfig()
    assignment = profile.create_resource_manager().assign_resources(job)
    launch = local_launch.LocalLaunch(profile)
    app = get_app_instance("python")
    direct = launch.prepare(app, {}, job, assignment, {})
    assert direct["PBX_LOCAL_GPU_ENV"]["CUDA_VISIBLE_DEVICES"].count(",") == 1
    assert not direct.get("PBX_MPI_PREFIX")
    mpi = launch.prepare(app, {"launcher": "mpirun"}, job, assignment,
        {"local": {"mpi": {"use_gpu_wrapper": True}}})
    assert '${OMPI_COMM_WORLD_LOCAL_RANK:-}' in mpi["PBX_LOCAL_MPI_OPTS"]
    assert mpi["PBX_LOCAL_GPUS_PER_RANK"] == 1


def test_mcp_runs_against_captured_server_binding(setup_local, monkeypatch):
    from parslbox.mcp import mcp_server
    from parslbox.mcp.schemas import RunLocalSchema

    monkeypatch.setattr(mcp_server, "pbx", setup_local)
    monkeypatch.setattr(setup_local, "run", lambda **kwargs: {
        "run_id": "local_id", "run_dir": kwargs["run_dir"], "statuses": {"Done": 3},
        "interrupted": False,
    })
    out = asyncio.run(mcp_server.run_local(RunLocalSchema(run_dir=setup_local.db_path.parent)))
    assert str(setup_local.db_path) in out and "Done: 3" in out


@pytest.mark.parametrize("dynamic", [True, False])
def test_local_parsl_dispatches_dependency_chain(setup_local, dynamic):
    pbx = setup_local
    pbx.config_path.write_text(f"python:\n  local:\n    executable_path: {sys.executable!r}\n")
    parent, child = add(pbx, nocc=0.5), add(pbx, nocc=0.5)
    database.update_jobs(pbx.db_path, [child], parents=[parent])
    jobs = pbx.get_jobs_by_ids([parent, child])
    tail = "\nfrom parslbox.apps.utils import report_status\nreport_status('done')\n"
    Path(jobs[0]["path"], "job.in").write_text("print('parent executed')" + tail)
    Path(jobs[1]["path"], "job.in").write_text("print('child executed')" + tail)
    run_dir = pbx.db_path.parent / "run with spaces"
    # Isolate Parsl state and use fixed hardware. This runs only the two
    # disposable Python fixtures, not the workstation acceptance jobs.
    code = """
import sys
from parslbox.commands.helpers.local_run import WorkstationRun
from parslbox.utils import local_hardware as hw
hw.detect_local_hardware = lambda: hw.LocalHardware('linux', 2, ())
result = WorkstationRun(*sys.argv[1:4], walltime_seconds=35).execute(dynamic=(sys.argv[4] == 'True'))
assert result['statuses'] == {'Done': 2}, result
"""
    proc = subprocess.run([sys.executable, "-c", code, str(pbx.db_path), str(pbx.config_path),
                           str(run_dir), str(dynamic)], text=True, capture_output=True, timeout=50,
                          env={**os.environ, "HOME": str(pbx.db_path.parent)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert all(j["status"] == "Done" for j in pbx.get_jobs_by_ids([parent, child]))
    assert "child executed" in Path(jobs[1]["path"], f"pbx_job_{child}.out").read_text()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_local_foreground_signal_reaps_app_and_releases_lock(setup_local, sig):
    import psutil

    pbx = setup_local
    pbx.config_path.write_text(f"python:\n  local:\n    executable_path: {sys.executable!r}\n")
    running, queued, unrelated = (add(pbx) for _ in range(3))
    database.update_jobs(pbx.db_path, [unrelated], status="Running", sched_job_id="other-owner")
    job_path = Path(pbx.get_job(running)["path"])
    ready = job_path / "started"
    (job_path / "job.in").write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "Path('pids').write_text(f'{os.getpid()} {child.pid}')\n"
        "Path('started').touch()\n"
        "time.sleep(60)\n"
    )
    home = pbx.db_path.parent
    run_dir = home / "signal-run"
    code = """
import sys
from parslbox.main import app
from parslbox.utils import local_hardware as hw
hw.detect_local_hardware = lambda: hw.LocalHardware('linux', 2, ())
app()
"""
    env = {**os.environ, "HOME": str(home), "PBX_DB_PATH": str(pbx.db_path),
           "PBX_CONFIG_PATH": str(pbx.config_path), "PBX_RUN_DELAY": "0"}
    args = [sys.executable, "-c", code, "run", "--config", "local", "--run-dir", str(run_dir)]
    proc = subprocess.Popen(args, env=env, start_new_session=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tracked = []
    try:
        deadline = time.monotonic() + 35
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "Local task did not start before signal test timeout"
        tracked = psutil.Process(proc.pid).children(recursive=True)
        app_pids = {int(pid) for pid in (job_path / "pids").read_text().split()}
        assert app_pids <= {child.pid for child in tracked}
        if sig == signal.SIGINT:
            # Terminal Ctrl-C signals the entire foreground group, not just PBX.
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 128 + sig, out + err
        assert "KeyboardInterrupt" not in err
        for child in tracked:
            try:
                assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE, child.pid
            except psutil.NoSuchProcess:
                pass
        jobs = pbx.get_jobs_by_ids([running, queued, unrelated])
        assert [j["status"] for j in jobs] == ["Killed", "Ready", "Running"]
        assert jobs[2]["sched_job_id"] == "other-owner"
        with local_run.WorkstationRun(pbx.db_path, pbx.config_path)._own_workstation():
            pass
    finally:
        if proc.poll() is None:
            tracked.extend(psutil.Process(proc.pid).children(recursive=True))
            for child in reversed(tracked):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            proc.kill()
            proc.communicate(timeout=5)
