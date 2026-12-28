"""CLI for `pbx remote`, plus the path translation `pbx add` inherits."""

import os
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from parslbox.commands.local import app as local_app
from parslbox.database import database
from parslbox.local.project import LOCAL_DB_NAME, PROJECT_FILE, REMOTE_PROJECT_FILE, init_project
from parslbox.main import app as pbx_app

REMOTE = "/lus/flare/projects/CSTEELML/fbhuiyan/proj1"
WIDE = {"COLUMNS": "400"}

runner = CliRunner()


@pytest.fixture
def project_dir(tmp_path, monkeypatch):
    init_project(tmp_path, remote_root=REMOTE)
    monkeypatch.setenv("PBX_DB_PATH", str(tmp_path / LOCAL_DB_NAME))
    monkeypatch.chdir(tmp_path)
    return tmp_path


# -------------------------------------------------------------------- init

def test_init_creates_a_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(local_app, ["init", "--remote-root", REMOTE], env=WIDE)
    assert result.exit_code == 0, result.output
    assert (tmp_path / LOCAL_DB_NAME).is_file()
    assert (tmp_path / PROJECT_FILE).is_file()


def test_init_prints_the_export_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(local_app, ["init", "--remote-root", REMOTE], env=WIDE)
    assert f'export PBX_DB_PATH="{tmp_path / LOCAL_DB_NAME}"' in result.output


def test_init_on_an_existing_project_resumes_it(project_dir):
    result = runner.invoke(local_app, ["init"], env=WIDE)
    assert result.exit_code == 0
    assert "already exists" in result.output
    assert "export PBX_DB_PATH" in result.output


def test_init_refuses_a_populated_orphan_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / LOCAL_DB_NAME
    database.initialize_database(db_path)
    database.add_job(db_path=db_path, path="/lus/x/a", app="python", num_nodes=1,
                     ngpus=0, node_occupancy=1.0, tag=None, status="Ready")
    result = runner.invoke(local_app, ["init", "--remote-root", REMOTE], env=WIDE)
    assert result.exit_code == 1
    assert "1 job" in result.output
    assert not (tmp_path / PROJECT_FILE).exists()


def test_init_refuses_before_prompting(tmp_path, monkeypatch):
    """A populated database must not be asked for a remote root first."""
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / LOCAL_DB_NAME
    database.initialize_database(db_path)
    database.add_job(db_path=db_path, path="/lus/x/a", app="python", num_nodes=1,
                     ngpus=0, node_occupancy=1.0, tag=None, status="Ready")
    result = runner.invoke(local_app, ["init"], input="\n", env=WIDE)
    assert result.exit_code == 1
    assert "Remote project root" not in result.output


def test_init_errors_on_a_yaml_without_a_database(project_dir):
    (project_dir / LOCAL_DB_NAME).unlink()
    result = runner.invoke(local_app, ["init"], env=WIDE)
    assert result.exit_code == 1
    assert PROJECT_FILE in result.output


def test_init_asks_before_nesting(project_dir):
    inner = project_dir / "inner"
    inner.mkdir()
    os.chdir(inner)
    result = runner.invoke(local_app, ["init", "--remote-root", REMOTE + "/inner"],
                           input="n\n", env=WIDE)
    assert "already exists at" in result.output
    assert not (inner / PROJECT_FILE).exists()


def test_nested_ok_skips_the_prompt(project_dir):
    inner = project_dir / "inner"
    inner.mkdir()
    os.chdir(inner)
    result = runner.invoke(
        local_app, ["init", "--remote-root", REMOTE + "/inner", "--nested-ok"],
        env=WIDE)
    assert result.exit_code == 0, result.output
    assert (inner / PROJECT_FILE).is_file()


def test_init_mentions_an_ordinary_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database.initialize_database(tmp_path / "job_database_pbx.db")
    result = runner.invoke(local_app, ["init", "--remote-root", REMOTE], env=WIDE)
    assert "job_database_pbx.db" in result.output
    assert result.exit_code == 0


# ------------------------------------------------------------------ status

def test_status_reports_the_project(project_dir):
    result = runner.invoke(local_app, ["status", "--local-only"], env=WIDE)
    assert result.exit_code == 0
    assert REMOTE in result.output
    assert "0 jobs" in result.output
    assert "never" in result.output


def test_status_outside_a_project_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PBX_DB_PATH", str(tmp_path / "job_database_pbx.db"))
    result = runner.invoke(local_app, ["status", "--local-only"], env=WIDE)
    assert result.exit_code == 0
    assert "Not a local project" in result.output


def test_status_runs_from_any_directory(project_dir, tmp_path):
    """status is environment-relative, not directory-relative."""
    elsewhere = tmp_path.parent / "elsewhere_for_status"
    elsewhere.mkdir(exist_ok=True)
    os.chdir(elsewhere)
    result = runner.invoke(local_app, ["status", "--local-only"], env=WIDE)
    assert result.exit_code == 0
    assert str(project_dir) in result.output


def test_status_flags_a_directory_shaped_db_path(project_dir, monkeypatch):
    monkeypatch.setenv("PBX_DB_PATH", str(project_dir))
    result = runner.invoke(local_app, ["status", "--local-only"], env=WIDE)
    assert result.exit_code == 1
    assert LOCAL_DB_NAME in result.output


def test_status_without_an_endpoint_says_so(project_dir):
    result = runner.invoke(local_app, ["status"], env=WIDE)
    assert result.exit_code == 0
    assert "not configured" in result.output


# --------------------------------------------------- push / pull refusals

def test_push_outside_a_project_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("PBX_DB_PATH", str(tmp_path / "job_database_pbx.db"))
    result = runner.invoke(local_app, ["push"], env=WIDE)
    assert result.exit_code == 1
    assert "Not a local project" in result.output


def test_pull_outside_a_project_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("PBX_DB_PATH", str(tmp_path / "job_database_pbx.db"))
    result = runner.invoke(local_app, ["pull"], env=WIDE)
    assert result.exit_code == 1
    assert "Not a local project" in result.output


def test_push_without_an_endpoint_fails_clearly(project_dir):
    result = runner.invoke(local_app, ["push"], env=WIDE)
    assert result.exit_code == 1
    assert "endpoint" in result.output.lower()


# ------------------------------------------------- job directory reporting

def test_job_dirs_reports_the_ratio(project_dir):
    """The headline that catches a forgotten status flip."""
    from parslbox.database import database
    from parslbox.local.project import load_project
    from parslbox.local import sync

    project = load_project(project_dir)
    (project_dir / "run_a").mkdir()
    (project_dir / "run_b").mkdir()
    for name, status in (("run_a", "Ready"), ("run_b", "Done"), ("run_c", "Done")):
        database.add_job(db_path=project.db_path,
                         path=f"{project.remote_root}/{name}", app="python",
                         num_nodes=1, ngpus=0, node_occupancy=1.0, tag=None,
                         status=status)
    found = sync.job_dirs(project)
    assert found["total"] == 3
    assert found["matched"] == 1
    assert found["statuses"] == ["Ready", "Restart"]
    assert found["present"] == [str(project_dir / "run_a")]


def test_dir_report_prints_the_ratio(capsys):
    from parslbox.commands.local import render_dir_report
    render_dir_report({"present": ["/a"], "missing": ["/b"], "outside": [],
                       "statuses": ["Ready", "Restart"], "total": 400,
                       "matched": 12})
    out = capsys.readouterr().out
    assert "12 of 400" in out
    assert "Ready/Restart" in out
    assert "1 to send" in out
    assert "missing on this machine" in out


def test_dir_report_names_the_fix_when_nothing_matches(capsys):
    from parslbox.commands.local import render_dir_report
    render_dir_report({"present": [], "missing": [], "outside": [],
                       "statuses": ["Ready", "Restart"], "total": 400,
                       "matched": 0})
    out = capsys.readouterr().out
    assert "Nothing matched" in out
    assert "--status Restart" in out


def test_dir_report_truncates_long_lists(capsys):
    from parslbox.commands.local import render_dir_report
    render_dir_report({"present": [], "missing": [f"/m{i}" for i in range(25)],
                       "outside": [], "statuses": ["Ready"], "total": 25,
                       "matched": 25}, limit=10)
    out = capsys.readouterr().out
    assert "and 15 more" in out


# ----------------------------------------------------- push flags reach sync
#
# Nothing asserted that the flags on `pbx remote push` actually arrive at
# sync.push. Every one of them changes what happens on the network, and three
# of them (--sync-level, --no-wait, --force) have no visible effect in the
# output, so a dropped flag would go unnoticed.

@pytest.fixture
def captured_push(monkeypatch):
    calls = {}

    def fake_push(**kwargs):
        calls.update(kwargs)
        return {"bytes": 100, "remote_db_path": "/r/db",
                "fingerprint": {"count": 0}}

    from parslbox.commands import local as local_cmd
    monkeypatch.setattr(local_cmd.sync_mod, "push", fake_push)
    return calls


def test_push_defaults_are_what_the_shared_layer_expects(project_dir, captured_push):
    result = runner.invoke(local_app, ["push"], env=WIDE)
    assert result.exit_code == 0
    assert captured_push["force"] is False
    assert captured_push["dirs"] is None
    assert captured_push["wait_for_dirs"] is True
    assert captured_push["sync_level"] == "checksum"


def test_every_push_flag_arrives(project_dir, captured_push):
    result = runner.invoke(
        local_app, ["push", "--force", "--no-wait", "--sync-level", "mtime"],
        env=WIDE)
    assert result.exit_code == 0
    assert captured_push["force"] is True
    assert captured_push["wait_for_dirs"] is False
    assert captured_push["sync_level"] == "mtime"


def test_with_dirs_sends_the_matching_directories(project_dir, captured_push):
    (project_dir / "run_a").mkdir()
    database.add_job(db_path=project_dir / LOCAL_DB_NAME,
                     path=f"{REMOTE}/run_a", app="python", num_nodes=1, ngpus=0,
                     node_occupancy=1.0, tag="t1", status="Ready")
    result = runner.invoke(local_app, ["push", "--with-dirs"], env=WIDE)
    assert result.exit_code == 0
    assert captured_push["dirs"] == [str(project_dir / "run_a")]


def test_a_bad_sync_level_is_refused_before_anything_else(project_dir):
    # Unmocked on purpose. This project has no endpoint and no directories to
    # send, and the complaint must still be about the sync level -- it is a
    # pure string check, so it should not queue behind a network prerequisite.
    result = runner.invoke(local_app, ["push", "--sync-level", "bogus"], env=WIDE)
    assert result.exit_code != 0
    assert "bogus" in result.output
    assert "checksum" in result.output


def test_a_detected_collection_root_is_reported(project_dir, monkeypatch):
    def fake_push(**kwargs):
        kwargs["progress"]("collection is rooted at /lus/flare/projects — saved")
        return {"bytes": 1, "remote_db_path": "/r/db", "fingerprint": {"count": 0},
                "transfer_remote_root": "/lus/flare/projects",
                "transfer_remote_root_detected": True}
    from parslbox.commands import local as local_cmd
    monkeypatch.setattr(local_cmd.sync_mod, "push", fake_push)

    result = runner.invoke(local_app, ["push"], env=WIDE)
    assert result.exit_code == 0
    assert "/lus/flare/projects" in result.output


def test_status_shows_the_collection_root(project_dir, monkeypatch):
    from parslbox.local.project import load_project, save_project
    proj = load_project(project_dir)
    proj.transfer_remote = "dst-uuid"
    proj.transfer_remote_root = "/lus/flare/projects"
    save_project(proj)

    result = runner.invoke(local_app, ["status", "--local-only"], env=WIDE)
    assert result.exit_code == 0
    assert "/lus/flare/projects" in result.output


# ------------------------------------------- the guard on the submission path

def test_qsub_renders_the_refusal_as_an_error(tmp_path, monkeypatch):
    """A SyncConflict from the push is a refusal, not an 'Unexpected error'."""
    from parslbox.commands.qsub import app as qsub_app
    from parslbox.local import compute, sync
    from parslbox.utils import path_utils

    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    local_root.mkdir()
    remote_root.mkdir()
    project = init_project(local_root, remote_root=str(remote_root),
                           compute_endpoint="stand-in")["project"]
    monkeypatch.setattr(compute.ComputeClient, "run",
                        lambda self, fn, *a, **kw: fn(*a))
    monkeypatch.setattr(path_utils, "DB_FILE", project.db_path)

    def add_row(db_path, path):
        return database.add_job(db_path=db_path, path=path, app="python",
                                num_nodes=1, ngpus=0, node_occupancy=1.0,
                                tag=None, status="Ready")

    add_row(project.db_path, f"{project.remote_root}/a")
    sync.push(db_path=project.db_path)
    add_row(project.remote_db_path, f"{project.remote_root}/ran_over_there")

    result = runner.invoke(qsub_app, [
        "-c", "aurora-gpu", "-N", "t", "-q", "debug", "--select", "1", "-T", "30",
    ], env=WIDE)
    assert result.exit_code == 1
    assert "Unexpected error" not in result.output
    assert "has changed since the last sync" in result.output
    assert "pbx remote pull" in result.output


@pytest.fixture
def top_cli(tmp_path, monkeypatch):
    from parslbox.utils import path_utils

    source = tmp_path / "source"
    source.mkdir()
    project = init_project(source, remote_root=str(tmp_path / "hpc"),
                           compute_endpoint="mock-endpoint")["project"]
    config = tmp_path / "config.yaml"
    config.write_text("{}\n")
    monkeypatch.setattr(path_utils, "PBX_CONFIG_FILE", config)

    def select(db):
        monkeypatch.setenv("PBX_DB_PATH", str(db))
        monkeypatch.setattr(path_utils, "DB_FILE", db)
        monkeypatch.chdir(db.parent)

    select(project.db_path)
    return project, select


def _submit_args(command):
    system = "aurora-gpu" if command == "qsub" else "perlmutter-cpu"
    return [command, "-c", system, "-N", "test", "-q", "debug", "--select", "1", "-T", "30"]


def _set_marker(path, values):
    path.write_text(yaml.safe_dump(values))


def test_remote_is_the_only_cli_command_name():
    help_result = runner.invoke(pbx_app, ["--help"], env=WIDE)
    assert help_result.exit_code == 0
    assert "remote" in help_result.output
    result = runner.invoke(pbx_app, ["local", "--help"], env=WIDE)
    assert result.exit_code == 2
    assert "No such command" in result.output


@pytest.mark.parametrize("scheduler", ["qsub", "sbatch"])
def test_old_submission_flag_is_rejected(top_cli, scheduler):
    result = runner.invoke(pbx_app, _submit_args(scheduler) + ["--no-local"], env=WIDE)
    assert result.exit_code == 2
    assert "No such option" in result.output


@pytest.mark.parametrize("args", [["remote", sub] for sub in ("init", "status", "push", "pull")]
                         + [_submit_args(scheduler) for scheduler in ("qsub", "sbatch")])
def test_wrong_authoring_root_stops_every_command_before_side_effects(top_cli, monkeypatch, args):
    from parslbox.local.compute import ComputeClient
    from parslbox.commands.helpers import submit_helpers

    project, _ = top_cli
    expected = project.local_root.parent / "expected"
    original = yaml.safe_load(project.yaml_path.read_text())
    original["local_root"] = str(expected)
    _set_marker(project.yaml_path, original)

    def unexpected(*a, **kw):
        pytest.fail("must not initialize a database, contact Globus, or submit")

    monkeypatch.setattr(database, "initialize_database", unexpected)
    monkeypatch.setattr(ComputeClient, "run", unexpected)
    monkeypatch.setattr(submit_helpers, "submit_job_here", unexpected)
    result = runner.invoke(pbx_app, args, env=WIDE)
    assert result.exit_code == 1, result.output
    assert f"Expected DB: {expected / LOCAL_DB_NAME}" in result.output
    assert f"Selected DB: {project.db_path}" in result.output
    assert yaml.safe_load(project.yaml_path.read_text()) == original


@pytest.mark.parametrize("args", [["remote", sub] for sub in ("init", "status", "push", "pull")])
def test_remote_project_commands_refuse_hpc_copy_and_warn_about_stray_marker(top_cli, monkeypatch, args):
    from parslbox.local import compute, sync

    project, select = top_cli
    monkeypatch.setattr(compute.ComputeClient, "run", lambda self, fn, *a, **kw: fn(*a))
    sync.push(db_path=project.db_path)
    target = Path(project.remote_db_path)
    stray = target.parent / PROJECT_FILE
    stray.write_text("not even valid YAML [")
    select(target)

    def unexpected(*a, **kw):
        pytest.fail("HPC project commands must not contact Globus or initialize a database")

    monkeypatch.setattr(compute.ComputeClient, "run", unexpected)
    monkeypatch.setattr(database, "initialize_database", unexpected)
    result = runner.invoke(pbx_app, args, env=WIDE)
    assert result.exit_code == 1, result.output
    assert "HPC copy" in result.output and "Move or delete" in result.output
    assert str(stray) in result.output
    assert stray.exists()


@pytest.mark.parametrize("scheduler", ["qsub", "sbatch"])
@pytest.mark.parametrize("is_destination", [False, True])
def test_submission_uses_selected_hpc_database_without_globus(top_cli, monkeypatch, scheduler, is_destination):
    from parslbox.local import compute, sync
    from parslbox.commands.helpers import submit_helpers
    from parslbox.utils import path_utils
    from types import SimpleNamespace

    project, select = top_cli
    database.add_job(db_path=project.db_path, path=f"{project.remote_root}/job", app="python",
                     num_nodes=1, ngpus=0, node_occupancy=1.0, tag=None, status="Ready")
    monkeypatch.setattr(compute.ComputeClient, "run", lambda self, fn, *a, **kw: fn(*a))
    sync.push(db_path=project.db_path)
    target = Path(project.remote_db_path)
    if is_destination:
        (target.parent / PROJECT_FILE).write_text("bad YAML [")
    else:
        # This models HPC copies pushed before the destination marker existed.
        (target.parent / REMOTE_PROJECT_FILE).unlink()
    select(target)

    def unexpected(*a, **kw):
        pytest.fail("an HPC submission must not contact Globus")

    monkeypatch.setattr(compute.ComputeClient, "run", unexpected)
    system = _submit_args(scheduler)[2]
    family = "pbs" if scheduler == "qsub" else "slurm"
    path_utils.PBX_CONFIG_FILE.write_text(yaml.safe_dump({
        "schedulers": {family: {"template": "#!/bin/bash\n{pbx_env_vars}\nexec pbx run --config {config} {run_options}\n"}},
        system: {},
    }))
    submitted = []

    def fake_scheduler(cmd, cwd, **kwargs):
        submitted.append((cmd, (cwd / "submit.sh").read_text()))
        return SimpleNamespace(stdout="12345\n")

    monkeypatch.setattr(submit_helpers.subprocess, "run", fake_scheduler)
    result = runner.invoke(pbx_app, _submit_args(scheduler) + ["--rundir", str(target.parent / "run")], env=WIDE)
    assert result.exit_code == 0, result.output
    [(cmd, script)] = submitted
    assert cmd == [scheduler, "submit.sh"]
    assert f'export PBX_DB_PATH="{target}"' in script
    if is_destination:
        assert f"{target.parent / PROJECT_FILE}" in result.output
        assert "Move or delete" in result.output
        assert (target.parent / PROJECT_FILE).exists()
    else:
        assert "Move or delete" not in result.output


@pytest.mark.parametrize("scheduler", ["qsub", "sbatch"])
def test_authoring_cli_pushes_submits_and_pulls(top_cli, monkeypatch, scheduler):
    from parslbox.commands.helpers import submit_helpers
    from parslbox.local import compute

    project, _ = top_cli
    database.add_job(db_path=project.db_path, path=f"{project.remote_root}/job", app="python",
                     num_nodes=1, ngpus=0, node_occupancy=1.0, tag=None, status="Ready")
    monkeypatch.setenv("PBX_CONFIG_PATH", "")
    calls = []

    def endpoint(self, fn, *args, **kwargs):
        calls.append(fn.__name__)
        return fn(*args)

    def submit_here(**kwargs):
        assert kwargs["db_path"] == Path(project.remote_db_path)
        assert kwargs["submit_command"] == scheduler
        assert (Path(project.remote_root) / REMOTE_PROJECT_FILE).is_file()
        return {"success": True, "job_id": "12345", "rundir": str(kwargs["run_dir"])}

    monkeypatch.setattr(compute.ComputeClient, "run", endpoint)
    monkeypatch.setattr(submit_helpers, "submit_job_here", submit_here)
    result = runner.invoke(pbx_app, _submit_args(scheduler), env=WIDE)
    assert result.exit_code == 0, result.output
    assert calls.count("remote_submit") == 1
    assert calls.index("remote_put_db") < calls.index("remote_submit") < calls.index("remote_get_db")
    assert "pbx remote pull" in result.output


@pytest.mark.parametrize("bad_marker", ["parse", "location", "identity", "missing-db"])
@pytest.mark.parametrize("args", [["remote", "status"], _submit_args("qsub"), _submit_args("sbatch")])
def test_bad_destination_marker_does_not_fall_back(top_cli, monkeypatch, bad_marker, args):
    from parslbox.local import compute, sync
    from parslbox.commands.helpers import submit_helpers

    project, select = top_cli
    monkeypatch.setattr(compute.ComputeClient, "run", lambda self, fn, *a, **kw: fn(*a))
    sync.push(db_path=project.db_path)
    target = Path(project.remote_db_path)
    marker = target.parent / REMOTE_PROJECT_FILE
    metadata = yaml.safe_load(marker.read_text())
    (target.parent / PROJECT_FILE).write_bytes(project.yaml_path.read_bytes())
    if bad_marker == "parse":
        marker.write_text("bad YAML [")
    elif bad_marker == "location":
        metadata["remote_root"] = str(target.parent / "elsewhere")
        _set_marker(marker, metadata)
    elif bad_marker == "identity":
        metadata["created"] = "wrong-project"
        _set_marker(marker, metadata)
    else:
        target.unlink()
    select(target)

    def unexpected(*a, **kw):
        pytest.fail("invalid markers must not contact Globus, initialize a database, or submit")

    monkeypatch.setattr(compute.ComputeClient, "run", unexpected)
    monkeypatch.setattr(database, "initialize_database", unexpected)
    monkeypatch.setattr(submit_helpers, "submit_job_here", unexpected)
    result = runner.invoke(pbx_app, args, env=WIDE)
    assert result.exit_code == 1, result.output
    assert str(marker) in result.output
    if bad_marker == "missing-db":
        assert not target.exists()
