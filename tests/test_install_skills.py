"""scripts/install-skills.sh places the skills where each harness looks.

The script is the only thing standing between a cloned repo and a usable
`/pbx-setup`, and it writes into the user's home directory -- so these tests
run it with HOME redirected into tmp_path and check both that it installs and
that it refuses to damage anything it did not create.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "install-skills.sh"
SKILLS = sorted(d.name for d in (REPO / "skills").iterdir() if (d / "SKILL.md").is_file())


def run(home, *args, **overrides):
    env = {"PATH": os.environ["PATH"], "HOME": str(home), **overrides}
    return subprocess.run(
        ["/bin/sh", str(SCRIPT), *args],
        capture_output=True, text=True, env=env,
    )


@pytest.fixture
def home(tmp_path):
    """A home with two harnesses already present."""
    (tmp_path / ".claude" / "skills").mkdir(parents=True)
    (tmp_path / ".codex" / "skills").mkdir(parents=True)
    return tmp_path


class TestItInstalls:
    def test_every_skill_lands_in_every_detected_harness(self, home):
        assert run(home).returncode == 0
        for harness in (".claude/skills", ".codex/skills"):
            for skill in SKILLS:
                assert (home / harness / skill).is_dir(), f"{harness}/{skill}"

    def test_there_is_something_to_install(self):
        # A glob that matched nothing would make every assertion here vacuous.
        assert len(SKILLS) >= 3

    def test_they_are_symlinks_into_the_repo(self, home):
        run(home)
        link = home / ".claude" / "skills" / "pbx-setup"
        assert link.is_symlink()
        assert os.readlink(link) == str(REPO / "skills" / "pbx-setup")

    def test_the_skill_is_usable_through_the_link(self, home):
        """A harness reads SKILL.md and the bundled docs through the link."""
        run(home)
        installed = home / ".claude" / "skills" / "pbx-setup"
        assert (installed / "SKILL.md").read_text().startswith("---")
        assert (installed / "docs" / "config-file.md").is_file()

    def test_it_skips_harnesses_that_are_not_installed(self, home):
        run(home)
        assert not (home / ".gemini").exists()

    def test_a_named_harness_is_created_even_if_absent(self, home):
        assert run(home, "--harness", "gemini").returncode == 0
        assert (home / ".gemini" / "skills" / "pbx-setup").is_symlink()

    def test_running_twice_changes_nothing(self, home):
        run(home)
        assert run(home).returncode == 0
        assert run(home, "--check").returncode == 0


class TestItRefusesToDamageThings:
    def test_a_directory_it_did_not_create_is_left_alone(self, home):
        foreign = home / ".codex" / "skills" / "pbx-setup"
        foreign.mkdir(parents=True)
        (foreign / "SKILL.md").write_text("someone else's skill")

        result = run(home, "--harness", "codex")

        assert result.returncode == 1
        assert "refusing to replace" in result.stderr
        assert (foreign / "SKILL.md").read_text() == "someone else's skill"

    def test_the_other_skills_still_install_around_it(self, home):
        (home / ".codex" / "skills" / "pbx-setup").mkdir(parents=True)
        run(home, "--harness", "codex")
        assert (home / ".codex" / "skills" / "parslbox-cli").is_symlink()

    def test_uninstall_leaves_foreign_entries(self, home):
        foreign = home / ".claude" / "skills" / "someone-elses"
        foreign.mkdir(parents=True)
        run(home)
        run(home, "--uninstall")
        assert foreign.is_dir()
        assert not (home / ".claude" / "skills" / "pbx-setup").exists()

    def test_an_unknown_harness_is_an_error(self, home):
        result = run(home, "--harness", "nosuchharness")
        assert result.returncode == 2
        assert "unknown harness" in result.stderr

    def test_no_harness_at_all_explains_what_to_do(self, tmp_path):
        result = run(tmp_path)
        assert result.returncode == 1
        assert "--harness" in result.stderr


class TestAHomeWithASpaceInIt:
    """The target lists are newline-separated and split with IFS set to
    newline. Space-separated, a home like /Users/Ada Lovelace field-split
    into bogus targets: the script printed success, left the real directory
    empty, and created stray dirs relative to the current directory."""

    @pytest.fixture
    def spaced(self, tmp_path):
        home = tmp_path / "a home with spaces"
        (home / ".claude" / "skills").mkdir(parents=True)
        return home

    def test_it_installs_where_it_says_it_did(self, spaced):
        assert run(spaced).returncode == 0
        assert (spaced / ".claude" / "skills" / "pbx-setup").is_symlink()

    def test_an_explicit_harness_works_too(self, spaced):
        run(spaced, "--harness", "claude")
        assert (spaced / ".claude" / "skills" / "pbx-setup").is_symlink()

    def test_it_creates_nothing_in_the_working_directory(self, spaced, tmp_path):
        before = set(os.listdir(REPO))
        run(spaced)
        assert set(os.listdir(REPO)) == before

    def test_check_and_uninstall_survive_it(self, spaced):
        run(spaced)
        assert run(spaced, "--check").returncode == 0
        run(spaced, "--uninstall")
        assert not (spaced / ".claude" / "skills" / "pbx-setup").exists()


class TestAForeignSymlinkIsNotOurs:
    """A directory we did not create is refused; a symlink we did not create
    used to be deleted unconditionally, which is the same loss with less
    warning -- someone's own skill, or their link to it, silently replaced."""

    def test_it_is_refused(self, home, tmp_path):
        theirs = tmp_path / "their-own-skill"
        theirs.mkdir()
        link = home / ".claude" / "skills" / "pbx-setup"
        link.symlink_to(theirs)

        result = run(home, "--harness", "claude")

        assert result.returncode == 1
        assert "refusing to replace" in result.stderr
        assert os.readlink(link) == str(theirs)

    def test_the_other_skills_still_install(self, home, tmp_path):
        (home / ".claude" / "skills" / "pbx-setup").symlink_to(tmp_path / "x")
        run(home, "--harness", "claude")
        assert (home / ".claude" / "skills" / "parslbox-cli").is_symlink()

    def test_our_own_link_is_replaced_silently(self, home):
        run(home, "--harness", "claude")
        result = run(home, "--harness", "claude")
        assert result.returncode == 0
        assert "refusing" not in result.stderr


class TestCopyMode:
    def test_it_writes_real_directories(self, home):
        run(home, "--copy")
        installed = home / ".claude" / "skills" / "pbx-setup"
        assert installed.is_dir() and not installed.is_symlink()
        assert (installed / "SKILL.md").read_text() == (
            REPO / "skills" / "pbx-setup" / "SKILL.md").read_text()

    def test_a_copy_is_still_uninstallable(self, home):
        """Copies carry a marker so uninstall can tell them from a user's own."""
        run(home, "--copy")
        run(home, "--uninstall")
        assert not (home / ".claude" / "skills" / "pbx-setup").exists()


class TestCheck:
    def test_it_fails_when_a_skill_is_missing(self, home):
        run(home)
        (home / ".claude" / "skills" / "pbx-setup").unlink()
        result = run(home, "--check")
        assert result.returncode == 1
        assert "missing" in result.stderr

    def test_it_fails_on_a_stale_link(self, home):
        run(home)
        link = home / ".claude" / "skills" / "pbx-setup"
        link.unlink()
        link.symlink_to("/somewhere/else")
        assert run(home, "--check").returncode == 1


class TestTheDoubleLoadWarning:
    """OpenCode discovers skills in several locations and resolves them by ID."""

    def test_it_fires_when_two_of_them_are_written(self, home):
        (home / ".config" / "opencode" / "skills").mkdir(parents=True)
        out = run(home).stdout
        assert "WARNING" in out
        assert "opencode" in out
        assert "~/.claude/skills" in out
        assert "~/.config/opencode/skills" in out

    def test_it_explains_skill_precedence(self, home):
        (home / ".config" / "opencode" / "skills").mkdir(parents=True)
        assert "uses one definition per skill ID" in run(home).stdout

    def test_it_stays_quiet_for_a_single_location(self, home):
        assert "WARNING" not in run(home, "--harness", "claude").stdout

    def test_a_non_overlapping_pair_is_not_warned_about(self, home):
        """codex and claude are read by different harnesses -- no duplicate."""
        assert "WARNING" not in run(home, "--harness", "claude,codex").stdout


class TestOpenCodeCommand:
    SOURCE = REPO / "commands" / "opencode" / "pbx.md"
    REL = Path(".config/opencode/commands/pbx.md")
    RECEIPT = ".pbx.md.installed-by-parslbox"

    @pytest.fixture
    def fake_bin(self, tmp_path):
        stub_dir = tmp_path / "mock binaries"
        stub_dir.mkdir()
        stub = stub_dir / "opencode"
        stub.write_text('#!/bin/sh\n[ "$#" -eq 1 ] && [ "$1" = --version ] || exit 99\nprintf "%s\\n" "$MOCK_OPENCODE_VERSION"\n')
        stub.chmod(0o755)
        return stub_dir

    @pytest.fixture
    def install(self, home, fake_bin):
        def invoke(*args, version="opencode v2.7.0", **env):
            return run(home, *args, PATH=f"{fake_bin}:{os.environ['PATH']}",
                       MOCK_OPENCODE_VERSION=version, **env)
        return invoke

    def test_detected_opencode_gets_command_and_claude_needs_no_wrapper(self, home, install):
        (home / ".config/opencode").mkdir(parents=True)
        assert install().returncode == 0
        assert (home / self.REL).resolve() == self.SOURCE
        assert (home / ".config/opencode/skills/pbx/SKILL.md").is_file()
        assert (home / ".claude/skills/pbx/SKILL.md").is_file()
        assert not (home / ".claude/commands").exists()
        listing = install("--list").stdout
        assert all(key in listing for key in ("claude", "opencode", "codex"))
        assert "/pbx  linked" in listing
        assert install("--check").returncode == 0

    def test_xdg_config_home_with_spaces_and_newer_version(self, home, tmp_path, install):
        config = tmp_path / "custom config"
        root = config / "opencode"
        root.mkdir(parents=True)
        assert install(version="2.10.0", XDG_CONFIG_HOME=str(config)).returncode == 0
        assert (root / "commands/pbx.md").resolve() == self.SOURCE
        assert (root / "skills/pbx/SKILL.md").is_file()
        assert not (home / self.REL).exists()
        assert install("--check", version="2.10.0", XDG_CONFIG_HOME=str(config)).returncode == 0

    @pytest.mark.parametrize("version", ["opencode v2.4.1", "2.6.1", "2.7.0-pre.1", "unknown", "", "2.7.0\nunexpected"])
    def test_unverified_versions_get_only_the_skill(self, home, install, version):
        result = install("--harness", "opencode", version=version)
        assert result.returncode == 0 and "2.7.0 or newer" in result.stderr
        assert (home / ".config/opencode/skills/pbx/SKILL.md").is_file()
        assert not (home / self.REL).exists()
        assert install("--harness", "opencode", "--check", version=version).returncode == 1
        assert install("--harness", "opencode").returncode == 0
        assert (home / self.REL).is_symlink()

    def test_a_downgrade_warns_about_an_existing_command(self, home, install):
        args = ["--harness", "opencode"]
        assert install(*args).returncode == 0
        result = install(*args, version="2.6.1")
        assert result.returncode == 1 and "existing managed /pbx command remains" in result.stderr
        assert (home / self.REL).is_symlink()
        assert install(*args, "--uninstall", version="2.6.1").returncode == 0
        assert not (home / self.REL).is_symlink()

    def test_no_opencode_on_path_gets_only_the_skill(self, home, tmp_path):
        import shutil
        tools = tmp_path / "tools-only"
        tools.mkdir()
        for name in ("dirname", "cat", "tr", "basename", "mkdir", "ln"):
            (tools / name).symlink_to(shutil.which(name))
        result = run(home, "--harness", "opencode", PATH=str(tools))
        assert result.returncode == 0 and "must be on PATH" in result.stderr
        assert (home / ".config/opencode/skills/pbx/SKILL.md").is_file()
        assert not (home / self.REL).exists()

    @pytest.mark.parametrize("copy", [False, True])
    def test_link_or_copy_is_idempotent_and_uninstalls(self, home, install, copy):
        args = ["--harness", "opencode", *(["--copy"] if copy else [])]
        for _ in range(2):
            assert install(*args).returncode == 0
        dst = home / self.REL
        assert dst.is_symlink() is not copy
        assert dst.read_bytes() == self.SOURCE.read_bytes()
        assert install("--harness", "opencode", "--check").returncode == 0
        assert install("--harness", "opencode", "--uninstall", version="2.4.1").returncode == 0
        assert not dst.exists() and not dst.is_symlink()
        assert not dst.with_name(self.RECEIPT).exists()

    def test_mode_switch(self, home, install):
        args = ["--harness", "opencode"]
        dst = home / self.REL
        assert install(*args, "--copy").returncode == 0
        assert install(*args).returncode == 0 and dst.is_symlink()
        assert not dst.with_name(self.RECEIPT).exists()
        assert install(*args, "--copy").returncode == 0 and not dst.is_symlink()

    @pytest.mark.parametrize("kind", ["file", "broken link", "directory", "edited copy"])
    def test_foreign_and_locally_edited_commands_are_preserved(self, home, install, kind):
        dst = home / self.REL
        dst.parent.mkdir(parents=True)
        args = ["--harness", "opencode"]
        if kind == "broken link":
            dst.symlink_to(home / "missing")
        elif kind == "directory":
            dst.mkdir()
        else:
            if kind == "edited copy":
                assert install(*args, "--copy").returncode == 0
            dst.write_text("My own command\n")
        result = install(*args, "--copy")
        assert result.returncode == 1 and "Refusing to replace" in result.stderr
        assert install(*args, "--check").returncode == 1
        assert install(*args, "--uninstall").returncode == 0
        if kind == "broken link":
            assert os.readlink(dst) == str(home / "missing")
        elif kind == "directory":
            assert dst.is_dir()
        else:
            assert dst.read_text() == "My own command\n"

    def test_stale_copy_can_be_refreshed(self, home, install):
        args = ["--harness", "opencode"]
        dst = home / self.REL
        assert install(*args, "--copy").returncode == 0
        # Simulate an installed, unedited earlier command version.
        dst.write_text("Earlier command\n")
        dst.with_name(self.RECEIPT).write_bytes(dst.read_bytes())
        assert "/pbx  stale copy" in install(*args, "--list").stdout
        assert install(*args, "--check").returncode == 1
        assert install(*args, "--copy").returncode == 0
        assert dst.read_bytes() == self.SOURCE.read_bytes()

    def test_no_command_if_installing_pbx_skill_was_refused(self, home, install):
        (home / ".config/opencode/skills/pbx").mkdir(parents=True)
        result = install("--harness", "opencode")
        assert result.returncode == 1 and "bundled pbx skill was not installed" in result.stderr
        assert not (home / self.REL).exists()

    def test_template_keeps_the_session_and_uses_no_shell_blocks(self):
        import yaml
        _, front, body = self.SOURCE.read_text().split("---", 2)
        assert set(yaml.safe_load(front)) == {"description"}
        assert body.count("$ARGUMENTS") == 1 and "Load the `pbx` skill" in body
        assert "!`" not in body
