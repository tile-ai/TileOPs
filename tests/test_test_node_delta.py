"""Tests for scripts/test_node_delta.py."""

import subprocess
import sys

import pytest

from scripts import test_node_delta as node_delta

pytestmark = pytest.mark.smoke


def test_a_deleted_file_is_reported_and_counted(tmp_path, monkeypatch, capsys):
    def git(*args):
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "tests").mkdir()
    deleted = tmp_path / "tests" / "test_deleted.py"
    deleted.write_text("def test_a(): ...\ndef test_b(): ...\n")
    git("init", "-b", "main")
    git("add", ".")
    git("commit", "-m", "base")
    deleted.unlink()
    package_tests = tmp_path / "targets" / "vendor" / "device" / "tests"
    package_tests.mkdir(parents=True)
    (package_tests / "test_added.py").write_text("def test_c(): ...\n")
    git("add", ".")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["test_node_delta.py"])
    node_delta.main()
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["tests/test_deleted.py", "2", "deleted", "-2"] in rows
    assert ["TOTAL", "2", "1", "-1"] in rows
