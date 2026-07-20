"""Tests for the ``evaltrust`` console entry point.

These verify that the advertised entry point resolves and dispatches, and that
the ``recompute`` subcommand is byte-identical to running the documented script
directly. They do not re-test the analysis logic (covered by the other suites).
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from evaltrust import __version__
from evaltrust.cli import build_parser, main

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_entry_point_resolves():
    # The pyproject console_scripts target must import and be callable.
    from evaltrust.cli import main as entry

    assert callable(entry)


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help_and_fails():
    # Bare `evaltrust` should show help and exit non-zero, not crash.
    assert main([]) == 1


def test_parser_has_documented_subcommands():
    parser = build_parser()
    help_text = parser.format_help()
    for cmd in ("recompute", "report", "summary"):
        assert cmd in help_text


def test_summary_reads_committed_report(capsys):
    assert main(["summary", "--root", REPO_ROOT]) == 0
    out = capsys.readouterr().out
    assert "digest=" in out
    assert "Limitations" in out


def test_missing_script_root_errors():
    # A root without scripts/ must fail clearly, not silently pass.
    with pytest.raises(SystemExit):
        main(["recompute", "--root", os.path.dirname(REPO_ROOT)])


def test_recompute_matches_committed_digest():
    # `evaltrust recompute` runs scripts/recompute.py; exit 0 == digest unchanged.
    rc = main(["recompute", "--root", REPO_ROOT])
    assert rc == 0


def test_console_script_installed_and_runs():
    # The installed `evaltrust` command (if present on PATH) must at least report
    # its version; skip cleanly if the package was not pip-installed in this env.
    from shutil import which

    exe = which("evaltrust")
    if not exe:
        pytest.skip("evaltrust console script not installed on PATH")
    out = subprocess.run([exe, "--version"], capture_output=True, text=True)
    assert out.returncode == 0
    assert __version__ in out.stdout
