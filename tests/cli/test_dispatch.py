"""
Script: test_dispatch.py
Objective: Verify the `pysweb` command: its list of commands, its version, the module form `python -m pysweb`, and what it passes on.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Command-line arguments supplied by pytest; a child interpreter in a temporary folder.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_dispatch.py
Dependencies: pytest; pysweb
"""

from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import pytest

import pysweb
from pysweb import cli

ROOT = Path(__file__).resolve().parents[2]


def test_every_command_names_an_entry_point():
    for name, (module_name, function, description) in cli.COMMANDS.items():
        assert callable(getattr(import_module(module_name), function)), name
        assert description.strip(), name


def test_help_lists_every_command(capsys):
    assert cli.main(["--help"]) is None
    text = capsys.readouterr().out
    for name, entry in cli.COMMANDS.items():
        assert f"  {name}" in text
        assert entry[2] in text


def test_version_is_printed(capsys):
    assert cli.main(["--version"]) is None
    assert capsys.readouterr().out.strip() == f"pysweb {pysweb.__version__}"
    assert pysweb.__version__


def test_an_unknown_command_is_refused():
    with pytest.raises(SystemExit) as error:
        cli.main(["no-such-command"])
    assert error.value.code == 2


def test_the_station_commands_reach_their_modules(monkeypatch):
    calls = []
    monkeypatch.setattr("pysweb.site_workflow.main", lambda argv=None: calls.append(("site", argv)) or 0)
    monkeypatch.setattr("pysweb.site_catalogue.main", lambda argv=None: calls.append(("site-catalogue", argv)) or 0)

    assert cli.main(["site", "--plan", "site.json", "--stages", "evaluate"]) == 0
    assert cli.main(["site-catalogue", "merge", "--plan", "site.json"]) == 0
    assert calls == [
        ("site", ["--plan", "site.json", "--stages", "evaluate"]),
        ("site-catalogue", ["merge", "--plan", "site.json"]),
    ]


@pytest.mark.parametrize(
    "returned, expected",
    [(3, 3), (0, 0), (None, None), ({"file.nc": "path"}, None), ("path/to/output.nc", None), (True, None)],
)
def test_only_an_exit_status_is_passed_on(monkeypatch, returned, expected):
    # Some entry points return their output paths. A console script would print
    # such a value as an error, so the command passes on integers only.
    monkeypatch.setattr("pysweb.demo.main", lambda argv=None: returned)

    assert cli.main(["demo"]) == expected


def test_the_program_name_is_restored_after_a_command(monkeypatch):
    seen = []
    monkeypatch.setattr(sys, "argv", ["pysweb", "demo"])
    monkeypatch.setattr("pysweb.demo.main", lambda argv=None: seen.append(sys.argv[0]))

    cli.main(["demo"])

    assert seen == ["pysweb demo"]
    assert sys.argv[0] == "pysweb"


def test_module_form_runs_outside_the_checkout(tmp_path):
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, "-m", "pysweb", "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage: pysweb" in result.stdout
    assert "site-catalogue" in result.stdout
