"""
Script: test_dispatch.py
Objective: Verify the `pysweb` command: its list of commands, its version, the module form `python -m pysweb`, and what it passes on.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-29
Inputs: Command-line arguments supplied by pytest; a child interpreter in a temporary folder.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_dispatch.py
Dependencies: pytest; pysweb
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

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
    stated = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert cli.main(["--version"]) is None
    # The tests run the source tree, whose number stands in its pyproject.toml.
    assert capsys.readouterr().out.strip() == f"pysweb {stated}"
    assert pysweb.__version__ == stated


def test_version_belongs_to_the_code_that_runs(tmp_path):
    """Another copy of the package reports its own number, whatever is installed beside it."""
    tree = tmp_path / "tree"
    shutil.copytree(ROOT / "pysweb", tree / "pysweb", ignore=shutil.ignore_patterns("__pycache__"))

    def reported():
        completed = subprocess.run(
            [sys.executable, "-m", "pysweb", "--version"],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        return completed.stdout.strip()

    (tree / "pyproject.toml").write_text('[project]\nname = "pysweb"\nversion = "9.8.7"\n', encoding="utf-8")
    assert reported() == "pysweb 9.8.7"
    # Without the project file, as in an installation, the record of the installation is read.
    try:
        installed = version("pysweb")
    except PackageNotFoundError:
        installed = "0+unknown"
    (tree / "pyproject.toml").unlink()
    assert reported() == f"pysweb {installed}"
    # The project file of another package beside the copy is left alone, and so is a file that cannot be read
    # as a project file: faulty TOML, bytes that are no UTF-8, or a `project` that is no table.
    for text in ('[project]\nname = "another"\nversion = "1.2.3"\n', '[project\nname = ', 'project = "text"\n',
                 '[[project]]\nname = "pysweb"\nversion = "1.2.3"\n', '[project]\nname = "pysweb"\n'):
        (tree / "pyproject.toml").write_text(text, encoding="utf-8")
        assert reported() == f"pysweb {installed}", text
    (tree / "pyproject.toml").write_bytes(b'[project]\nname = "pysweb"\nversion = "\xff\xfe"\n')
    assert reported() == f"pysweb {installed}"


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


def test_the_program_name_is_restored_after_a_failed_command(monkeypatch):
    def failing(argv=None):
        raise RuntimeError("the command failed")

    monkeypatch.setattr(sys, "argv", ["pysweb", "demo"])
    monkeypatch.setattr("pysweb.demo.main", failing)

    with pytest.raises(RuntimeError, match="the command failed"):
        cli.main(["demo"])
    assert sys.argv[0] == "pysweb"


def test_no_argument_prints_the_help(capsys):
    assert cli.main([]) is None
    text = capsys.readouterr().out
    assert "usage: pysweb" in text
    assert all(f"  {name}" in text for name in cli.COMMANDS)


@pytest.mark.parametrize("status", [0, 3])
def test_module_form_passes_on_the_exit_status(monkeypatch, status):
    import runpy

    monkeypatch.setattr(sys, "argv", ["pysweb", "demo"])
    monkeypatch.setattr("pysweb.demo.main", lambda argv=None: status)

    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("pysweb", run_name="__main__")
    assert stopped.value.code == status


def test_python_forms_named_in_the_guides_work_after_a_bare_import(tmp_path):
    """`import pysweb` alone reaches every function that a guide names as `pysweb.<...>()`."""
    import re

    pages = [ROOT / "README.md", ROOT / "docs" / "pypi.md", *sorted((ROOT / "tutorials").glob("*.md"))]
    pages += sorted((ROOT / "pipeline").rglob("*.md")) + [ROOT / "docs" / "own-data.md", ROOT / "docs" / "workflows.md"]
    named = set()
    for page in pages:
        named.update(re.findall(r"`(pysweb(?:\.\w+)+)\(", page.read_text(encoding="utf-8")))
    assert {"pysweb.demo.run_demo", "pysweb.swb.preprocess", "pysweb.swb.run", "pysweb.workflow.run_config"} <= named
    script = (
        "import functools\n"
        "import pysweb\n"
        f"for name in {sorted(named)!r}:\n"
        "    target = functools.reduce(getattr, name.split('.')[1:], pysweb)\n"
        "    assert callable(target), name\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        encoding="utf-8",
    )
    assert completed.returncode == 0, completed.stderr[-1500:]


def test_modules_that_load_on_first_use_are_listed_and_stay_unloaded_until_then(tmp_path):
    script = (
        "import sys\n"
        "import pysweb\n"
        "late = {'demo', 'workflow', 'site_workflow', 'point_series', 'gssm_bound', 'aridity_bound', 'collection_rerun'}\n"
        "assert late <= set(dir(pysweb)), sorted(late - set(dir(pysweb)))\n"
        "assert not any('pysweb.' + name in sys.modules for name in late)\n"
        "assert callable(pysweb.gssm_bound.derive) and 'pysweb.gssm_bound' in sys.modules\n"
        "assert 'pysweb.aridity_bound' not in sys.modules\n"
        "assert callable(pysweb.aridity_bound.derive) and 'pysweb.aridity_bound' in sys.modules\n"
        "assert 'pysweb.point_series' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        encoding="utf-8",
    )
    assert completed.returncode == 0, completed.stderr[-1500:]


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
