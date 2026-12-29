"""
Script: test_station_launchers.py
Objective: Run the local station launcher and a generated Gadi job in a sandbox, and verify that each runs the package of its own source.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-29
Inputs: Stand-in packages, a stand-in source archive and a stand-in `module` command in temporary folders; no scheduler and no network.
Outputs: Test assertions.
Usage: python -m pytest tests/workflows/test_station_launchers.py
Dependencies: pytest; bash and tar on the host
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "pipeline" / "stations" / "hpc" / "gadi" / "submit_sites.py"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the launchers are Bash scripts")


def write_package(folder: Path, label: str, *, command: bool = True) -> None:
    """A stand-in `pysweb` whose command prints its label, its place and its arguments."""
    package = folder / "pysweb"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    if command:
        (package / "__main__.py").write_text(
            "import os, sys\n"
            f"print({label!r}, os.path.dirname(os.path.abspath(__file__)), *sys.argv[1:])\n",
            encoding="utf-8",
        )


def test_local_launcher_runs_the_package_of_its_checkout(tmp_path):
    """A copy of the package in the current folder is left alone."""
    write_package(tmp_path, "OTHER")
    environment = {**os.environ, "SWEB_PYTHON": sys.executable}
    environment.pop("PYTHONPATH", None)

    completed = subprocess.run(
        ["bash", str(ROOT / "pipeline" / "stations" / "run_site.sh"), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        encoding="utf-8",
    )

    assert completed.returncode == 0, completed.stderr
    # argparse of Python 3.14.0 to 3.14.6 names the module that was started and leaves out the command.
    shortened = (3, 14) <= sys.version_info < (3, 14, 7)
    usage = " -m pysweb " if shortened else "usage: pysweb site "
    assert usage in completed.stdout.splitlines()[0] and "--plan PLAN" in completed.stdout
    assert "OTHER" not in completed.stdout


@pytest.mark.parametrize("interpreter", ["older", "absent"])
def test_local_launcher_names_an_interpreter_that_is_too_old_or_not_there(tmp_path, interpreter):
    """An older Python does not know the option -P; its usage text would say nothing about the reason."""
    stand_in = tmp_path / "python-of-the-machine"
    if interpreter == "older":
        # Answers the version question of the launcher as Python 3.9 would, and nothing else.
        stand_in.write_text('#!/usr/bin/env bash\nif [ "$1" = "-c" ]; then exit 1; fi\necho "Unknown option: -P" >&2\nexit 2\n',
                            encoding="utf-8")
        stand_in.chmod(0o755)
    environment = {**os.environ, "SWEB_PYTHON": str(stand_in)}

    completed = subprocess.run(
        ["bash", str(ROOT / "pipeline" / "stations" / "run_site.sh"), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        encoding="utf-8",
    )

    assert completed.returncode == 2
    assert "PySWEB needs Python 3.12 or later" in completed.stderr and str(stand_in) in completed.stderr
    assert "Unknown option" not in completed.stderr and completed.stdout == ""


def gadi_adapter():
    spec = importlib.util.spec_from_file_location("gadi_submit_launchers", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_archive(folder: Path, *, checker: bool = True, command: bool = True) -> tuple[Path, str]:
    """A stand-in source archive with the files that a job runs."""
    tree = folder / "tree"
    write_package(tree, "ARCHIVE", command=command)
    if checker:
        place = tree / "pipeline" / "stations" / "hpc" / "gadi"
        place.mkdir(parents=True)
        (place / "verify_allocation.py").write_text(
            "import sys\nprint('CHECKER', *sys.argv[1:])\n", encoding="utf-8"
        )
    archive = folder / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(tree.rglob("*")):
            tar.add(path, arcname=str(path.relative_to(tree)), recursive=False)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def run_job(tmp_path: Path, archive: Path, checksum: str):
    """Write the job of one station and stage, check its syntax and run it without a scheduler."""
    destination = tmp_path / "data set"
    plan = tmp_path / "site plan.json"
    plan.write_text(
        json.dumps(dict(site_key="AU_site", region="AU", config="config.toml", destination=str(destination))),
        encoding="utf-8",
    )
    execution = dict(
        resources={"compute": dict(queue="normalsr", ncpus=4, mem_gib=192, jobfs_gib=128, walltime="06:00:00")},
        storage=["gdata/project"],
        project="project",
        modules=["configured/1"],
        logs=str(tmp_path / "logs"),
        python=sys.executable,
        resource_helper="/configured/it's a helper.py",
        source_archive=str(archive),
        source_sha256=checksum,
    )
    script = tmp_path / "job.pbs"
    script.write_text(gadi_adapter().pbs_script(execution, plan, "compute"), encoding="utf-8")
    subprocess.run(["bash", "-n", str(script)], check=True)

    # The host has no `module` command; the job starts in a folder with another copy of the package.
    commands = tmp_path / "bin"
    commands.mkdir()
    (commands / "module").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (commands / "module").chmod(0o755)
    start = tmp_path / "start"
    write_package(start, "OTHER")
    jobfs = tmp_path / "jobfs"
    jobfs.mkdir()
    environment = {
        **os.environ,
        "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
        "PBS_JOBFS": str(jobfs),
        "PBS_JOBID": "123.gadi-pbs",
    }
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        ["bash", str(script)], cwd=start, env=environment, capture_output=True, encoding="utf-8"
    )
    return completed, plan, destination, jobfs


def test_generated_job_runs_the_checker_and_the_command_of_its_archive(tmp_path):
    archive, checksum = source_archive(tmp_path)

    completed, plan, destination, jobfs = run_job(tmp_path, archive, checksum)

    assert completed.returncode == 0, completed.stderr
    checker, command = completed.stdout.splitlines()
    assert checker == (
        "CHECKER --helper /configured/it's a helper.py "
        f"--output {destination}/logs/resources_123.gadi-pbs.json "
        "--ncpus 4 --memory-gib 192 --jobfs-gib 128 --storage gdata/project"
    )
    # The package of the extracted archive ran, with the plan and the stage of the job.
    assert command == f"ARCHIVE {jobfs}/source/pysweb site --plan {plan} --stages compute"
    assert (destination / "logs" / "123.gadi-pbs.stages.log").read_text(encoding="utf-8") == command + "\n"


@pytest.mark.parametrize("missing", ["checker", "command"])
def test_generated_job_stops_on_an_archive_of_another_layout(tmp_path, missing):
    archive, checksum = source_archive(tmp_path, checker=missing != "checker", command=missing != "command")

    completed, _, destination, _ = run_job(tmp_path, archive, checksum)

    assert completed.returncode == 2
    assert "adapter of its own commit" in completed.stderr
    # Nothing of the archive ran.
    assert completed.stdout == ""
    assert not (destination / "logs" / "123.gadi-pbs.stages.log").exists()


def test_generated_job_stops_on_an_archive_with_another_checksum(tmp_path):
    archive, _ = source_archive(tmp_path)

    completed, _, _, jobfs = run_job(tmp_path, archive, "0" * 64)

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert not (jobfs / "source").exists()
