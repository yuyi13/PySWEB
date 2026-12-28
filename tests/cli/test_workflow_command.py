"""
Script: test_workflow_command.py
Objective: Verify that `pysweb workflow` plans the configurations of pipeline/global from any folder, without writing a file.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-09-12
Last updated: 2026-12-28
Inputs: The workflow configurations of pipeline/global and a child interpreter in a temporary folder.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_workflow_command.py
Dependencies: pytest; pysweb
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIGURATIONS = ROOT / "pipeline" / "global"


def dry_run(configuration, tmp_path, *options):
    # The child runs outside the checkout and imports the package of this repository.
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, "-m", "pysweb", "workflow", "--config", str(configuration), "--dry-run", *options],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "stages",
    [
        ["prepare", "ssebop"],
        ["preprocess", "calibrate", "run"],
    ],
)
def test_selected_stages_are_planned_outside_the_checkout(stages, tmp_path):
    plan = dry_run(CONFIGURATIONS / "workflow.toml", tmp_path, "--stages", ",".join(stages))

    assert plan["stages"] == stages
    # Paths of a configuration resolve relative to its own folder.
    assert plan["config"]["run"]["root"] == str(CONFIGURATIONS / "outputs")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["workflow.toml", "calibration.toml", "custom-soil.toml"])
def test_every_configuration_of_the_pipeline_passes_a_dry_run(name, tmp_path):
    plan = dry_run(CONFIGURATIONS / name, tmp_path)

    assert plan["stages"]
    assert plan["config"]["run"]["name"]
    assert not list(tmp_path.iterdir())
    assert not (CONFIGURATIONS / "outputs").exists()
