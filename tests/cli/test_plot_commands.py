#!/usr/bin/env python3
"""
Script: test_plot_commands.py
Objective: Verify that `pysweb heatmap` and `pysweb time-series` reach the plotting modules with their arguments.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-05-03
Last updated: 2026-12-29
Inputs: Command-line arguments supplied by pytest; a child interpreter for the help texts.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_plot_commands.py
Dependencies: pytest; pysweb
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from pysweb import cli
from pysweb.visualisation import plot_heatmap, plot_time_series

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("command", ["heatmap", "time-series"])
def test_plot_help_exits_cleanly(command, tmp_path):
    # The child runs outside the checkout and imports the package of this repository.
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "-m", "pysweb", command, "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    # argparse of Python 3.14.0 to 3.14.6 names the module that was started and leaves out the command.
    shortened = (3, 14) <= sys.version_info < (3, 14, 7)
    usage = " -m pysweb " if shortened else f"usage: pysweb {command} "
    assert usage in result.stdout.splitlines()[0]
    assert {"heatmap": "Plot daily fluxes", "time-series": "Plot time series"}[command] in result.stdout
    assert result.stderr == ""


def test_heatmap_command_forwards_its_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(plot_heatmap, "main", lambda argv=None: calls.append(("heatmap", argv)))

    assert cli.main(["heatmap", "--domain-mean", "--output", "plot.png"]) is None
    assert calls == [("heatmap", ["--domain-mean", "--output", "plot.png"])]


def test_time_series_command_forwards_its_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(plot_time_series, "main", lambda argv=None: calls.append(("time-series", argv)))

    assert cli.main(["time-series", "--output", "plot.png"]) is None
    assert calls == [("time-series", ["--output", "plot.png"])]
