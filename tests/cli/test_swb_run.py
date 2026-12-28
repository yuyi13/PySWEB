#!/usr/bin/env python3
"""
Script: test_swb_run.py
Objective: Verify the command-line contract of `pysweb swb-run` (pysweb.swb.run).
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-17
Last updated: 2026-12-28
Inputs: Command-line arguments supplied by pytest.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_swb_run.py
Dependencies: pytest; pysweb
"""
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_workflow_module():
    return import_module("pysweb.swb.run")


def test_workflow_build_parser_exposes_core_run_arguments():
    module = _load_workflow_module()
    parser = module.build_parser()

    args = parser.parse_args(
        [
            "--precip",
            "/tmp/precip.nc",
            "--effective-precip",
            "/tmp/effective_precip.nc",
            "--et",
            "/tmp/et.nc",
            "--t",
            "/tmp/t.nc",
            "--output-dir",
            "/tmp/out",
        ]
    )

    assert args.precip == "/tmp/precip.nc"
    assert args.effective_precip == "/tmp/effective_precip.nc"
    assert args.output_dir == "/tmp/out"
    assert args.soil_dir is None
    assert args.workers == 1


def test_workflow_main_forwards_parsed_args_to_package_run(monkeypatch):
    module = _load_workflow_module()
    recorded = {}

    def fake_run_swb_workflow(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(module, "run_swb_workflow", fake_run_swb_workflow)

    module.main(
        [
            "--precip",
            "/tmp/precip.nc",
            "--effective-precip",
            "/tmp/effective_precip.nc",
            "--et",
            "/tmp/et.nc",
            "--t",
            "/tmp/t.nc",
            "--soil-dir",
            "/tmp/soil",
            "--output-dir",
            "/tmp/out",
            "--workers",
            "3",
        ]
    )

    assert recorded["precip"] == "/tmp/precip.nc"
    assert recorded["effective_precip"] == "/tmp/effective_precip.nc"
    assert recorded["et"] == "/tmp/et.nc"
    assert recorded["transpiration"] == "/tmp/t.nc"
    assert recorded["soil_dir"] == "/tmp/soil"
    assert recorded["output_dir"] == "/tmp/out"
    assert recorded["workers"] == 3
