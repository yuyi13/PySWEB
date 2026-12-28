#!/usr/bin/env python3
"""
Script: test_swb_calibrate.py
Objective: Verify the command-line contract of `pysweb swb-calibrate` (pysweb.swb.calibrate).
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-28
Inputs: Command-line arguments and a monkeypatched calibration under pytest.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_swb_calibrate.py
Dependencies: pytest; pysweb
"""
from importlib import import_module
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_workflow_module():
    return import_module("pysweb.swb.calibrate")


def test_workflow_main_forwards_reference_ssm_args(monkeypatch):
    workflow_module = _load_workflow_module()
    recorded = {}

    def fake_calibrate_domain(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(workflow_module, "calibrate_domain", fake_calibrate_domain)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pysweb swb-calibrate",
            "--effective-precip", "/tmp/effective.nc",
            "--et", "/tmp/et.nc",
            "--t", "/tmp/t.nc",
            "--soil-dir", "/tmp/soil",
            "--reference-ssm", "/tmp/reference.nc",
            "--output", "/tmp/calibration.csv",
        ],
    )

    workflow_module.main()

    assert recorded["reference_ssm"] == "/tmp/reference.nc"
    assert recorded["reference_var"] == "reference_ssm"


def test_workflow_main_rejects_legacy_smap_flag(monkeypatch):
    workflow_module = _load_workflow_module()

    with pytest.raises(SystemExit) as exc_info:
        workflow_module.main([
            "--effective-precip", "/tmp/effective.nc",
            "--et", "/tmp/et.nc",
            "--t", "/tmp/t.nc",
            "--soil-dir", "/tmp/soil",
            "--smap-ssm", "/tmp/reference.nc",
            "--output", "/tmp/calibration.csv",
        ])

    assert exc_info.value.code == 2
