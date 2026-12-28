#!/usr/bin/env python3
"""
Script: test_ssebop_run.py
Objective: Verify meteorology path resolution and the command-line contract of `pysweb ssebop-run` (pysweb.ssebop.cli_run).
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-16
Last updated: 2026-12-28
Inputs: Temporary paths and command-line arguments supplied by pytest.
Outputs: Test assertions.
Usage: python -m pytest tests/cli/test_ssebop_run.py
Dependencies: pytest; pysweb
"""
from importlib import import_module
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pysweb.met.paths import infer_met_var_from_path, resolve_met_input_paths


def test_explicit_missing_meteorology_file_raises_filenotfounderror(tmp_path):
    with pytest.raises(FileNotFoundError, match="custom_tmax\\.nc"):
        resolve_met_input_paths(
            field="tmax",
            explicit_path=str(tmp_path / "custom_tmax.nc"),
            met_dir=None,
            silo_dir=None,
            date_range=None,
        )


def test_missing_met_dir_product_raises_filenotfounderror(tmp_path):
    with pytest.raises(FileNotFoundError, match="tmax_daily_2024-01-02_2024-01-03\\.nc"):
        resolve_met_input_paths(
            field="tmax",
            explicit_path=None,
            met_dir=str(tmp_path / "met"),
            silo_dir=None,
            date_range="2024-01-02 to 2024-01-03",
        )


def test_explicit_meteorology_paths_override_inference(tmp_path):
    explicit = tmp_path / "custom_tmax.nc"
    explicit.write_text("", encoding="utf-8")

    resolved = resolve_met_input_paths(
        field="tmax",
        explicit_path=str(explicit),
        met_dir=str(tmp_path / "met"),
        silo_dir=str(tmp_path / "silo"),
        date_range="2024-01-02 to 2024-01-03",
    )

    assert resolved == str(explicit)


def test_met_dir_with_date_range_resolves_era5land_stack_names(tmp_path):
    met_dir = tmp_path / "met"
    met_dir.mkdir()
    (met_dir / "et_short_crop_daily_2024-01-02_2024-01-03.nc").write_text("", encoding="utf-8")

    resolved = resolve_met_input_paths(
        field="et_short_crop",
        explicit_path=None,
        met_dir=str(met_dir),
        silo_dir=None,
        date_range="2024-01-02 to 2024-01-03",
    )

    assert resolved == str(met_dir / "et_short_crop_daily_2024-01-02_2024-01-03.nc")


def test_silo_dir_with_date_range_resolves_legacy_year_files(tmp_path):
    silo_dir = tmp_path / "silo"
    silo_dir.mkdir()
    (silo_dir / "2024.max_temp.nc").write_text("", encoding="utf-8")
    (silo_dir / "2025.max_temp.nc").write_text("", encoding="utf-8")

    resolved = resolve_met_input_paths(
        field="tmax",
        explicit_path=None,
        met_dir=None,
        silo_dir=str(silo_dir),
        date_range="2024-12-30 to 2025-01-02",
    )

    assert resolved == [
        str(silo_dir / "2024.max_temp.nc"),
        str(silo_dir / "2025.max_temp.nc"),
    ]


def test_default_variable_inference_handles_era5land_and_silo_names():
    assert infer_met_var_from_path("tmax_daily_2024-01-02_2024-01-03.nc") == "tmax"
    assert infer_met_var_from_path("2024.max_temp.nc") == "max_temp"
    assert infer_met_var_from_path("custom_tmax.nc", default_var="tmax") == "tmax"
    assert infer_met_var_from_path("custom_tmin.nc", default_var="tmin") == "tmin"


def _load_workflow_module(monkeypatch):
    return import_module("pysweb.ssebop.cli_run")


def test_help_includes_met_dir(monkeypatch, capsys):
    workflow_module = _load_workflow_module(monkeypatch)
    assert hasattr(workflow_module, "build_parser")
    monkeypatch.setattr(sys, "argv", ["pysweb ssebop-run", "--help"])

    with pytest.raises(SystemExit) as exc:
        workflow_module.main()

    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--met-temp-units" in captured.out
    assert "meteorology" in captured.out.lower()


def test_workflow_help_includes_tcold_fano_options(monkeypatch, capsys):
    workflow_module = _load_workflow_module(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["pysweb ssebop-run", "--help"])

    with pytest.raises(SystemExit) as exc:
        workflow_module.main()

    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--tcold-anchor-ndvi-threshold" in captured.out
    assert "--tcold-coarse-scale-m" in captured.out


def test_workflow_main_forwards_parsed_args_to_package_run(monkeypatch):
    workflow_module = _load_workflow_module(monkeypatch)
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    from pysweb.ssebop import cli_run
    monkeypatch.setattr(cli_run, "run_ssebop_workflow", fake_run_ssebop_workflow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pysweb ssebop-run",
            "--date-range",
            "2024-01-01 to 2024-01-03",
            "--landsat-dir",
            "/tmp/landsat",
            "--met-dir",
            "/tmp/met",
            "--dem",
            "/tmp/dem.tif",
            "--output-dir",
            "/tmp/out",
            "--workers",
            "3",
        ],
    )

    workflow_module.main()

    assert recorded["date_range"] == "2024-01-01 to 2024-01-03"
    assert recorded["landsat_dir"] == "/tmp/landsat"
    assert recorded["met_dir"] == "/tmp/met"
    assert recorded["dem"] == "/tmp/dem.tif"
    assert recorded["output_dir"] == "/tmp/out"
    assert recorded["workers"] == 3


def test_workflow_main_forwards_tcold_fano_args(monkeypatch):
    workflow_module = _load_workflow_module(monkeypatch)
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    from pysweb.ssebop import cli_run
    monkeypatch.setattr(cli_run, "run_ssebop_workflow", fake_run_ssebop_workflow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pysweb ssebop-run",
            "--date-range",
            "2024-01-01 to 2024-01-03",
            "--landsat-dir",
            "/tmp/landsat",
            "--met-dir",
            "/tmp/met",
            "--dem",
            "/tmp/dem.tif",
            "--output-dir",
            "/tmp/out",
            "--tcold-dt-coeff",
            "0.15",
            "--tcold-high-ndvi-threshold",
            "0.85",
            "--tcold-anchor-ndvi-threshold",
            "0.35",
            "--tcold-fine-scale-m",
            "240",
            "--tcold-coarse-scale-m",
            "4800",
            "--tcold-smooth-scale-m",
            "240",
        ],
    )

    workflow_module.main()

    assert recorded["tcold_dt_coeff"] == 0.15
    assert recorded["tcold_high_ndvi_threshold"] == 0.85
    assert recorded["tcold_anchor_ndvi_threshold"] == 0.35
    assert recorded["tcold_fine_scale_m"] == 240.0
    assert recorded["tcold_coarse_scale_m"] == 4800.0
    assert recorded["tcold_smooth_scale_m"] == 240.0
