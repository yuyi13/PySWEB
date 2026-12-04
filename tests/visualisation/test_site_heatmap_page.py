"""
Script: test_site_heatmap_page.py
Objective: Verify that the site heatmap page renders from the repository heatmap module with scoring phases and exact plotted values.
Author: Yi Yu (with assistance from Codex)
Created: 2026-12-04
Last updated: 2026-12-04
Inputs: A synthetic five-layer station-pixel trajectory with one missing day.
Outputs: Assertions on exported pages, phase annotations, font sizes and plotted data.
Usage: python -m pytest tests/visualisation/test_site_heatmap_page.py
Dependencies: numpy, pandas, xarray, matplotlib, Pillow, pytest; pysweb
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")


def test_site_heatmap_page_uses_the_repository_heatmap_with_scoring_phases(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    from pysweb.visualisation import site_figures

    dates = pd.date_range("2014-01-01", "2016-12-31")
    bottoms = np.array([50., 150., 300., 600., 1000.])
    thickness = np.diff(np.r_[0., bottoms])
    wave = np.sin(np.arange(len(dates)) / 58.)
    values = np.column_stack([.25 + .10 * wave / (layer + 1) for layer in range(5)]).astype("float32")
    values[400] = np.nan
    data, out = tmp_path / "evaluation", tmp_path / "figures"
    data.mkdir()
    out.mkdir()
    heatmap = xr.Dataset(coords=dict(time=dates, lat=[-35.], lon=[146.]), attrs=dict(state_timing="start"))
    frame = pd.DataFrame(index=dates)
    for layer in range(5):
        heatmap[f"rzsm_layer_{layer + 1}"] = xr.DataArray(
            values[:, layer].reshape(-1, 1, 1), dims=("time", "lat", "lon"),
            attrs=dict(units="m3 m-3", depth_bottom_mm=bottoms[layer], layer_thickness_mm=thickness[layer]))
        frame[f"start_layer_{layer + 1}"] = values[:, layer].astype(float)
    frame["continuous_trajectory_valid"] = np.isfinite(values).all(axis=1)
    heatmap.to_netcdf(data / "heatmap_input.nc")
    run = dict(start="2014-01-01", end="2016-12-31", analysis_start="2015-01-01", holdout_start="2016-01-01")
    captured = []
    original = site_figures.save_figure

    def recording_save(fig, directory, name, checks):
        captured.append([(item.get_text(), item.get_fontsize()) for item in fig.findobj(Text) if item.get_text()])
        return original(fig, directory, name, checks)

    checks = []
    with plt.rc_context(), warnings.catch_warnings():
        # The heatmap module reports a missing Arial installation; the page font is set here.
        warnings.simplefilter("ignore")
        site_figures.save_figure = recording_save
        try:
            site_figures.heatmap_page(data, out, run, "Synthetic · station", frame,
                                      dict(porosity=[.45] * 5), "DejaVu Sans", checks)
        finally:
            site_figures.save_figure = original
    assert [check["page"] for check in checks] == ["heatmap"]
    for name in ("heatmap.png", "heatmap.pdf", "heatmap_exact_data.csv", "inspection/heatmap_upstream.png"):
        assert (out / name).stat().st_size > 0
    phases = json.loads((out / "inspection/heatmap_annotations.json").read_text())["phases"]
    assert phases == [["2014-01-01", "2015-01-01", "Initialisation"], ["2015-01-01", "2016-01-01", "Development"],
                      ["2016-01-01", "2017-01-01", "Evaluation"]]
    texts = dict(captured[0])
    assert texts["Synthetic · station · five-layer trajectory"] == site_figures.TS
    assert texts["(a)"] == texts["(b)"] == site_figures.TS
    assert texts["Soil moisture (m³ m⁻³)"] == site_figures.FS
    assert texts["Start-of-day states · fixed station pixel · grey = missing"] == site_figures.FS
    assert {size for _, size in captured[0]} == {site_figures.FS, site_figures.TS}
    for label in ("2014\nInitialisation", "2015\nDevelopment", "2016\nEvaluation"):
        assert label in texts
    plotted = pd.read_csv(out / "heatmap_exact_data.csv", index_col=0, parse_dates=True, float_precision="round_trip")
    np.testing.assert_allclose(plotted["sweb_rzsm_layer_3"], frame["start_layer_3"], atol=1e-14, rtol=0, equal_nan=True)
    assert np.isnan(plotted["soil_water_storage_mm"].iloc[400])
    np.testing.assert_allclose(plotted["soil_water_storage_mm"].iloc[10], values[10].astype(float) @ thickness, rtol=1e-12)
