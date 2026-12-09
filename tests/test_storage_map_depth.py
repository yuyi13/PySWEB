"""
Script: test_storage_map_depth.py
Objective: Verify that the monthly storage maps of the site evaluation integrate the whole model column by default and another depth interval only on request.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-10
Last updated: 2026-12-10
Inputs: A synthetic five-layer product of one month on a 3 by 3 grid.
Outputs: Assertions on the exported storage maps and their metadata.
Usage: python -m pytest tests/test_storage_map_depth.py
Dependencies: numpy, pandas, xarray, rioxarray, pytest; pysweb
"""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("rioxarray")


def product(path):
    import rioxarray  # noqa: F401  (registers the .rio accessor)

    dates = pd.date_range("2025-01-01", "2025-01-31")
    bottoms = np.array([50.0, 150.0, 300.0, 600.0, 1000.0])
    x = 500000.0 + 30.0 * np.arange(3) + 15.0
    y = 6000000.0 - 30.0 * np.arange(3) - 15.0
    moisture = np.linspace(0.10, 0.30, 5)[None, :, None, None] * np.ones((len(dates), 5, 3, 3))
    ds = xr.Dataset(
        dict(rzsm_default=(("time", "layer", "y", "x"), moisture),
             actual_et_default=(("time", "y", "x"), np.full((len(dates), 3, 3), 2.0)),
             et_forcing=(("time", "y", "x"), np.full((len(dates), 3, 3), 3.0)),
             valid_forcing_fraction_default=(("time", "y", "x"), np.ones((len(dates), 3, 3))),
             layer_bottom=(("layer",), bottoms)),
        coords=dict(time=dates, layer=np.arange(1, 6), y=y, x=x))
    ds.rio.write_crs("EPSG:32755").to_netcdf(path)
    return moisture[0, :, 0, 0], bottoms


def test_storage_maps_cover_the_whole_column_unless_an_interval_is_given(tmp_path):
    from pysweb.site_evaluation import export_maps

    moisture, bottoms = product(tmp_path / "product.nc")
    mask = xr.DataArray(np.ones((3, 3), dtype=bool), dims=("y", "x"))
    thickness = np.diff(np.r_[0.0, bottoms])
    for folder, interval, weights in (("column", None, thickness), ("yanco", [30.0, 750.0], [20.0, 100.0, 150.0, 300.0, 150.0])):
        destination = tmp_path / folder
        destination.mkdir()
        export_maps(tmp_path / "product.nc", mask, destination, [147.0, -36.15], 2025, **({} if interval is None else dict(storage_interval_mm=interval)))
        maps = np.load(destination / "maps_2025.npz")
        metadata = json.loads((destination / "map_metadata.json").read_text())
        assert metadata["storage_depth_mm"] == ([0.0, 1000.0] if interval is None else interval)
        # January is the only complete month of the product; the other months stay missing.
        np.testing.assert_allclose(maps["storage"][0], np.sum(moisture * np.asarray(weights)), rtol=0, atol=1e-10)
        assert np.isnan(maps["storage"][1:]).all()
