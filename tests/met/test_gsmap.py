"""
Script: test_gsmap.py
Objective: Verify the native cell window, the daily totals and the stack file of the GSMaP precipitation module without Earth Engine.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-19
Last updated: 2026-12-19
Inputs: Synthetic sums and counts of hourly rates.
Outputs: Pytest assertions.
Usage: python -m pytest tests/met/test_gsmap.py
Dependencies: numpy, pandas, pytest, xarray, rioxarray, pysweb
"""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pysweb.met import gsmap


def test_native_window_takes_the_cells_that_touch_the_extent():
    column, row, columns, rows, latitudes, longitudes = gsmap.native_window([143.9, -23.9, 144.7, -23.1])
    assert (columns, rows) == (8, 8)
    np.testing.assert_allclose(longitudes, 143.95 + .1 * np.arange(8))
    np.testing.assert_allclose(latitudes, -23.15 - .1 * np.arange(8))
    assert (column, row) == (3239, 1131)
    # An extent inside one cell takes that cell; one that crosses an edge takes both.
    assert gsmap.native_window([10.01, 50.01, 10.09, 50.09])[2:4] == (1, 1)
    assert gsmap.native_window([10.01, 50.01, 10.11, 50.09])[2:4] == (2, 1)
    with pytest.raises(ValueError, match="60 S to 60 N"):
        gsmap.native_window([10., 59.5, 11., 60.5])
    with pytest.raises(ValueError, match="positive size"):
        gsmap.native_window([10., 50., 10., 51.])
    for extent in ([179.95, 10., 180.05, 10.1], [-180.05, 10., -179.9, 10.1]):
        with pytest.raises(ValueError, match="180 W and 180 E"):
            gsmap.native_window(extent)
    # An extent whose edges lie on cell edges takes exactly the cells between them, on every side.
    for west in np.round(np.arange(-179.9, 179., 7.3), 1):
        for south in np.round(np.arange(-59.9, 58., 5.7), 1):
            for columns, rows in ((1, 1), (3, 2), (8, 9)):
                extent = [west, south, round(west + columns * .1, 1), round(south + rows * .1, 1)]
                if extent[2] > 180. or extent[3] > 60.:
                    continue
                window = gsmap.native_window(extent)
                assert window[2:4] == (columns, rows), extent
                np.testing.assert_allclose(window[5][0], west + .05, atol=1e-6)
                np.testing.assert_allclose(window[4][-1], south + .05, atol=1e-6)


def test_daily_total_is_the_mean_valid_rate_times_24_hours():
    total = np.array([24., 10., 5., 0., -9999., 19.])
    count = np.array([24., 20., 19., 24., 0., 19.])
    daily = gsmap.daily_from_counts(total, count)
    np.testing.assert_allclose(daily[:2], [24., 12.])
    assert daily[3] == 0. and np.isnan(daily[[2, 4, 5]]).all()


def test_download_assembles_months_and_writes_the_stack(tmp_path, monkeypatch):
    calls = []

    def month(start, days, window):
        calls.append((start, days))
        column, row, columns, rows = window
        first = (pd.Timestamp(start) - pd.Timestamp("2020-01-30")).days
        total = np.stack([np.full((rows, columns), float(first + k)) for k in range(days)])
        count = np.full(total.shape, 24.)
        # One cell of one day has too few valid hours.
        if start == "2020-02-01" and days > 3:
            count[3, 0, 0] = 12.
        return total, count

    monkeypatch.setattr(gsmap, "_month", month)
    path = gsmap.daily_precipitation([143.9, -23.9, 144.1, -23.7], "2020-01-30", "2020-03-02", tmp_path, "project",
                                     workers=2, initialise=False)
    assert sorted(calls) == [("2020-01-30", 2), ("2020-02-01", 29), ("2020-03-01", 2)]
    assert path.name == "precipitation_daily_2020-01-30_2020-03-02.nc"
    with xr.open_dataset(path, decode_coords="all") as ds:
        field = ds.precipitation
        assert field.dims == ("time", "lat", "lon") and field.shape == (33, 2, 2) and field.dtype == "float32"
        assert pd.DatetimeIndex(field.time.values).equals(pd.date_range("2020-01-30", "2020-03-02"))
        np.testing.assert_allclose(field.lat, [-23.75, -23.85])
        np.testing.assert_allclose(field.lon, [143.95, 144.05])
        # Sum of 24 hourly rates equals the day number set above.
        np.testing.assert_allclose(field.values[:, 1, 1], np.arange(33.))
        assert np.isnan(field.values[5, 0, 0]) and int(np.isnan(field.values).sum()) == 1
        assert field.attrs["product"] == gsmap.PRODUCT and field.attrs["units"] == "mm day-1"
        assert ds.rio.crs.to_epsg() == 4326
        np.testing.assert_allclose(list(ds.rio.transform())[:6], [.1, 0, 143.9, 0, -.1, -23.7])
    record = json.loads((tmp_path / (path.name + ".record.json")).read_text())
    assert record["missing_cell_days"] == 1 and record["days_with_missing_cells"] == 1 and record["cells"] == [2, 2]
    assert "project" not in json.dumps(record)
    # A time of day in the period is dropped: the file holds whole days and is named for them.
    timed = gsmap.daily_precipitation([143.9, -23.9, 144.1, -23.7], "2020-02-01T06:00", "2020-02-03T18:00", tmp_path / "timed",
                                      "project", initialise=False)
    assert timed.name == "precipitation_daily_2020-02-01_2020-02-03.nc"
    with xr.open_dataset(timed) as ds:
        assert pd.DatetimeIndex(ds.time.values).equals(pd.date_range("2020-02-01", "2020-02-03"))
    with pytest.raises(ValueError, match="1998-01-01"):
        gsmap.daily_precipitation([143.9, -23.9, 144.1, -23.7], "1997-12-31", "1998-01-02", tmp_path, "project", initialise=False)
