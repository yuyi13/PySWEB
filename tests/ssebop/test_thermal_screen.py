"""
Script: test_thermal_screen.py
Objective: Verify whole-scene thermal screening and pixel masks on raw Landsat rasters.
Author: Codex
Created: 2026-12-11
Last updated: 2026-12-11
Inputs: Synthetic Collection 2 scenes, thermal limits and daily maximum air temperatures.
Outputs: Regression assertions for scene decisions, gap masks and retrieval products.
Usage: python -m pytest tests/ssebop/test_thermal_screen.py
Dependencies: numpy, pandas, pytest, rasterio, xarray, pysweb
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

from pysweb.ssebop.preprocessing import _read, screen_thermal_scenes, validate_thermal_screen
from pysweb.ssebop.quality import landsat_c2_l2_bands


LIMITS = dict(median_below_K=35., median_above_K=40., pixel_below_K=45., pixel_above_K=50.,
              pixel_minimum_K=200., pixel_maximum_K=370., maximum_failed_share=.05, minimum_pixels=100)


def thermal_scene(folder, sensor, date, temperature=300., cold_pixels=0, pixels=100):
    """Write 100 usable thermal pixels plus ten cloudy, saturated or missing pixels."""
    path = folder / f"{sensor}_{date}.tif"
    shape = (10, 11)
    st = np.full(shape, round((temperature - 149) / .00341802), dtype="uint16")
    st.flat[:cold_pixels] = round((150 - 149) / .00341802)
    qa = np.full(shape, 68, dtype="uint16")  # Bit 2 is unused in LT05/LE07.
    sat = np.zeros_like(qa)
    qa.flat[pixels:104] = 8
    sat.flat[104:108] = 512
    st.flat[108:] = 0
    profile = dict(driver="GTiff", width=11, height=10, dtype="uint16", crs="EPSG:32755",
                   transform=rasterio.transform.from_origin(430000, 6128000, 30, 30))
    thermal, red, nir = landsat_c2_l2_bands(sensor)
    with rasterio.open(path, "w", count=5, **profile) as dst:
        dst.descriptions = ("QA_RADSAT", red, thermal, "QA_PIXEL", nir)
        dst.write(np.stack([sat, np.full_like(st, 12000), st, qa, np.full_like(st, 23000)]))
    return dict(scene_id=path.stem, file=str(path), sensor=sensor, date=date, path=92, row=84, cloud_cover=0.)


def test_screen_thermal_scenes(tmp_path):
    records = [
        thermal_scene(tmp_path, "LT05", "2001-01-01"),
        thermal_scene(tmp_path, "LE07", "2001-01-02", temperature=150),
        dict(sensor="LC08"),  # Ignored without opening a file.
        thermal_scene(tmp_path, "LT05", "2001-01-03", temperature=357),
        thermal_scene(tmp_path, "LT05", "2001-01-04", cold_pixels=10),
        thermal_scene(tmp_path, "LE07", "2001-01-05", cold_pixels=3),
        thermal_scene(tmp_path, "LT05", "2001-01-06", temperature=150, pixels=50),
        thermal_scene(tmp_path, "LT05", "2001-01-07", cold_pixels=5),
        thermal_scene(tmp_path, "LT05", "2001-01-08", pixels=0),
        thermal_scene(tmp_path, "LE07", "2001-01-09", temperature=357),
        thermal_scene(tmp_path, "LE07", "2001-01-10", temperature=150),
        dict(sensor="LC09")]
    air = pd.Series(290., index=pd.date_range("2001-01-01", periods=8).date)
    results = screen_thermal_scenes(records, air, LIMITS)
    judged = [r for r in records if "file" in r]
    for result, record in zip(results, judged, strict=True):
        assert {key: result[key] for key in ("scene_id", "sensor", "file", "date")} == {
            key: record[key] for key in ("scene_id", "sensor", "file", "date")}
    assert [(r["passed"], r["reason"]) for r in results] == [
        (True, None), (False, "median below limit"), (False, "median above limit"),
        (False, "failed pixel share"), (True, None), (True, "too few pixels to judge"),
        (True, None), (True, "too few pixels to judge"), (True, None), (False, "failed pixel share")]
    assert [r["pixels"] for r in results] == [100, 100, 100, 100, 100, 50, 100, 0, 100, 100]
    np.testing.assert_allclose([r["median_K"] for r in results[:3]], [300, 150, 357], atol=.002)
    assert [r["failed_share"] for r in results[:7]] == pytest.approx([0, 1, 1, .10, .03, 1, .05])
    assert results[7]["median_K"] is results[7]["failed_share"] is None
    assert all((r["tmax_K"], r["low_K"], r["high_K"]) == (290, 245, 340) for r in results[:8])
    assert all((r["tmax_K"], r["low_K"], r["high_K"]) == (None, 200, 370) for r in results[8:])


def test_absolute_pixel_limits_bind_beside_air_temperature(tmp_path):
    # On a hot day the relative upper limit (air + 50 K) lies above the absolute one, and on a cold day the
    # relative lower limit (air - 45 K) lies below it; the absolute limits then decide.
    hot = thermal_scene(tmp_path, "LT05", "2001-01-01", temperature=372)  # near the top of the 16-bit scale
    cold = thermal_scene(tmp_path, "LT05", "2001-01-02", temperature=190)
    air = pd.Series([330., 230.], index=pd.date_range("2001-01-01", periods=2).date)
    first, second = screen_thermal_scenes([hot, cold], air, LIMITS)
    assert (first["low_K"], first["high_K"], first["failed_share"]) == (285, 370, 1)
    assert (second["low_K"], second["high_K"], second["failed_share"]) == (200, 280, 1)


def test_landsat_options_key_limits_by_resolved_path(tmp_path):
    # Limits are looked up by resolved path, so a scene listed through a link must still receive them.
    from pysweb import site_workflow
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    screen = dict(scenes=[dict(scene_id="a", file=str(tmp_path / "link" / "scene.tif"), low_K=245., high_K=340.),
                          dict(scene_id="b", file=str(real / "other.tif"), low_K=200., high_K=370.)])
    options = site_workflow._landsat_options(dict(landsat={}), [dict(scene_id="a")], screen)
    assert options == dict(lst_limits={str((real / "scene.tif").resolve()): (245., 340.)})


@pytest.mark.parametrize("side", ["below", "above"])
def test_thermal_limits_are_inclusive(tmp_path, side):
    record = thermal_scene(tmp_path, "LT05", "2001-01-01")
    temperature = round((300 - 149) / .00341802) * .00341802 + 149.
    air = temperature + (16. if side == "below" else -16.)
    limits = {**LIMITS, f"median_{side}_K": 16., f"pixel_{side}_K": 16.}
    result, = screen_thermal_scenes([record], pd.Series({record["date"]: air}), limits)
    assert result["passed"] and result["failed_share"] == 0
    assert result["low_K" if side == "below" else "high_K"] == temperature


@pytest.mark.parametrize("key,value", [
    ("extra", 1), ("median_below_K", None), ("median_below_K", -1), ("median_above_K", 0),
    ("pixel_below_K", 0), ("pixel_above_K", -1), ("pixel_minimum_K", 370), ("pixel_maximum_K", 199),
    ("maximum_failed_share", 0), ("maximum_failed_share", 1), ("minimum_pixels", .5),
    ("minimum_pixels", True), ("pixel_below_K", "45"), ("pixel_maximum_K", np.inf),
    ("median_above_K", np.nan), (None, [])])
def test_validate_thermal_screen(key, value):
    limits = dict(LIMITS)
    if key is None:
        limits = value
    elif value is None:
        del limits[key]
    else:
        limits[key] = value
    with pytest.raises(ValueError, match="thermal_screen"):
        validate_thermal_screen(limits)


def test_read_thermal_limits_preserve_scan_gaps(tmp_path):
    record = thermal_scene(tmp_path, "LE07", "2014-01-01", cold_pixels=3)
    with rasterio.open(record["file"], "r+") as src:
        profile = src.profile
        # One true optical gap. The three cold pixels also lie inside the supplied mask.
        for name in ("SR_B3", "SR_B4"):
            index = src.descriptions.index(name) + 1
            values = src.read(index)
            values.flat[3] = 0
            src.write(values, index)
    record["gap_mask_file"] = str(tmp_path / "mask.tif")
    with rasterio.open(record["gap_mask_file"], "w", **{**profile, "count": 2}) as dst:
        dst.write(np.ones((2, 10, 11), dtype="uint16"))
    plain, gaps, _ = _read(record)
    np.testing.assert_array_equal(plain, _read(record, lst_limits=None)[0])
    screened, screened_gaps, _ = _read(record, lst_limits=(245., 340.))
    assert np.isfinite(plain[:, 0, :3]).all() and np.isnan(screened[:, 0, :3]).all()
    np.testing.assert_array_equal(screened[:, 0, 3:], plain[:, 0, 3:])
    np.testing.assert_array_equal(screened[:, 1:], plain[:, 1:])
    assert gaps.sum() == 1 and gaps.flat[3]
    np.testing.assert_array_equal(screened_gaps, gaps)
    # The upper limit acts as well: the scene sits at 300 K.
    assert np.isnan(_read(record, lst_limits=(245., 299.))[0]).all()


def test_landsat8_without_thermal_limits(tmp_path, monkeypatch):
    from tests.ssebop.test_quality import run_scene, write_scene
    path = tmp_path / "LC08_2017-01-01.tif"
    write_scene(path)
    auxiliary = tmp_path / "auxiliary_2017-01-01.nc"
    def products(options):
        _, etf, ndvi = run_scene(path, monkeypatch, tmp_path, **options)
        with xr.open_dataset(auxiliary) as ds:
            assert "lst_limits_K" not in ds.attrs
        return [Path(p).read_bytes() for p in (auxiliary, etf, ndvi)]
    assert products({}) == products(dict(lst_limits=None))
