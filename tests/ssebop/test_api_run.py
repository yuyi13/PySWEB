#!/usr/bin/env python3
"""
Script: test_api_run.py
Objective: Verify SSEBop dispatch, process fallbacks and preservation of observations during interpolation.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-17
Last updated: 2026-12-29
Inputs: Package API calls, temporary files, and monkeypatched package functions supplied by pytest.
Outputs: Test assertions.
Usage: python -m pytest tests/ssebop/test_api_run.py
Dependencies: numpy, pandas, pytest, rioxarray, xarray; pysweb
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pysweb.ssebop.api as ssebop_api

run = ssebop_api.run


def test_ssebop_run_requires_explicit_inputs():
    with pytest.raises(ValueError):
        run(
            date_range="2024-01-01 to 2024-01-03",
            landsat_dir="",
            met_dir="",
            dem="",
            output_dir="",
        )


def test_ssebop_run_rejects_incidental_kwargs_without_entry_inputs(monkeypatch):
    dispatched = False

    def fake_run_ssebop_workflow(**kwargs):
        nonlocal dispatched
        dispatched = True

    monkeypatch.setattr(ssebop_api, "run_ssebop_workflow", fake_run_ssebop_workflow)

    with pytest.raises(ValueError):
        run(workers=2)

    assert dispatched is False


def test_ssebop_run_dispatches_to_package_workflow(monkeypatch):
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(ssebop_api, "run_ssebop_workflow", fake_run_ssebop_workflow)

    run(
        date_range="2024-01-01 to 2024-01-03",
        landsat_dir="/tmp/landsat",
        met_dir="/tmp/met",
        dem="/tmp/dem.tif",
        output_dir="/tmp/out",
        workers=2,
    )

    assert recorded == {
        "date_range": "2024-01-01 to 2024-01-03",
        "landsat_dir": "/tmp/landsat",
        "met_dir": "/tmp/met",
        "dem": "/tmp/dem.tif",
        "output_dir": "/tmp/out",
        "workers": 2,
    }


def test_ssebop_run_allows_config_driven_invocation(monkeypatch):
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(ssebop_api, "run_ssebop_workflow", fake_run_ssebop_workflow)

    run(config="/tmp/ssebop.yaml")

    assert recorded == {"config": "/tmp/ssebop.yaml"}


def test_ssebop_run_forwards_explicit_direct_kwargs_intact(monkeypatch):
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(ssebop_api, "run_ssebop_workflow", fake_run_ssebop_workflow)

    run(
        date_range="2024-01-01 to 2024-01-03",
        landsat_dir="/tmp/landsat",
        dem="/tmp/dem.tif",
        output_dir="/tmp/out",
        et_short_crop="/tmp/eto.nc",
        tmax="/tmp/tmax.nc",
        tmin="/tmp/tmin.nc",
        rs="/tmp/rs.nc",
        ea="/tmp/ea.nc",
        workers=2,
    )

    assert recorded == {
        "date_range": "2024-01-01 to 2024-01-03",
        "landsat_dir": "/tmp/landsat",
        "dem": "/tmp/dem.tif",
        "output_dir": "/tmp/out",
        "et_short_crop": "/tmp/eto.nc",
        "tmax": "/tmp/tmax.nc",
        "tmin": "/tmp/tmin.nc",
        "rs": "/tmp/rs.nc",
        "ea": "/tmp/ea.nc",
        "workers": 2,
    }


def test_ssebop_run_forwards_tcold_fano_kwargs_intact(monkeypatch):
    recorded = {}

    def fake_run_ssebop_workflow(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(ssebop_api, "run_ssebop_workflow", fake_run_ssebop_workflow)

    run(
        date_range="2024-01-01 to 2024-01-03",
        landsat_dir="/tmp/landsat",
        dem="/tmp/dem.tif",
        output_dir="/tmp/out",
        et_short_crop="/tmp/eto.nc",
        tmax="/tmp/tmax.nc",
        tmin="/tmp/tmin.nc",
        rs="/tmp/rs.nc",
        ea="/tmp/ea.nc",
        tcold_dt_coeff=0.15,
        tcold_high_ndvi_threshold=0.85,
        tcold_anchor_ndvi_threshold=0.35,
        tcold_fine_scale_m=240.0,
        tcold_coarse_scale_m=4800.0,
        tcold_smooth_scale_m=240.0,
        workers=2,
    )

    assert recorded["tcold_dt_coeff"] == 0.15
    assert recorded["tcold_high_ndvi_threshold"] == 0.85
    assert recorded["tcold_anchor_ndvi_threshold"] == 0.35
    assert recorded["tcold_fine_scale_m"] == 240.0
    assert recorded["tcold_coarse_scale_m"] == 4800.0
    assert recorded["tcold_smooth_scale_m"] == 240.0


def test_open_meteorology_da_prefers_field_defaults_for_custom_files(tmp_path: Path):
    custom_path = tmp_path / "custom_tmax.nc"
    custom_ds = xr.Dataset(
        {"tmax": (("y", "x"), np.array([[1.0]], dtype=np.float32))},
        coords={"x": np.array([0.5]), "y": np.array([0.5])},
    )
    custom_ds.to_netcdf(custom_path)

    silo_path = tmp_path / "2024.max_temp.nc"
    silo_ds = xr.Dataset(
        {"max_temp": (("y", "x"), np.array([[2.0]], dtype=np.float32))},
        coords={"x": np.array([0.5]), "y": np.array([0.5])},
    )
    silo_ds.to_netcdf(silo_path)

    custom_da = ssebop_api.open_meteorology_da(str(custom_path), None, default_var="tmax")
    silo_da = ssebop_api.open_meteorology_da(str(silo_path), None, default_var="tmax")

    assert custom_da.name == "tmax"
    assert silo_da.name == "max_temp"


def test_weather_files_of_two_years_open_as_one_series(tmp_path: Path):
    """With one weather file a year, a run over New Year opens 2, and xarray joins them only when dask is installed."""
    paths = []
    for year, first_day in {2023: "2023-12-30", 2024: "2024-01-01"}.items():
        paths.append(str(tmp_path / f"{year}.max_temp.nc"))
        xr.Dataset(
            {"max_temp": (("time", "lat", "lon"), np.full((2, 2, 2), year, dtype=np.float32))},
            coords={"time": pd.date_range(first_day, periods=2), "lat": [-30.0, -30.05], "lon": [149.0, 149.05]},
        ).to_netcdf(paths[-1])

    series = ssebop_api.open_meteorology_da(paths, None)

    assert series.name == "max_temp"
    assert series.rio.crs.to_epsg() == 4326
    assert pd.to_datetime(series["time"].values).strftime("%Y-%m-%d").tolist() == ["2023-12-30", "2023-12-31", "2024-01-01", "2024-01-02"]
    np.testing.assert_array_equal(series.isel(x=0, y=0).values, [2023, 2023, 2024, 2024])


def test_process_landsat_scene_uses_nonprojected_tcold_fallback(monkeypatch, tmp_path: Path):
    coords = {"y": np.array([1.0, 0.0]), "x": np.array([0.0, 1.0])}

    def raster(name: str, value: float) -> xr.DataArray:
        data = xr.DataArray(
            np.full((2, 2), value, dtype=np.float32),
            dims=("y", "x"),
            coords=coords,
            name=name,
        )
        data.attrs["long_name"] = ("ST_B10", "SR_B4", "SR_B5")
        return data.rio.write_crs("EPSG:4326")

    bands = {
        "ST_B10": raster("ST_B10", 45000.0),
        "SR_B4": raster("SR_B4", 10000.0),
        "SR_B5": raster("SR_B5", 12000.0),
        "QA_PIXEL": raster("QA_PIXEL", 64.0),
        "QA_RADSAT": raster("QA_RADSAT", 0.0),
    }
    dt_clim = raster("dt", 8.0).expand_dims(dayofyear=[4])
    calls = []

    def fake_simple(lst, ndvi, dt, config=None):
        calls.append((lst.rio.crs.to_string(), config))
        return xr.zeros_like(lst).rename("tcold")

    def fail_strict_local(*args, **kwargs):
        raise AssertionError("strict local FANO should not be called for non-projected rasters")

    monkeypatch.setattr(ssebop_api, "read_geotiff_bands", lambda path: bands)
    monkeypatch.setattr(ssebop_api, "reproject_match", lambda source, match, resampling=None: source)
    monkeypatch.setattr(ssebop_api, "tcold_fano_simple_xr", fake_simple, raising=False)
    monkeypatch.setattr(ssebop_api, "tcold_fano_local_xr", fail_strict_local)

    ssebop_api.process_landsat_scene(
        tcold_method="legacy",
        tif_path = "Landsat_2019-01-04.tif",
        lst_band = "ST_B10",
        ndvi_band = "ndvi",
        red_band = "SR_B4",
        nir_band = "SR_B5",
        apply_water_mask = False,
        water_mask = None,
        dt_clim = dt_clim,
        tcold_config = ssebop_api.LocalFanoConfig(),
        template_crs = bands["ST_B10"].rio.crs,
        etf_dir = str(tmp_path),
        ndvi_dir = str(tmp_path),
    )

    assert calls


def test_ssebop_parallel_scene_processing_falls_back_when_fork_unavailable(monkeypatch, tmp_path: Path):
    times = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")
    coords = {
        "time": times,
        "y": np.array([1.0, 0.0]),
        "x": np.array([0.0, 1.0]),
    }
    spatial = xr.DataArray(
        np.ones((2, 2), dtype=np.float32),
        dims=("y", "x"),
        coords={key: value for key, value in coords.items() if key != "time"},
    ).rio.write_crs("EPSG:4326")
    met = xr.DataArray(
        np.ones((2, 2, 2), dtype=np.float32),
        dims=("time", "y", "x"),
        coords=coords,
    ).rio.write_crs("EPSG:4326")
    dt_clim = xr.DataArray(
        np.ones((366, 2, 2), dtype=np.float32),
        dims=("dayofyear", "y", "x"),
        coords={
            "dayofyear": np.arange(1, 367),
            "y": coords["y"],
            "x": coords["x"],
        },
    ).rio.write_crs("EPSG:4326")
    stack = xr.DataArray(
        np.ones((2, 2, 2), dtype=np.float32),
        dims=("time", "y", "x"),
        coords=coords,
    ).rio.write_crs("EPSG:4326")
    scenes = ["Landsat_2024-01-01.tif", "Landsat_2024-01-02.tif"]
    executor_calls = {}
    scene_calls = []

    def fail_get_context(method):
        assert method == "fork"
        raise ValueError("cannot find context for 'fork'")

    class RecordingExecutor:
        def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
            executor_calls["max_workers"] = max_workers
            executor_calls["mp_context"] = mp_context
            executor_calls["initializer"] = initializer
            executor_calls["initargs"] = initargs
            if initializer is not None:
                initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def map(self, fn, items, chunksize=1):
            executor_calls["chunksize"] = chunksize
            return [fn(item) for item in items]

    def fake_process_landsat_scene(**kwargs):
        scene_calls.append(kwargs)
        date = Path(kwargs["tif_path"]).stem.replace("Landsat_", "")
        xr.Dataset({'lst_K':spatial*300}).to_netcdf(Path(kwargs['etf_dir'])/f'auxiliary_{date}.nc')
        return (
            np.datetime64(date, "ns"),
            str(tmp_path / f"etf_{date}.tif"),
            str(tmp_path / f"ndvi_{date}.tif"),
        )

    monkeypatch.setattr(ssebop_api.mp, "get_context", fail_get_context)
    monkeypatch.setattr(ssebop_api, "ProcessPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(ssebop_api, "list_landsat_files", lambda *args, **kwargs: scenes)
    monkeypatch.setattr(ssebop_api, "filter_landsat_files_by_date", lambda files, date_range: files)
    monkeypatch.setattr(ssebop_api, "read_geotiff_bands", lambda path: {"lst": spatial})
    monkeypatch.setattr(ssebop_api.rioxarray, "open_rasterio", lambda *args, **kwargs: spatial.expand_dims(band=[1]))
    monkeypatch.setattr(ssebop_api, "reproject_match_crop_first", lambda source, *args, **kwargs: source)
    monkeypatch.setattr(ssebop_api, "resolve_met_input_paths", lambda *args, **kwargs: "met.nc")
    monkeypatch.setattr(ssebop_api, "open_meteorology_da", lambda *args, **kwargs: met)
    monkeypatch.setattr(ssebop_api, "build_lat_lon", lambda template: (spatial, spatial))
    monkeypatch.setattr(ssebop_api, "compute_dt_daily", lambda *args, **kwargs: met)
    monkeypatch.setattr(ssebop_api, "build_doy_climatology", lambda daily: dt_clim)
    monkeypatch.setattr(ssebop_api, "process_landsat_scene", fake_process_landsat_scene)
    ndvi_stack = stack.copy(deep=True)
    ndvi_stack.values[:] = [[-0.2, 0.5], [1.2, np.nan]]
    monkeypatch.setattr(ssebop_api, "load_output_stack",
                        lambda paths, name, **kwargs: ndvi_stack if name == "ndvi" else stack)

    # Provenance is exercised separately with real rasters; this test isolates executor selection.
    import pysweb.io.provenance as provenance
    monkeypatch.setattr(provenance, "input_manifest", lambda config, paths: {
        "fingerprint": "executor-test", "software": {"code_sha256": "test"}})
    ssebop_api.run_ssebop_workflow(
        tcold_method="legacy",
        date_range="2024-01-01 to 2024-01-02",
        landsat_dir=str(tmp_path),
        dem=str(tmp_path / "dem.tif"),
        output_dir=str(tmp_path / "out"),
        reference_et=str(tmp_path / "etr.nc"),
        et_reference_type="alfalfa",
        tmax=str(tmp_path / "tmax.nc"),
        tmin=str(tmp_path / "tmin.nc"),
        rs=str(tmp_path / "rs.nc"),
        ea=str(tmp_path / "ea.nc"),
        met_temp_units="kelvin",
        workers=2,
    )

    assert executor_calls["mp_context"] is None
    assert executor_calls["initializer"] is ssebop_api._init_scene_worker_context
    assert scene_calls
    assert scene_calls[0]["dt_clim"] is dt_clim

    # Validate the written contract, including clipped fractions and missing pixels.
    output = tmp_path / "out/et_daily_ssebop_2024-01-01_2024-01-02.nc"
    with xr.open_dataset(output) as result:
        assert {"ET", "E_s", "E_t", "f_t", "etf_interp", "ndvi_interp", "lst_K", "reference_et", "dt_climatology"} <= set(result.data_vars)
        assert result.attrs["component_schema"] == "sweb-components-v2"
        fraction = (1.26 * result.ndvi_interp - 0.18).clip(0.0, 1.0)
        np.testing.assert_equal(result.f_t.values, fraction.values)
        np.testing.assert_equal(result.E_t.values, (result.ET * fraction).values)
        np.testing.assert_equal(result.E_s.values, (result.ET - result.E_t).values)
        valid = np.isfinite(result.E_s.values) & np.isfinite(result.E_t.values)
        np.testing.assert_allclose((result.E_s + result.E_t).values[valid], result.ET.values[valid])
        assert np.isnan(result.E_s.values[:, 1, 1]).all()
        assert result.f_t.attrs["units"] == "1"
        assert result.f_t.attrs["long_name"] == "Transpiration fraction"
        assert result.f_t.attrs["formula"] == "f_t = clip(1.26 * NDVI - 0.18, 0, 1)"
        for name, label, formula in [("E_s", "Soil evaporation", "E_s = ET_a - E_t"),
                                     ("E_t", "Plant transpiration", "E_t = f_t * ET_a")]:
            assert result[name].attrs["long_name"] == label
            assert result[name].attrs["units"] == "mm/day"
            assert result[name].attrs["formula"] == formula
            assert "before soil-water limitation" in result[name].attrs["description"]


def test_gapfill_etf_savgol_falls_back_when_fork_unavailable(monkeypatch):
    times = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        dtype="datetime64[ns]",
    )
    data = np.ones((5, 2, 2), dtype=np.float32)
    data[2, 0, 0] = np.nan
    data[3, 1, 1] = np.nan
    etf_stack = xr.DataArray(
        data,
        dims=("time", "y", "x"),
        coords={
            "time": times,
            "y": np.array([1.0, 0.0]),
            "x": np.array([0.0, 1.0]),
        },
    )
    executor_calls = {}

    def fail_get_context(method):
        assert method == "fork"
        raise ValueError("cannot find context for 'fork'")

    class RecordingExecutor:
        def __init__(self, max_workers=None, mp_context=None):
            executor_calls["max_workers"] = max_workers
            executor_calls["mp_context"] = mp_context

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def map(self, fn, chunks, *args, chunksize=1):
            executor_calls["chunksize"] = chunksize
            return list(chunks)

    monkeypatch.setattr(ssebop_api.mp, "get_context", fail_get_context)
    monkeypatch.setattr(ssebop_api, "ProcessPoolExecutor", RecordingExecutor)

    filled = ssebop_api.gapfill_etf_savgol(
        etf_stack,
        window_days=3,
        min_samples=3,
        workers=2,
    )

    assert executor_calls["mp_context"] is None
    assert filled.shape == etf_stack.shape


@pytest.mark.parametrize("max_gap, middle", [(2, 0.5), (1, np.nan)])
def test_interpolation_retains_observations_and_limits_only_gaps(max_gap, middle):
    scenes = xr.DataArray([0.4, 0.6], dims="time", coords={"time": pd.to_datetime(["2024-01-01", "2024-01-03"])})
    daily = xr.DataArray(pd.date_range("2023-12-31", periods=5), dims="time")
    actual = ssebop_api.interpolate_etf_daily(scenes, daily, max_gap)
    np.testing.assert_allclose(actual.values, [np.nan, 0.4, middle, 0.6, np.nan], equal_nan=True)


@pytest.mark.parametrize("values", [[0.6], [np.nan, 0.6]])
def test_interpolation_preserves_last_measurement_with_sparse_observations(values):
    scenes = xr.DataArray(values, dims="time", coords={"time": pd.date_range("2024-01-01", periods=len(values))})
    daily = xr.DataArray(pd.date_range("2024-01-01", periods=len(values)+1), dims="time")
    actual = ssebop_api.interpolate_etf_daily(scenes, daily, 32)
    np.testing.assert_allclose(actual.values, values + [np.nan], equal_nan=True)


@pytest.mark.parametrize('smooth',[False,True])
def test_heldout_scenes_cannot_reconstruct_development_days(smooth):
    dates = pd.date_range('2020-12-25','2021-01-06')
    observations = pd.to_datetime(['2020-12-25','2020-12-28','2020-12-30','2021-01-02','2021-01-06'])
    stack = xr.DataArray(np.asarray([.2,.4,.3,.5,.6])[:,None,None],dims=('time','y','x'),
                         coords={'time':observations,'y':[0.0],'x':[0.0]})
    changed = stack.copy(deep=True)
    changed.loc[dict(time=slice('2021-01-01',None))] = 999.0
    first = ssebop_api.reconstruct_scene_series(stack,dates,32,'2020-12-31',gapfill=smooth,min_samples=2)
    second = ssebop_api.reconstruct_scene_series(changed,dates,32,'2020-12-31',gapfill=smooth,min_samples=2)
    xr.testing.assert_equal(first.sel(time=slice(None,'2020-12-31')),second.sel(time=slice(None,'2020-12-31')))
    assert np.isnan(first.sel(time='2020-12-31')).all()  # No cross-boundary interpolation.
    assert float(first.sel(time='2021-01-02').item()) == pytest.approx(.5)
