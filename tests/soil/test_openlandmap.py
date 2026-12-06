#!/usr/bin/env python3
"""
Script: test_openlandmap.py
Objective: Verify the OpenLandMap soil backend owns depth mapping, predictor loading, and hydraulic derivation behavior.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-06
Inputs: Soil backend helpers, fake Earth Engine objects, and in-memory xarray DataArrays.
Outputs: Test assertions.
Usage: python -m pytest tests/soil/test_openlandmap.py
Dependencies: numpy, pytest, xarray; pysweb
"""

from argparse import Namespace
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr


class _FakeInfo:
    def __init__(self, value):
        self._value = value

    def getInfo(self):
        return self._value


class _FakeImage:
    def __init__(self, bands: dict[str, float], image_id: str | None = None):
        self._bands = dict(bands)
        self.image_id = image_id

    def clip(self, region):
        return self

    def bandNames(self):
        return _FakeInfo(list(self._bands))

    def select(self, names):
        return _FakeImage({name: self._bands[name] for name in names}, image_id=self.image_id)

    def toFloat(self):
        return self

    def unmask(self, value=None, sameFootprint=True):
        self.unmask_value = value
        self.unmask_same_footprint = sameFootprint
        return self


class _FakeGeometry:
    @staticmethod
    def Rectangle(coords, **kwargs):
        return tuple(coords)


class _FakeEE:
    Geometry = _FakeGeometry

    @staticmethod
    def Initialize(project=None):
        return None

    @staticmethod
    def Image(image_id):
        raise NotImplementedError


def _grid() -> SimpleNamespace:
    return SimpleNamespace(
        latitudes=np.array([-35.05, -35.15], dtype=float),
        longitudes=np.array([148.05, 148.15], dtype=float),
        lat_dim="lat",
        lon_dim="lon",
    )


def _passthrough_reproject(data, grid, resampling=None):
    return data


def test_openlandmap_depth_mapping_matches_layer_bottoms():
    openlandmap = import_module("pysweb.soil.openlandmap")

    assert openlandmap.OPENLANDMAP_LAYER_SPECS == [
        ("b0", 50.0),
        ("b10", 150.0),
        ("b30", 300.0),
        ("b60", 600.0),
        ("b100", 1000.0),
    ]
    np.testing.assert_allclose(
        openlandmap._build_layer_bottoms_mm(),
        np.array([50.0, 150.0, 300.0, 600.0, 1000.0]),
    )


def test_load_openlandmap_predictors_uses_openlandmap_export_scale(monkeypatch):
    openlandmap = import_module("pysweb.soil.openlandmap")
    recorded_scales = []
    dataset_bands = {
        band_name: idx + 1.0 for idx, (band_name, _) in enumerate(openlandmap.OPENLANDMAP_LAYER_SPECS)
    }

    class FakeEEForOpenLandMap(_FakeEE):
        @staticmethod
        def Image(image_id):
            return _FakeImage(dataset_bands, image_id=image_id)

    def fake_download(image, extent, name, scale_m):
        recorded_scales.append((name, scale_m, image.bandNames().getInfo()))
        return xr.DataArray(
            np.ones((len(openlandmap.OPENLANDMAP_LAYER_SPECS), 1, 1), dtype=np.float32),
            dims=("band", "lat", "lon"),
            coords={
                "band": np.array(
                    [band_name for band_name, _ in openlandmap.OPENLANDMAP_LAYER_SPECS],
                    dtype=object,
                ),
                "lat": np.array([-35.0]),
                "lon": np.array([148.0]),
            },
            name=name,
        )

    monkeypatch.setattr(openlandmap, "ee", FakeEEForOpenLandMap)
    monkeypatch.setattr(openlandmap, "_download_ee_multiband_image", fake_download)

    predictors = openlandmap._load_openlandmap_predictors((148.0, -35.1, 148.1, -35.0), "yiyu-research")

    assert set(predictors) == {"clay", "sand", "soc"}
    assert [scale for _, scale, _ in recorded_scales] == [250.0, 250.0, 250.0]


def test_process_soil_properties_from_openlandmap_returns_five_layers_with_expected_depths():
    openlandmap = import_module("pysweb.soil.openlandmap")
    args = Namespace(dtype="float32")
    band_names = np.array([band_name for band_name, _ in openlandmap.OPENLANDMAP_LAYER_SPECS], dtype=object)
    coords = {
        "band": band_names,
        "lat": np.array([-35.05, -35.15], dtype=float),
        "lon": np.array([148.05, 148.15], dtype=float),
    }
    soil_predictors = {
        "clay": xr.DataArray(np.full((5, 2, 2), 30.0, dtype=np.float32), dims=("band", "lat", "lon"), coords=coords),
        "sand": xr.DataArray(np.full((5, 2, 2), 40.0, dtype=np.float32), dims=("band", "lat", "lon"), coords=coords),
        "soc": xr.DataArray(np.full((5, 2, 2), 10.0, dtype=np.float32), dims=("band", "lat", "lon"), coords=coords),
    }

    soil_arrays = openlandmap.process_soil_properties_from_openlandmap(
        args,
        _grid(),
        soil_predictors,
        reproject_to_template=_passthrough_reproject,
    )

    assert set(soil_arrays) == {
        "porosity",
        "wilting_point",
        "available_water_capacity",
        "b_coefficient",
        "conductivity_sat",
    }
    for da in soil_arrays.values():
        assert da.shape == (5, 2, 2)
        np.testing.assert_allclose(da.coords["layer_depth"].values, openlandmap._build_layer_bottoms_mm())
        assert da.attrs["layer_bottoms_mm"] == openlandmap._build_layer_bottoms_mm().tolist()


@pytest.mark.parametrize(
    ("args", "default_raw_soc"),
    [
        (Namespace(dtype="float32"), 1.0),
        (Namespace(dtype="float32", openlandmap_missing_soc_g_per_kg=15.0), 3.0),
    ],
)
def test_process_soil_properties_fills_missing_soc_with_configured_default(args, default_raw_soc):
    openlandmap = import_module("pysweb.soil.openlandmap")
    band_names = np.array([band_name for band_name, _ in openlandmap.OPENLANDMAP_LAYER_SPECS], dtype=object)
    coords = {
        "band": band_names,
        "lat": np.array([-35.05, -35.15], dtype=float),
        "lon": np.array([148.05, 148.15], dtype=float),
    }
    soc_values = np.full((5, 2, 2), 10.0, dtype=np.float32)
    soc_values[3:, 0, 1] = np.nan
    soil_predictors = {
        "clay": xr.DataArray(np.full((5, 2, 2), 30.0, dtype=np.float32), dims=("band", "lat", "lon"), coords=coords),
        "sand": xr.DataArray(np.full((5, 2, 2), 40.0, dtype=np.float32), dims=("band", "lat", "lon"), coords=coords),
        "soc": xr.DataArray(soc_values, dims=("band", "lat", "lon"), coords=coords),
    }
    expected_soc_values = soc_values.copy()
    expected_soc_values[3:, 0, 1] = default_raw_soc
    expected_predictors = {
        **soil_predictors,
        "soc": xr.DataArray(expected_soc_values, dims=("band", "lat", "lon"), coords=coords),
    }

    soil_arrays = openlandmap.process_soil_properties_from_openlandmap(
        args,
        _grid(),
        soil_predictors,
        reproject_to_template=_passthrough_reproject,
    )
    expected_arrays = openlandmap.process_soil_properties_from_openlandmap(
        args,
        _grid(),
        expected_predictors,
        reproject_to_template=_passthrough_reproject,
    )

    for name, da in soil_arrays.items():
        np.testing.assert_allclose(
            da.isel(layer=slice(3, None), lat=0, lon=1).values,
            expected_arrays[name].isel(layer=slice(3, None), lat=0, lon=1).values,
        )


def test_load_soil_properties_returns_soil_outputs(monkeypatch):
    api = import_module("pysweb.soil.api")
    openlandmap = import_module("pysweb.soil.openlandmap")
    grid = _grid()
    args = Namespace(
        extent=[148.0, -35.2, 148.2, -35.0],
        gee_project="yiyu-research",
        dtype="float32",
    )
    expected_arrays = {
        "porosity": xr.DataArray(
            np.full((5, 2, 2), 0.45, dtype=np.float32),
            dims=("layer", "lat", "lon"),
            coords={
                "layer": np.array([1, 2, 3, 4, 5], dtype=int),
                "lat": grid.latitudes,
                "lon": grid.longitudes,
            },
            name="porosity",
        )
    }
    recorded = {}

    grid.crs = "EPSG:4326"
    grid.template = xr.DataArray(np.zeros((2,2)),dims=("y","x"),coords={"y":grid.latitudes,"x":grid.longitudes}).rio.write_crs(grid.crs)

    def fake_load_predictors(extent, gee_project, cache_dir=None):
        recorded["extent"] = extent
        recorded["gee_project"] = gee_project
        return {"clay": "clay", "sand": "sand", "soc": "soc"}

    def fake_process(args, grid, soil_predictors, *, reproject_to_template):
        recorded["args"] = args
        recorded["grid"] = grid
        recorded["soil_predictors"] = soil_predictors
        recorded["reproject_to_template"] = reproject_to_template
        return expected_arrays

    monkeypatch.setattr(openlandmap, "_load_openlandmap_predictors", fake_load_predictors)
    monkeypatch.setattr(openlandmap, "process_soil_properties_from_openlandmap", fake_process)

    result = openlandmap.load_soil_properties(
        args=args,
        grid=grid,
        reproject_to_template=_passthrough_reproject,
    )

    assert isinstance(result, api.SoilOutputs)
    assert result.arrays is expected_arrays
    np.testing.assert_allclose(result.layer_bottoms_mm, openlandmap._build_layer_bottoms_mm())
    assert recorded == {
        "extent": (grid.template.rio.bounds()[0]-.01,grid.template.rio.bounds()[1]-.01,grid.template.rio.bounds()[2]+.01,grid.template.rio.bounds()[3]+.01),
        "gee_project": "yiyu-research",
        "args": args,
        "grid": grid,
        "soil_predictors": {"clay": "clay", "sand": "sand", "soc": "soc"},
        "reproject_to_template": _passthrough_reproject,
    }


@pytest.mark.parametrize(
    'sand,clay,wp,fc,sat,ks_hour',
    [(88., 5., .05, .10, .46, 108.1),
     (40., 20., .14, .28, .46, 15.5),
     (30., 35., .22, .36, .48, 4.3)],
)
def test_hydraulics_match_published_saxton_rawls_table3(sand, clay, wp, fc, sat, ks_hour):
    """Independent rounded benchmarks at 2.5 mass-percent OM, Table 3 (2006)."""
    openlandmap = import_module('pysweb.soil.openlandmap')
    predictors = {
        key: xr.DataArray(np.full((5, 2, 2), value), dims=('band', 'lat', 'lon'))
        for key, value in [('sand', sand), ('clay', clay), ('soc', 2.5 / 1.72 * 10 / 5)]
    }
    arrays = openlandmap.process_soil_properties_from_openlandmap(
        Namespace(dtype='float64'), _grid(), predictors,
        reproject_to_template=_passthrough_reproject,
    )
    np.testing.assert_allclose(arrays['wilting_point'], wp, atol=.006)
    np.testing.assert_allclose(arrays['wilting_point'] + arrays['available_water_capacity'], fc, atol=.006)
    np.testing.assert_allclose(arrays['porosity'], sat, atol=.006)
    np.testing.assert_allclose(arrays['conductivity_sat'] / 24, ks_hour, atol=.15)
    assert arrays['porosity'].attrs['pedotransfer_organic_matter_units'] == 'mass percent'


def test_configured_organic_matter_applicability():
    openlandmap = import_module('pysweb.soil.openlandmap')
    predictors = {key: xr.DataArray(np.full((5,2,2),value), dims=('band','lat','lon'))
                  for key,value in [('sand',40.),('clay',20.),('soc',2.)]}
    predictors['soc'][:,0,0] = 10. / 1.72 * 10. / 5.
    arrays = openlandmap.process_soil_properties_from_openlandmap(
        Namespace(dtype='float64',openlandmap_maximum_om_percent=8.),_grid(),predictors,
        reproject_to_template=_passthrough_reproject)
    for array in arrays.values():
        assert np.isnan(array.values[:,0,0]).all()
        assert np.isfinite(array.values[:,1,1]).all()
        assert array.attrs['maximum_organic_matter_percent']==8.


def _geotiff_bytes(values: np.ndarray, nodata: float) -> bytes:
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    with MemoryFile() as memfile:
        with memfile.open(driver="GTiff", height=values.shape[1], width=values.shape[2], count=values.shape[0],
                          dtype=values.dtype, crs="EPSG:4326", transform=from_origin(148.0, -35.0, 0.002, 0.002),
                          nodata=nodata) as dst:
            dst.write(values)
        return memfile.read()


def test_download_keeps_true_zeros_and_masks_only_the_sentinel(monkeypatch):
    """Regression for the 2026-12-05 fault: zeros became missing, masked cells became 255."""
    openlandmap = import_module("pysweb.soil.openlandmap")
    sentinel = openlandmap.OPENLANDMAP_NODATA_SENTINEL
    values = np.array([[[0.0, 3.0], [sentinel, 21.0]], [[0.0, 0.0], [sentinel, 1.0]]], dtype=np.float32)
    # Earth Engine tags its GeoTIFFs with nodata 0; the reader must ignore the tag.
    raw = _geotiff_bytes(values, nodata=0.0)

    class FakeResponse:
        content = raw
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def raise_for_status(self):
            return None

    class FakeDownloadImage:
        def bandNames(self):
            return _FakeInfo(["b0", "b10"])
        def getDownloadURL(self, params):
            return "https://example.invalid/download"

    monkeypatch.setattr(openlandmap.requests, "get", lambda url, timeout=None: FakeResponse())
    monkeypatch.setattr(openlandmap, "native_projection",
                        lambda image, bands: {"crs": "EPSG:4326", "transform": [0.002, 0, 148.0, 0, -0.002, -35.0],
                                              "bands": bands})
    monkeypatch.setattr(openlandmap, "export_parameters", lambda projection, extent: {})
    monkeypatch.setattr(openlandmap, "verify_native_grid", lambda *args, **kwargs: None)

    da = openlandmap._download_ee_multiband_image(FakeDownloadImage(), (148.0, -35.004, 148.004, -35.0), "soc", 250.0)

    out = da.values
    assert out.dtype == np.float32
    assert np.isnan(out[:, 1, 0]).all()
    np.testing.assert_array_equal(out[0, 0, :], [0.0, 3.0])
    np.testing.assert_array_equal(out[1, 0, :], [0.0, 0.0])
    assert np.isfinite(out).sum() == 6
    assert np.isnan(da.attrs.get("_FillValue", np.nan))


def test_selected_bands_are_unmasked_to_the_explicit_sentinel(monkeypatch):
    openlandmap = import_module("pysweb.soil.openlandmap")
    bands = {name: 1.0 for name, _ in openlandmap.OPENLANDMAP_LAYER_SPECS}

    class FakeEEForSelect(_FakeEE):
        @staticmethod
        def Image(image_id):
            return _FakeImage(bands, image_id=image_id)

    monkeypatch.setattr(openlandmap, "ee", FakeEEForSelect)
    image = openlandmap._select_openlandmap_bands("OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02")
    assert image.unmask_value == openlandmap.OPENLANDMAP_NODATA_SENTINEL
    assert image.unmask_same_footprint is False


def _write_cache(path, key, shape, *, current):
    openlandmap = import_module("pysweb.soil.openlandmap")
    attrs = {"source_asset": openlandmap.OPENLANDMAP_DATASETS[key]}
    if current:
        attrs["openlandmap_encoding"] = openlandmap.OPENLANDMAP_ENCODING
    data = xr.DataArray(np.ones((5, *shape), dtype=np.float32), dims=("band", "y", "x"), name=key, attrs=attrs)
    data.to_dataset().to_netcdf(path)
    return path


def test_only_current_encoding_caches_are_offered_to_offline_stages(tmp_path):
    """A larger legacy cache beside a current one must never be selected (review of 2026-12-06)."""
    openlandmap = import_module("pysweb.soil.openlandmap")
    legacy = _write_cache(tmp_path / "soc_legacycoarse.nc", "soc", (8, 9), current=False)
    fine = _write_cache(tmp_path / "soc_currentfine.nc", "soc", (3, 4), current=True)
    coarse = _write_cache(tmp_path / "soc_currentcoarse.nc", "soc", (6, 7), current=True)
    _write_cache(tmp_path / "clay_current.nc", "clay", (6, 7), current=True)
    (tmp_path / "soc_broken.nc").write_text("not a NetCDF file")

    assert not openlandmap.is_current_predictor_cache(legacy)
    assert openlandmap.is_current_predictor_cache(fine, "soc")
    assert not openlandmap.is_current_predictor_cache(fine, "clay")
    caches = openlandmap.current_predictor_caches(tmp_path, "soc")
    assert sorted(caches) == [(12, fine), (42, coarse)]
    assert max(caches)[1] == coarse
    assert openlandmap.current_predictor_caches(tmp_path, "sand") == []


@pytest.mark.parametrize("key,bad", [("sand", 255.0), ("clay", 255.0), ("soc", -1.0)])
def test_out_of_range_predictor_values_are_rejected(key, bad):
    openlandmap = import_module("pysweb.soil.openlandmap")
    da = xr.DataArray(np.array([[[10.0, bad]]], dtype=np.float32), dims=("band", "y", "x"))
    with pytest.raises(ValueError, match="no-data encoding"):
        openlandmap._check_predictor_range(key, da)
    openlandmap._check_predictor_range(key, da.where(da != bad))


def test_caches_without_the_v2_encoding_are_not_reused(monkeypatch, tmp_path):
    openlandmap = import_module("pysweb.soil.openlandmap")
    extent = (148.0, -35.1, 148.1, -35.0)
    names = np.array([name for name, _ in openlandmap.OPENLANDMAP_LAYER_SPECS], dtype=object)
    # A legacy cache written under the old key, holding the 255 artefact.
    import hashlib, json
    legacy_key = hashlib.sha256(json.dumps({"extent": extent, "assets": openlandmap.OPENLANDMAP_DATASETS},
                                           sort_keys=True).encode()).hexdigest()[:16]
    for key, image_id in openlandmap.OPENLANDMAP_DATASETS.items():
        legacy = xr.DataArray(np.full((5, 1, 1), 255, dtype=np.uint8), dims=("band", "y", "x"),
                              coords={"band": names, "y": [-35.05], "x": [148.05]}, name=key,
                              attrs={"source_asset": image_id})
        legacy.to_dataset().to_netcdf(tmp_path / f"{key}_{legacy_key}.nc")
    downloads = []

    class FakeEEForCache(_FakeEE):
        @staticmethod
        def Image(image_id):
            return _FakeImage({name: 1.0 for name in names}, image_id=image_id)

    def fake_download(image, extent, name, scale_m):
        downloads.append(name)
        da = xr.DataArray(np.full((5, 1, 1), 20.0, dtype=np.float32), dims=("band", "y", "x"),
                          coords={"band": names, "y": [-35.05], "x": [148.05]}, name=name)
        da.attrs["native_projection"] = json.dumps({"crs": "EPSG:4326"})
        return da.rio.write_crs("EPSG:4326")

    monkeypatch.setattr(openlandmap, "ee", FakeEEForCache)
    monkeypatch.setattr(openlandmap, "_download_ee_multiband_image", fake_download)
    predictors = openlandmap._load_openlandmap_predictors(extent, "yiyu-research", cache_dir=tmp_path)

    assert sorted(downloads) == ["openlandmap_clay", "openlandmap_sand", "openlandmap_soc"]
    for key, da in predictors.items():
        assert da.attrs["openlandmap_encoding"] == openlandmap.OPENLANDMAP_ENCODING
        assert float(da.max()) == 20.0
