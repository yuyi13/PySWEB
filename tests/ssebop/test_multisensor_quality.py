#!/usr/bin/env python3
"""
Script: test_multisensor_quality.py
Objective: Check sensor-specific band mappings, unused cirrus bits and Landsat 7 dropped-pixel handling.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2026-12-11
Inputs: Independently specified Collection 2 bit-field fixtures.
Outputs: pytest assertions.
Usage: pytest tests/ssebop/test_multisensor_quality.py
Dependencies: numpy, pytest, pysweb.
"""
import numpy as np
import pytest
import rasterio
import xarray as xr
from pysweb.ssebop.quality import convert_landsat_reflectance, landsat_c2_qa_mask, landsat_c2_l2_bands


def test_sensor_bands_and_unused_bit():
    for sensor in ('LT05','LE07'):
        assert landsat_c2_l2_bands(sensor)==('ST_B6','SR_B3','SR_B4')
        assert landsat_c2_qa_mask([64,68,72,192],[0,0,0,0],sensor=sensor).tolist()==[True,True,False,False]
    for sensor in ('LC08','LC09'):
        assert landsat_c2_l2_bands(sensor)==('ST_B10','SR_B4','SR_B5')
        assert landsat_c2_qa_mask([64,68],[0,0],sensor=sensor).tolist()==[True,False]
    assert not landsat_c2_qa_mask([64],[512],sensor='LE07').item()
    with pytest.raises(ValueError,match='Unsupported'):
        landsat_c2_qa_mask([64],[0],sensor='unknown')


@pytest.mark.parametrize("sensor", ["LT05", "LE07", "LC08", "LC09"])
def test_scene_auto_bands_preserve_the_same_physical_signal(sensor, tmp_path, monkeypatch):
    import numpy as np
    import rasterio
    import xarray as xr
    from rasterio.transform import from_origin
    from pysweb.ssebop import api
    path = tmp_path / f"{sensor}_2017-01-01.tif"
    names = list(landsat_c2_l2_bands(sensor)) + ["QA_PIXEL", "QA_RADSAT"]
    values = np.stack([np.full((2,2), v, dtype="uint16") for v in [45000,10000,12000,64,0]])
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=5,
                       dtype="uint16", crs="EPSG:32755", transform=from_origin(430000,6128000,30,30)) as dst:
        dst.write(values); dst.descriptions = names
    template = api.read_geotiff_bands(str(path))[names[0]]
    dt = xr.full_like(template, 8.).expand_dims(dayofyear=[1])
    monkeypatch.setattr(api, "reproject_match", lambda source, match, **kw: source)
    monkeypatch.setattr(api, "tcold_fano_simple_xr", lambda lst, ndvi, dt, **kw: lst - 4.)
    _, etf, ndvi = api.process_landsat_scene(str(path), "auto", "ndvi", "auto", "auto", False, None, dt,
                                           template.rio.crs, str(tmp_path), str(tmp_path), tcold_method="legacy")
    with rasterio.open(etf) as src: np.testing.assert_allclose(src.read(1), .5)
    with rasterio.open(ndvi) as src: np.testing.assert_allclose(src.read(1), .055/.205, rtol=1e-6)


def test_reference_type_mismatch_requires_explicit_conversion():
    import numpy as np
    from pysweb.ssebop.core import et_from_fraction
    with pytest.raises(ValueError, match="differ"):
        et_from_fraction(np.array([.5]), np.array([4.]), fraction_type="alfalfa", reference_type="grass")
    result = et_from_fraction(np.array([.5,np.nan]), np.array([6.,6.]), fraction_type="alfalfa", reference_type="alfalfa")
    np.testing.assert_equal(result, [3.,np.nan])


@pytest.mark.parametrize("sensor", ["LT05", "LE07", "LC08", "LC09"])
def test_cross_sensor_reflectance(sensor):
    red, nir = np.array([0.10]), np.array([0.30])
    for method in (None, "none"):
        r, n = convert_landsat_reflectance(red, nir, sensor, method)
        assert r is red and n is nir
    r, n = convert_landsat_reflectance(red, nir, sensor, "roy2016")
    if sensor in ("LT05", "LE07"):
        np.testing.assert_allclose([r, n], [[0.09657], [0.29506]])
    else:
        assert r is red and n is nir
    from pysweb.ssebop.quality import scene_cross_sensor
    # The method that acts on a sensor is "none" for Landsat 8 and 9, whatever is requested.
    assert scene_cross_sensor(sensor, "roy2016") == ("roy2016" if sensor in ("LT05", "LE07") else "none")
    assert scene_cross_sensor(sensor, None) == scene_cross_sensor(sensor, "none") == "none"
    with pytest.raises(ValueError, match="cross_sensor"):
        convert_landsat_reflectance(red, nir, sensor, "unknown")
    with pytest.raises(ValueError, match="cross_sensor"):
        convert_landsat_reflectance(red, nir, sensor, ["roy2016"])
    with pytest.raises(ValueError, match="sensor"):
        convert_landsat_reflectance(red, nir, "unknown", "none")


@pytest.mark.parametrize("sensor", ["LE07", "LC08"])
def test_cross_sensor_raw_scene(sensor, tmp_path, monkeypatch):
    from pathlib import Path
    from pysweb.ssebop import api
    from tests.ssebop.test_quality import write_scene
    path = tmp_path / f"{sensor}_2017-01-01.tif"
    write_scene(path)
    with rasterio.open(path, "r+") as dst:
        dst.descriptions = (*landsat_c2_l2_bands(sensor), "QA_PIXEL", "QA_RADSAT")
    template = api.read_geotiff_bands(str(path))[landsat_c2_l2_bands(sensor)[0]]
    dt = xr.full_like(template, 8.).expand_dims(dayofyear=[1])
    monkeypatch.setattr(api, "tcold_fano_simple_xr", lambda lst, ndvi, dt, **kw: lst - 4.)
    args = dict(tif_path=str(path), lst_band="auto", ndvi_band="ndvi", red_band="auto", nir_band="auto",
                apply_water_mask=False, water_mask=None, dt_clim=dt, template_crs=template.rio.crs,
                etf_dir=str(tmp_path), ndvi_dir=str(tmp_path), tcold_method="legacy")
    plain, converted = [], []
    for options, outputs in (({}, plain), ({"cross_sensor": "roy2016"}, converted)):
        _, etf, ndvi = api.process_landsat_scene(**args, **options)
        method = options.get("cross_sensor", "none")
        red, nir = .075, .13  # Scaled values of the two clear-pixel digital numbers.
        if sensor == "LE07" and method == "roy2016":
            red, nir = .0061 + .9047 * red, .0412 + .8462 * nir
        with xr.open_dataset(tmp_path / "auxiliary_2017-01-01.nc") as ds:
            # The attribute is written only where a conversion acted: never for Landsat 8, never by default.
            if sensor == "LE07" and method == "roy2016":
                assert ds.attrs["cross_sensor"] == "roy2016"
            else:
                assert "cross_sensor" not in ds.attrs
            for name, expected in (("red_reflectance", red), ("nir_reflectance", nir),
                                   ("ndvi_observed", (nir - red) / (nir + red))):
                np.testing.assert_allclose(ds[name][0, 0], expected, rtol=1e-6)
                assert ds[name].count() == 1
            outputs.extend(ds[name].values.tobytes() for name in sorted(ds.data_vars))
        with rasterio.open(ndvi) as src:
            np.testing.assert_allclose(src.read(1)[0, 0], (nir - red) / (nir + red), rtol=1e-6)
        outputs.extend(Path(p).read_bytes() for p in (etf, ndvi))
    # Generic band names do not identify the sensor: a requested conversion is refused, the default still runs.
    (tmp_path / "generic").mkdir()
    generic = tmp_path / "generic" / f"{sensor}_2017-01-01.tif"
    write_scene(generic)
    with rasterio.open(generic, "r+") as dst:
        dst.descriptions = ("lst", "red", "nir", "QA_PIXEL", "QA_RADSAT")
    named = dict(args, tif_path=str(generic), lst_band="lst", red_band="red", nir_band="nir",
                 etf_dir=str(tmp_path / "generic"), ndvi_dir=str(tmp_path / "generic"))
    with pytest.raises(ValueError, match="Collection 2 band names"):
        api.process_landsat_scene(**named, cross_sensor="roy2016")
    api.process_landsat_scene(**named)
    with pytest.raises(ValueError, match="cross_sensor"):
        api.process_landsat_scene(**args, cross_sensor="unknown")
    if sensor == "LC08":
        assert converted == plain
    else:
        with rasterio.open(path, "r+") as dst:
            dst.set_band_description(2, "ndvi")
        with pytest.raises(ValueError, match="precomputed NDVI"):
            api.process_landsat_scene(**args, cross_sensor="roy2016")
