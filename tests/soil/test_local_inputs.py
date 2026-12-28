"""
Script: test_local_inputs.py
Objective: Exercise local soil adapters using real NetCDF, GeoTIFF and CSV files.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-09-12
Last updated: 2026-12-28
Inputs: Synthetic hydraulic NetCDFs, GeoTIFFs and profile tables, MLConstraints GeoTIFFs and target-grid fixtures.
Outputs: Regression assertions.
Usage: python -m pytest tests/soil/test_local_inputs.py
Dependencies: numpy, pytest, rasterio, xarray; pysweb
"""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import rasterio
import xarray as xr
from pysweb.demo import prepare_demo
from pysweb.swb.preprocess import (
    _build_args,
    _build_target_grid,
    _reproject_to_template,
)
from pysweb.soil.api import load_soil_properties
from pysweb.soil import mlcons


def context(tmp_path):
    extent = prepare_demo(tmp_path)
    args = _build_args(
        {
            "extent": extent,
            "sm_res": 0.01,
            "soil_file": str(tmp_path / "custom_soil.nc"),
            "soil_source": "custom",
        }
    )
    return args, _build_target_grid(args)


@pytest.mark.parametrize("defect", ["units", "depths", "crs", "range"])
def test_custom_soil_rejects_invalid_contract(tmp_path, defect):
    args, grid = context(tmp_path)
    with xr.open_dataset(args.soil_file, decode_coords="all") as source:
        ds = source.load()
    if defect == "units":
        ds.porosity.attrs["units"] = "percent"
    elif defect == "depths":
        ds.porosity.attrs["layer_bottoms_mm"] = [100.0, 50.0]
    elif defect == "crs":
        ds = ds.drop_vars("spatial_ref")
        for da in ds.data_vars.values():
            da.encoding.pop("grid_mapping", None)
    else:
        ds["wilting_point"][:] = 0.8
    ds.to_netcdf(args.soil_file)
    with pytest.raises(ValueError):
        load_soil_properties(
            soil_source="custom",
            args=args,
            grid=grid,
            reproject_to_template=_reproject_to_template,
        )


def test_mlcons_rasters_use_canonical_soil_contract(tmp_path):
    args, grid = context(tmp_path)
    source = tmp_path / "mlcons"
    source.mkdir()
    for name, filename in mlcons._MLCONS_SOIL_FILES.items():
        value = {"clay": 25.0, "sand": 40.0, "organic_carbon": 2.0}[name]
        with rasterio.open(
            source / filename,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=4,
            dtype="float32",
            crs="EPSG:4326",
            transform=grid.template.rio.transform(),
        ) as dst:
            dst.write(np.full((4, 2, 2), value, dtype="float32"))
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    args.soil_mlcons_dir = str(source)
    args.output_dir = str(tmp_path / "prepared")
    result = load_soil_properties(
        soil_source="mlcons",
        args=args,
        grid=grid,
        reproject_to_template=_reproject_to_template,
    )
    np.testing.assert_equal(result.layer_bottoms_mm, [150, 300, 600, 1000])
    assert set(result.arrays) == {
        "porosity",
        "wilting_point",
        "available_water_capacity",
        "b_coefficient",
        "conductivity_sat",
    }
    for da in result.arrays.values():
        assert da.shape == (4, 2, 2)
        assert np.isfinite(da).all()
        assert da.attrs["soil_backend"] == "mlcons"
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


# The synthetic soil of the demo: two layers that end at 100 and 400 mm.
DEMO_BOTTOMS = [100.0, 400.0]
DEMO_VALUES = {
    "porosity": 0.45,
    "wilting_point": 0.12,
    "available_water_capacity": 0.18,
    "b_coefficient": 4.0,
    "conductivity_sat": 8.0,
}
PROFILE_HEADER = "layer_bottom_mm," + ",".join(DEMO_VALUES)


def load_custom(args, grid):
    return load_soil_properties(
        soil_source="custom",
        args=args,
        grid=grid,
        reproject_to_template=_reproject_to_template,
    )


def write_geotiffs(folder, grid, *, values=DEMO_VALUES, transform=None, shape=None, units=None,
                   dtype="float32", scale=None, suffix=".tif", crs="EPSG:4326"):
    """Write one GeoTIFF per hydraulic property; band 1 is the top layer."""
    folder.mkdir(parents=True, exist_ok=True)
    height, width = shape or (grid.latitudes.size, grid.longitudes.size)
    for name, value in values.items():
        stored = value / scale if scale else value
        with rasterio.open(
            folder / f"soil_{name}{suffix}",
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=len(DEMO_BOTTOMS),
            dtype=dtype,
            crs=crs,
            transform=transform or grid.template.rio.transform(),
        ) as dst:
            dst.write(np.full((len(DEMO_BOTTOMS), height, width), stored, dtype=dtype))
            if scale:
                dst.scales = (scale,) * len(DEMO_BOTTOMS)
            if units and name in units:
                dst.units = (units[name],) * len(DEMO_BOTTOMS)


def write_profile(path, rows=None, header=PROFILE_HEADER):
    rows = rows if rows is not None else [
        ",".join(str(v) for v in [bottom, *DEMO_VALUES.values()]) for bottom in DEMO_BOTTOMS
    ]
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def assert_same_soil(result, reference):
    np.testing.assert_array_equal(result.layer_bottoms_mm, reference.layer_bottoms_mm)
    assert set(result.arrays) == set(reference.arrays)
    for name, expected in reference.arrays.items():
        actual = result.arrays[name]
        assert actual.name == expected.name == name
        assert actual.dims == expected.dims
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual.values, expected.values, rtol=0, atol=1e-7)
        for dim in expected.dims:
            np.testing.assert_array_equal(actual[dim].values, expected[dim].values)
        np.testing.assert_array_equal(actual.layer_depth.values, expected.layer_depth.values)
        assert actual.attrs["units"] == expected.attrs["units"]
        assert actual.attrs["layer_bottoms_mm"] == expected.attrs["layer_bottoms_mm"]
        assert actual.attrs["soil_backend"] == "custom"


def test_custom_soil_geotiffs_equal_the_netcdf(tmp_path):
    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    write_geotiffs(tmp_path / "tiff", grid)
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    result = load_custom(args, grid)

    assert_same_soil(result, reference)
    assert result.arrays["porosity"].attrs["soil_source"] == str((tmp_path / "tiff").resolve())


def test_custom_soil_geotiffs_on_another_grid_are_resampled(tmp_path):
    from rasterio.transform import from_origin

    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    # A coarser grid that covers the target grid with a margin.
    write_geotiffs(tmp_path / "tiff", grid, transform=from_origin(147.9, -34.9, 0.05, 0.05), shape=(6, 6),
                   suffix=".tiff")
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    assert_same_soil(load_custom(args, grid), reference)


def test_custom_soil_geotiffs_with_a_scale_are_read_as_physical_values(tmp_path):
    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    # Whole numbers with a scale of 0.01, as products often store fractions.
    write_geotiffs(tmp_path / "tiff", grid, dtype="int16", scale=0.01)
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    assert_same_soil(load_custom(args, grid), reference)


def test_custom_soil_profile_table_equals_the_netcdf(tmp_path):
    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    args.soil_file = str(write_profile(tmp_path / "profile.csv"))

    result = load_custom(args, grid)

    assert_same_soil(result, reference)
    assert "one profile table" in result.arrays["porosity"].attrs["soil_spatial_support"]
    # Layer bottoms stated a second time have to agree with the table.
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS
    assert_same_soil(load_custom(args, grid), reference)


@pytest.mark.parametrize(
    "defect",
    ["no_depths", "layer_count", "single_file", "two_files", "stated_units", "range", "no_crs"],
)
def test_custom_soil_geotiffs_reject_an_invalid_contract(tmp_path, defect):
    args, grid = context(tmp_path)
    folder = tmp_path / "tiff"
    values = dict(DEMO_VALUES, porosity=45.0) if defect == "range" else DEMO_VALUES
    units = {"porosity": "percent"} if defect == "stated_units" else None
    write_geotiffs(folder, grid, values=values, units=units, crs=None if defect == "no_crs" else "EPSG:4326")
    args.soil_file, args.soil_input_dir = None, str(folder)
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS
    if defect == "no_depths":
        # A GeoTIFF states no layer depths, and the five default layers are never assumed.
        args.soil_layer_bottoms_mm = None
    elif defect == "layer_count":
        args.soil_layer_bottoms_mm = [100.0, 400.0, 900.0]
    elif defect == "single_file":
        args.soil_file, args.soil_input_dir = str(folder / "soil_porosity.tif"), None
    elif defect == "two_files":
        (folder / "soil_porosity.nc").write_bytes(b"")
    with pytest.raises(ValueError):
        load_custom(args, grid)


def test_custom_soil_geotiffs_accept_the_units_of_the_contract(tmp_path):
    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    write_geotiffs(tmp_path / "tiff", grid,
                   units={"porosity": "m3 m-3", "b_coefficient": "1", "conductivity_sat": "mm day-1"})
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    assert_same_soil(load_custom(args, grid), reference)


def test_custom_soil_folder_reports_a_missing_property(tmp_path):
    args, grid = context(tmp_path)
    write_geotiffs(tmp_path / "tiff", grid)
    (tmp_path / "tiff" / "soil_conductivity_sat.tif").unlink()
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    with pytest.raises(FileNotFoundError, match="soil_conductivity_sat"):
        load_custom(args, grid)


@pytest.mark.parametrize("defect", ["column", "empty_cell", "text", "no_rows", "depths", "order", "range"])
def test_custom_soil_profile_table_rejects_an_invalid_contract(tmp_path, defect):
    args, grid = context(tmp_path)
    rows = [",".join(str(v) for v in [bottom, *DEMO_VALUES.values()]) for bottom in DEMO_BOTTOMS]
    header = PROFILE_HEADER
    if defect == "column":
        header = header.replace("conductivity_sat", "ksat")
    elif defect == "empty_cell":
        rows[1] = "400.0,0.45,0.12,,4.0,8.0"
    elif defect == "text":
        rows[0] = "100.0,0.45,high,0.18,4.0,8.0"
    elif defect == "no_rows":
        rows = []
    elif defect == "depths":
        args.soil_layer_bottoms_mm = [100.0, 500.0]
    elif defect == "order":
        rows = rows[::-1]
    elif defect == "range":
        rows[0] = "100.0,45,12,18,4.0,8.0"
    args.soil_file = str(write_profile(tmp_path / "profile.csv", rows, header))

    with pytest.raises(ValueError):
        load_custom(args, grid)


def test_custom_soil_profile_table_keeps_each_layer(tmp_path):
    args, grid = context(tmp_path)
    rows = ["50,0.50,0.10,0.20,3.5,20", "300,0.45,0.15,0.18,5.0,6", "1000,0.40,0.20,0.12,8.0,1.5"]
    args.soil_file = str(write_profile(tmp_path / "profile.csv", rows))

    result = load_custom(args, grid)

    np.testing.assert_array_equal(result.layer_bottoms_mm, [50, 300, 1000])
    for name, column in zip(DEMO_VALUES, range(1, 6)):
        expected = [float(row.split(",")[column]) for row in rows]
        assert result.arrays[name].shape == (3, grid.latitudes.size, grid.longitudes.size)
        for layer, value in enumerate(expected):
            np.testing.assert_allclose(result.arrays[name].values[layer], value, rtol=0, atol=1e-6)


@pytest.mark.parametrize("form", ["geotiff", "profile"])
def test_preprocessing_with_own_soil_files_equals_the_netcdf_and_records_them(tmp_path, form):
    from pysweb.swb.preprocess import preprocess_inputs

    extent = prepare_demo(tmp_path / "source")
    common = dict(
        start_date="2024-01-01", end_date="2024-01-14", extent=extent, sm_res=0.01,
        rain_file=str(tmp_path / "source/rain.nc"), rain_var="precipitation",
        et_file=str(tmp_path / "source/et.nc"), et_var="ET", transpiration_var="E_t",
        soil_source="custom", skip_reference_ssm=True,
    )
    preprocess_inputs(**common, soil_file=str(tmp_path / "source/custom_soil.nc"),
                      output_dir=str(tmp_path / "from_netcdf"))
    if form == "geotiff":
        args = _build_args({"extent": extent, "sm_res": 0.01})
        write_geotiffs(tmp_path / "own", _build_target_grid(args))
        own = dict(soil_input_dir=str(tmp_path / "own"), soil_layer_bottoms_mm=DEMO_BOTTOMS)
        files = sorted((tmp_path / "own").glob("*.tif"))
        assert len(files) == 5
    else:
        files = [write_profile(tmp_path / "own_profile.csv")]
        own = dict(soil_file=str(files[0]))
    preprocess_inputs(**common, **own, output_dir=str(tmp_path / "from_own"))

    for name in DEMO_VALUES:
        with xr.open_dataset(tmp_path / "from_netcdf" / f"soil_{name}.nc") as expected, \
                xr.open_dataset(tmp_path / "from_own" / f"soil_{name}.nc") as actual:
            np.testing.assert_allclose(actual[name].values, expected[name].values, rtol=0, atol=1e-7)
            assert actual[name].attrs["layer_bottoms_mm"] == pytest.approx(DEMO_BOTTOMS)
    # Every soil file that was read is listed in the manifest with its checksum.
    manifest = json.loads(
        (tmp_path / "from_own" / "preprocess_20240101_20240114.manifest.json").read_text()
    )
    recorded = {Path(entry["path"]).name for entry in manifest["inputs"]}
    assert {path.name for path in files} <= recorded
