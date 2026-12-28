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


GEOTIFF_REFUSALS = {
    "no_depths": "layer_bottoms_mm",
    "layer_count": "layer count disagrees",
    "single_file": "A GeoTIFF holds one hydraulic property",
    "two_files": "more than one file for soil_porosity",
    "two_geotiffs": "more than one file for soil_porosity",
    "stated_units": "requires units",
    "range": "Invalid hydraulic values",
    "no_crs": "requires CRS metadata",
}


@pytest.mark.parametrize("defect", sorted(GEOTIFF_REFUSALS))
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
    elif defect == "two_geotiffs":
        (folder / "soil_porosity.tiff").write_bytes((folder / "soil_porosity.tif").read_bytes())
    with pytest.raises(ValueError, match=GEOTIFF_REFUSALS[defect]):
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


PROFILE_REFUSALS = {
    "column": "lacks the columns: conductivity_sat",
    "semicolons": "commas between the columns",
    "empty_cell": "finite number in every cell",
    "text": "finite number in every cell",
    "infinite": "finite number in every cell",
    "infinite_depth": "finite number in every cell",
    "no_rows": "one row per layer",
    "depths": "differs from the layer_bottom_mm column",
    "order": "increas",
    "range": "Invalid hydraulic values",
}


@pytest.mark.parametrize("defect", sorted(PROFILE_REFUSALS))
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
    elif defect == "infinite":
        # A value that a number parser accepts and that no soil can have.
        rows[1] = "400.0,0.45,0.12,0.18,4.0,inf"
    elif defect == "infinite_depth":
        rows[1] = "inf,0.45,0.12,0.18,4.0,8.0"
    elif defect == "semicolons":
        # A spreadsheet of a region with decimal commas writes this form.
        header = header.replace(",", ";")
        rows = [row.replace(",", ";").replace(".", ",") for row in rows]
    elif defect == "no_rows":
        rows = []
    elif defect == "depths":
        args.soil_layer_bottoms_mm = [100.0, 500.0]
    elif defect == "order":
        rows = rows[::-1]
    elif defect == "range":
        rows[0] = "100.0,45,12,18,4.0,8.0"
    args.soil_file = str(write_profile(tmp_path / "profile.csv", rows, header))

    with pytest.raises(ValueError, match=PROFILE_REFUSALS[defect]):
        load_custom(args, grid)


def test_custom_soil_profile_table_from_a_spreadsheet_is_read(tmp_path):
    """A byte-order mark, spaces around the names and further columns do not change the profile."""
    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    # The mark stands before the first name that the reader needs.
    header = PROFILE_HEADER.replace(",", " , ") + " , note"
    rows = [
        ",".join([*(str(v) for v in [bottom, *DEMO_VALUES.values()]), "measured"])
        for bottom in DEMO_BOTTOMS
    ]
    path = tmp_path / "profile.csv"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbflayer_bottom_mm")
    args.soil_file = str(path)

    assert_same_soil(load_custom(args, grid), reference)
    # Text in another encoding is refused with the way out.
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-16")
    with pytest.raises(ValueError, match="Save it as CSV in UTF-8"):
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


@pytest.mark.parametrize("form", ["geotiff", "geotiff_capitals", "profile"])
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
    if form.startswith("geotiff"):
        args = _build_args({"extent": extent, "sm_res": 0.01})
        suffix = ".TIF" if form == "geotiff_capitals" else ".tif"
        write_geotiffs(tmp_path / "own", _build_target_grid(args), suffix=suffix)
        own = dict(soil_input_dir=str(tmp_path / "own"), soil_layer_bottoms_mm=DEMO_BOTTOMS)
        files = sorted(path for path in (tmp_path / "own").iterdir())
        assert [path.name for path in files] == sorted(f"soil_{name}{suffix}" for name in DEMO_VALUES)
        # Files of the folder that the reader does not read.
        (tmp_path / "own" / "elevation.tif").write_bytes(b"another raster")
        (tmp_path / "own" / "notes.nc").write_bytes(b"")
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
    recorded = {Path(entry["path"]) for entry in manifest["inputs"]}
    assert {path.name for path in files} <= {path.name for path in recorded}
    # Of a folder of own soil, the manifest names the files that were read and no other.
    assert {path.name for path in recorded if path.parent == tmp_path / "own"} == (
        {path.name for path in files} if form.startswith("geotiff") else set()
    )



# A soil that differs by layer, by row and by column, so that an exchange of
# bands, a raster read upside down or an interpolation shows in the values.
PATTERN_EXTENT = [148.0, -35.06, 148.06, -35.0]


def pattern(name, layer, lat, lon):
    row = (np.asarray(lat, dtype=float) + 35.0) / -0.06
    column = (np.asarray(lon, dtype=float) - 148.0) / 0.06
    return DEMO_VALUES[name] * (1.0 + 0.10 * layer + 0.04 * row + 0.02 * column)


def pattern_context(tmp_path):
    args = _build_args({"extent": PATTERN_EXTENT, "sm_res": 0.01, "soil_source": "custom"})
    args.soil_input_dir, args.soil_layer_bottoms_mm = str(tmp_path / "tiff"), DEMO_BOTTOMS
    grid = _build_target_grid(args)
    assert (grid.latitudes.size, grid.longitudes.size) == (6, 6)
    expected = {
        name: np.stack(
            [pattern(name, layer, grid.latitudes[:, None], grid.longitudes[None, :]) for layer in (0, 1)]
        ).astype("float32")
        for name in DEMO_VALUES
    }
    return args, grid, expected


def write_pattern_geotiffs(folder, grid, *, south_up=False, shift=0.0, missing=None, margin=0, finer=1):
    """GeoTIFFs of the pattern on the model grid, or moved east by a share of one square.

    `margin` adds squares of the grid on every side, and `finer` divides every
    square of the grid into that many squares of the raster in each direction.
    `missing` names a layer, a row and a column of the model grid.
    """
    from rasterio.transform import Affine

    folder.mkdir(parents=True, exist_ok=True)
    lat, lon = np.sort(grid.latitudes.astype(float)), np.sort(grid.longitudes.astype(float))
    dy, dx = lat[1] - lat[0], lon[1] - lon[0]
    count_y, count_x = (lat.size + 2 * margin) * finer, (lon.size + 2 * margin) * finer
    south_edge, west_edge = lat[0] - dy / 2 - margin * dy, lon[0] - dx / 2 - margin * dx
    dy, dx = dy / finer, dx / finer
    lat = south_edge + dy * (np.arange(count_y) + 0.5)
    lon = west_edge + dx * (np.arange(count_x) + 0.5)
    if missing is not None:
        # The model grid runs from north to south, as the raster does unless `south_up` is set.
        assert finer == 1 and not south_up
        missing = (missing[0], missing[1] + margin, missing[2] + margin)
    west = lon[0] - dx / 2 + shift * dx
    if south_up:
        rows, transform = lat, Affine(dx, 0.0, west, 0.0, dy, lat[0] - dy / 2)
    else:
        rows, transform = lat[::-1], Affine(dx, 0.0, west, 0.0, -dy, lat[-1] + dy / 2)
    columns = lon + shift * dx
    for name in DEMO_VALUES:
        data = np.stack(
            [pattern(name, layer, rows[:, None], columns[None, :]) for layer in (0, 1)]
        ).astype("float32")
        options = {}
        if missing is not None:
            options["nodata"] = -9999.0
            if name == "porosity":
                data[missing] = -9999.0
        with rasterio.open(
            folder / f"soil_{name}.tif", "w", driver="GTiff", height=rows.size, width=columns.size,
            count=2, dtype="float32", crs="EPSG:4326", transform=transform, **options,
        ) as dst:
            dst.write(data)


@pytest.mark.parametrize("south_up", [False, True])
def test_custom_soil_geotiffs_on_the_model_grid_are_taken_as_they_are(tmp_path, south_up):
    """Bands are layers from the top, and rows and columns keep their places, whichever way the raster runs."""
    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, south_up=south_up)

    result = load_custom(args, grid)

    for name in DEMO_VALUES:
        actual = result.arrays[name]
        assert actual.dims == ("layer", "lat", "lon")
        np.testing.assert_array_equal(actual["lat"].values, grid.latitudes)
        np.testing.assert_array_equal(actual["lon"].values, grid.longitudes)
        # No interpolation: the values are the stored numbers themselves.
        np.testing.assert_array_equal(actual.values, expected[name])
        # The array describes itself on the model grid, also where the file ran from south to north.
        assert actual.rio.crs == grid.template.rio.crs
        assert tuple(actual.rio.transform())[:6] == pytest.approx(tuple(grid.template.rio.transform())[:6])


def test_custom_soil_geotiff_missing_value_stays_within_its_square(tmp_path):
    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, missing=(0, 2, 3))

    result = load_custom(args, grid)

    for name in DEMO_VALUES:
        values = result.arrays[name].values
        absent = ~np.isfinite(values)
        # A square without one property has no soil, in that layer and nowhere else.
        assert absent.sum() == 1 and absent[0, 2, 3]
        np.testing.assert_array_equal(values[~absent], expected[name][~absent])


def test_custom_soil_geotiffs_beside_the_model_grid_are_resampled(tmp_path):
    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, shift=0.25)

    result = load_custom(args, grid)

    for name in DEMO_VALUES:
        values = result.arrays[name].values
        # Taken as they are, the values would be those of places a quarter of a square to the east.
        moved = np.stack(
            [pattern(name, layer, grid.latitudes[:, None], grid.longitudes[None, :] + 0.0025) for layer in (0, 1)]
        )
        inner = (slice(None), slice(None), slice(1, -1))
        assert np.abs(values[inner] - moved[inner]).min() > 2e-5 * DEMO_VALUES[name]
        # Bilinear resampling returns a field that is linear in space at the places of the grid.
        np.testing.assert_allclose(values[inner], expected[name][inner], rtol=2e-6)


def test_custom_soil_source_files_are_the_files_that_are_read(tmp_path):
    from pysweb.soil.custom import source_files

    args, grid = context(tmp_path)
    folder = tmp_path / "tiff"
    write_geotiffs(folder, grid, suffix=".TIFF")
    (folder / "elevation.tif").write_bytes(b"another raster")
    (folder / "soil_porosity_old.tif").write_bytes(b"an earlier version")

    assert sorted(path.name for path in source_files(soil_input_dir=str(folder))) == sorted(
        f"soil_{name}.TIFF" for name in DEMO_VALUES
    )
    assert source_files(soil_file=str(tmp_path / "profile.csv")) == [tmp_path / "profile.csv"]
    assert source_files() == []
    # A property without a file is left out of the list; the reader reports it.
    incomplete = tmp_path / "incomplete"
    write_geotiffs(incomplete, grid)
    (incomplete / "soil_b_coefficient.tif").unlink()
    assert len(source_files(soil_input_dir=str(incomplete))) == 4
    assert source_files(soil_input_dir=str(tmp_path / "no_such_folder")) == []
    # The reader takes the same files.
    args.soil_file, args.soil_input_dir, args.soil_layer_bottoms_mm = None, str(folder), DEMO_BOTTOMS
    assert_same_soil(load_custom(args, grid), load_custom(context(tmp_path / "again")[0], grid))


def test_custom_soil_geotiff_of_a_larger_area_is_read_for_the_grid_alone(tmp_path):
    """A raster of a region gives the same soil, and only its part around the grid enters memory."""
    from pysweb.soil.custom import _read_geotiff

    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, margin=40, missing=(0, 2, 3))
    with rasterio.open(tmp_path / "tiff" / "soil_porosity.tif") as raster:
        assert (raster.height, raster.width) == (86, 86)

    read = _read_geotiff(tmp_path / "tiff" / "soil_porosity.tif", "porosity", grid)
    # 6 squares of the grid and a margin of 3 on each side, with one more for rounding.
    assert read.sizes["y"] <= 14 and read.sizes["x"] <= 14

    result = load_custom(args, grid)
    for name in DEMO_VALUES:
        values = result.arrays[name].values
        absent = ~np.isfinite(values)
        assert absent.sum() == 1 and absent[0, 2, 3]
        np.testing.assert_array_equal(values[~absent], expected[name][~absent])


def test_custom_soil_geotiff_of_a_larger_area_beside_the_grid_is_resampled(tmp_path):
    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, margin=10, shift=0.25)

    result = load_custom(args, grid)

    for name in DEMO_VALUES:
        # The raster reaches beyond the grid, so every place of the grid is interpolated.
        np.testing.assert_allclose(result.arrays[name].values, expected[name], rtol=2e-6)


def test_custom_soil_geotiff_with_finer_squares_is_resampled(tmp_path):
    """Squares of a third of the spacing share their centres with the grid and are still no part of it."""
    from pysweb.soil.custom import _on_model_grid, _read_geotiff

    args, grid, expected = pattern_context(tmp_path)
    write_pattern_geotiffs(tmp_path / "tiff", grid, margin=2, finer=3)

    read = _read_geotiff(tmp_path / "tiff" / "soil_porosity.tif", "porosity", grid)
    assert _on_model_grid(read, grid) is None
    # On the grid itself, the same function places the raster.
    write_pattern_geotiffs(tmp_path / "same", grid, margin=2)
    assert _on_model_grid(_read_geotiff(tmp_path / "same" / "soil_porosity.tif", "porosity", grid), grid) is not None

    result = load_custom(args, grid)
    for name in DEMO_VALUES:
        np.testing.assert_allclose(result.arrays[name].values, expected[name], rtol=2e-6)


def test_custom_soil_geotiff_away_from_the_grid_is_refused(tmp_path):
    from rasterio.transform import from_origin

    args, grid = context(tmp_path)
    # A raster of the same size, 2 degrees to the east.
    write_geotiffs(tmp_path / "tiff", grid, transform=from_origin(150.0, -35.0, 0.01, 0.01))
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    with pytest.raises(ValueError, match="does not cover the model grid"):
        load_custom(args, grid)


def test_custom_soil_geotiff_in_another_coordinate_system_is_put_on_the_grid(tmp_path):
    """A raster in UTM covers a grid in degrees; its part around the grid is found through the coordinate systems."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    args, grid = context(tmp_path)
    reference = load_custom(args, grid)
    west, south, east, north = transform_bounds("EPSG:4326", "EPSG:32755", 147.9, -35.1, 148.1, -34.9)
    shape = (int((north - south) // 100) + 1, int((east - west) // 100) + 1)
    write_geotiffs(tmp_path / "tiff", grid, transform=from_origin(west, north, 100.0, 100.0), shape=shape,
                   crs="EPSG:32755")
    args.soil_file, args.soil_input_dir = None, str(tmp_path / "tiff")
    args.soil_layer_bottoms_mm = DEMO_BOTTOMS

    assert shape[0] > 200 and shape[1] > 170
    assert_same_soil(load_custom(args, grid), reference)

