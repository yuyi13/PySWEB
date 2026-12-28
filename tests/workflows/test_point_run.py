"""
Script: test_point_run.py
Objective: Verify the table of daily series at a point and the run at a point of the workflow: the square that holds the point is taken, its values equal those of the file, and a run of one square equals that square of a larger run.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic output files and synthetic workflow inputs in temporary folders; no network.
Outputs: Test assertions.
Usage: python -m pytest tests/workflows/test_point_run.py
Dependencies: numpy, pandas, pyproj, pytest, rasterio, rioxarray, xarray; pysweb
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Geod, Transformer
from rasterio import Affine

from pysweb import cli
from pysweb.io.provenance import sha256
from pysweb.point_series import extract, locate, read_points, write_point_series, write_points
from pysweb.workflow import load_config, run_config
from tests.io.test_native_grids import raster

DAYS = pd.date_range("2024-01-01", periods=5)


def product(path, kind="utm", shape=(6, 8), stored_transform=True):
    """An output file whose values differ by day, row, column and layer.

    value = day + row / 100 + column / 10000 (+ layer / 10), in single precision.
    """
    rows, columns = shape
    if kind == "utm":
        transform, crs, dims = Affine(30, 0, 498200, 0, -30, 6101800), "EPSG:32632", ("y", "x")
        ys = transform.f + (np.arange(rows) + .5) * transform.e
        xs = transform.c + (np.arange(columns) + .5) * transform.a
    else:
        # Degrees, with rows that run from south to north, as some writers store them.
        transform, crs, dims = Affine(.01, 0, 149.80, 0, .01, -30.30), "EPSG:4326", ("lat", "lon")
        ys = transform.f + (np.arange(rows) + .5) * transform.e
        xs = transform.c + (np.arange(columns) + .5) * transform.a
    place = np.arange(rows)[:, None] / 100 + np.arange(columns)[None, :] / 10000
    daily = (np.arange(len(DAYS))[:, None, None] + place[None]).astype("float32")
    coords = {"time": DAYS, dims[0]: ys, dims[1]: xs, "layer": [1, 2]}
    dataset = xr.Dataset(
        {
            "ET": (("time", *dims), daily, dict(units="mm day-1", long_name="Evapotranspiration")),
            "rzsm_default": (("time", "layer", *dims), np.stack([daily, daily + .1], axis=1), dict(units="m3 m-3")),
            "is_warmup": (("time",), np.array([1, 0, 0, 0, 0], dtype="int8")),
            "soil_porosity": (("layer", *dims), np.stack([place, place + .1]).astype("float32"), dict(units="m3 m-3")),
            "elevation": (dims, (100 + place).astype("float32"), dict(units="m")),
            "layer_bottom": (("layer",), np.array([50., 200.]), dict(units="mm")),
        },
        coords=coords,
    )
    dataset = dataset.rio.set_spatial_dims(x_dim=dims[1], y_dim=dims[0]).rio.write_crs(crs)
    if stored_transform:
        dataset = dataset.rio.write_transform(transform)
    dataset.to_netcdf(path)
    return transform, crs


def place_in_square(transform, crs, row, column, east=.3, north=-.2):
    """Longitude and latitude of a place inside one square, off its centre by shares of the square."""
    x = transform.c + (column + .5 + east) * transform.a
    y = transform.f + (row + .5) * transform.e + north * abs(transform.e)
    return Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)


@pytest.mark.parametrize("kind", ["utm", "degrees"])
def test_table_holds_the_values_of_the_square_that_holds_the_point(tmp_path, kind):
    source = tmp_path / "SWEB_RZSM.nc"
    transform, crs = product(source, kind)
    row, column = 4, 5
    longitude, latitude = place_in_square(transform, crs, row, column)

    written = write_point_series(source, (longitude, latitude), tmp_path / "tables" / "probe.csv")

    table = pd.read_csv(written, dtype={"ET": "float32", "rzsm_default_layer_1": "float32", "rzsm_default_layer_2": "float32"})
    assert list(table.columns) == ["date", "ET", "rzsm_default_layer_1", "rzsm_default_layer_2", "is_warmup"]
    assert list(table["date"]) == [str(day.date()) for day in DAYS]
    expected = (np.arange(5) + row / 100 + column / 10000).astype("float32")
    # The numbers of the file itself, digit for digit.
    np.testing.assert_array_equal(table["ET"].to_numpy(), expected)
    np.testing.assert_array_equal(table["rzsm_default_layer_1"].to_numpy(), expected)
    np.testing.assert_array_equal(table["rzsm_default_layer_2"].to_numpy(), expected + np.float32(.1))
    assert list(table["is_warmup"]) == [1, 0, 0, 0, 0]
    # The text holds the short form of each single-precision number, and no digits of a wider number.
    assert written.read_text().splitlines()[2] == "2024-01-02,1.0405,1.0405,1.1405001,0"

    manifest = json.loads((tmp_path / "tables" / "probe.csv.manifest.json").read_text())
    square = manifest["square"]
    assert (square["row"], square["column"]) == (row, column)
    assert square["size"] == pytest.approx([abs(transform.a), abs(transform.e)])
    centre = (transform.c + (column + .5) * transform.a, transform.f + (row + .5) * transform.e)
    assert square["centre"] == pytest.approx(centre)
    lon_c, lat_c = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*centre)
    assert square["distance_of_the_point_from_the_centre_m"] == pytest.approx(
        Geod(ellps="WGS84").inv(longitude, latitude, lon_c, lat_c)[2], rel=1e-9)
    assert 0 < square["distance_of_the_point_from_the_centre_m"] < 1.5 * abs(transform.a) * (111320 if kind == "degrees" else 1)
    assert manifest["point"] == dict(longitude=longitude, latitude=latitude)
    assert manifest["columns"]["rzsm_default_layer_2"] == dict(units="m3 m-3", layer=2)
    assert manifest["columns"]["ET"] == dict(units="mm day-1", long_name="Evapotranspiration")
    place = row / 100 + column / 10000
    assert manifest["fixed_values"]["soil_porosity"]["values"] == pytest.approx([place, place + .1], abs=1e-6)
    assert manifest["fixed_values"]["soil_porosity"]["layer"] == [1, 2]
    assert manifest["fixed_values"]["elevation"]["values"] == pytest.approx(100 + place, abs=1e-4)
    assert manifest["fixed_values"]["layer_bottom"]["values"] == [50.0, 200.0]
    assert (manifest["days"], manifest["first_day"], manifest["last_day"]) == (5, "2024-01-01", "2024-01-05")
    assert manifest["inputs"][0]["sha256"] == sha256(source)
    assert manifest["output"]["sha256"] == sha256(written)


def test_every_square_is_found_from_a_place_inside_it(tmp_path):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    with xr.open_dataset(source, decode_coords="all") as dataset:
        for row in range(6):
            for column in range(8):
                for east, north in ((-.49, -.49), (.49, .49), (0., 0.)):
                    found = locate(dataset, *place_in_square(transform, crs, row, column, east, north))
                    assert found[:2] == (row, column)


def test_a_point_outside_the_grid_is_refused(tmp_path):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    # Six tenths of a square beyond the last column: nearer to that column than to anything else, and outside it.
    outside = place_in_square(transform, crs, 2, 7, east=.6 + .5)
    with pytest.raises(ValueError, match="lies outside the grid"):
        write_point_series(source, outside, tmp_path / "probe.csv")
    assert not (tmp_path / "probe.csv").exists()
    for point in ((200., 0.), (0., 95.), (float("nan"), 0.)):
        with pytest.raises(ValueError, match="longitude between -180 and 180"):
            write_point_series(source, point, tmp_path / "probe.csv")


def test_a_file_of_one_square_needs_its_stated_spacing(tmp_path):
    with_transform, without = tmp_path / "one.nc", tmp_path / "bare.nc"
    transform, crs = product(with_transform, shape=(1, 1))
    product(without, shape=(1, 1), stored_transform=False)
    inside = place_in_square(transform, crs, 0, 0)

    table = pd.read_csv(write_point_series(with_transform, inside, tmp_path / "one.csv"))
    assert list(table["ET"]) == [0., 1., 2., 3., 4.]
    # One square away: the size of the square decides, and the file states it.
    with pytest.raises(ValueError, match="lies outside the grid"):
        write_point_series(with_transform, place_in_square(transform, crs, 0, 1), tmp_path / "beside.csv")
    with xr.open_dataset(without, decode_coords="all") as dataset:
        assert not any("GeoTransform" in dataset[name].attrs for name in dataset.coords)
        with pytest.raises(ValueError, match="states no spacing"):
            locate(dataset, *inside)


def test_one_square_that_is_no_square_keeps_its_width_and_its_height(tmp_path):
    """A single rectangle of 30 m by 90 m: 40 m to the north is inside, 20 m to the east is outside."""
    transform = Affine(30, 0, 500000, 0, -90, 6100000)
    centre = (500015., 6099955.)
    dataset = xr.Dataset({"ET": (("time", "y", "x"), np.arange(3, dtype="float32").reshape(3, 1, 1))},
                         coords={"time": DAYS[:3], "y": [centre[1]], "x": [centre[0]]})
    dataset.rio.write_crs("EPSG:32632").rio.write_transform(transform).to_netcdf(tmp_path / "rectangle.nc")
    to_degrees = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)
    with xr.open_dataset(tmp_path / "rectangle.nc", decode_coords="all") as stored:
        row, column, square = locate(stored, *to_degrees.transform(centre[0], centre[1] + 40))
        assert (row, column, square["size"]) == (0, 0, [30.0, 90.0])
        with pytest.raises(ValueError, match="lies outside the grid"):
            locate(stored, *to_degrees.transform(centre[0] + 20, centre[1]))


def test_days_are_written_as_dates_whatever_the_hour_of_the_file(tmp_path):
    source = tmp_path / "noon.nc"
    transform, crs = product(source)
    with xr.open_dataset(source, decode_coords="all") as stored:
        noon = stored.load().assign_coords(time=DAYS + pd.Timedelta(hours=12))
    noon.to_netcdf(tmp_path / "noon2.nc")

    table = pd.read_csv(write_point_series(tmp_path / "noon2.nc", place_in_square(transform, crs, 0, 0), tmp_path / "noon.csv"))

    assert list(table["date"]) == [str(day.date()) for day in DAYS]


def test_a_file_without_grid_time_or_coordinate_system_is_refused(tmp_path):
    days = xr.Dataset({"ET": (("time",), np.zeros(3))}, coords={"time": DAYS[:3]})
    with pytest.raises(ValueError, match="has no grid"):
        locate(days, 149., -30.)
    projected = xr.Dataset({"ET": (("time", "y", "x"), np.zeros((3, 2, 2)))},
                           coords={"time": DAYS[:3], "y": [60., 30.], "x": [30., 60.]})
    with pytest.raises(ValueError, match="states no coordinate system"):
        locate(projected, 149., -30.)
    # Longitude and latitude without a stated system are degrees of WGS 84.
    degrees = xr.Dataset({"ET": (("time", "lat", "lon"), np.zeros((3, 2, 2)))},
                         coords={"time": DAYS[:3], "lat": [-30.005, -30.015], "lon": [149.005, 149.015]})
    assert locate(degrees, 149.016, -30.004)[:2] == (0, 1)
    with pytest.raises(ValueError, match="no time dimension"):
        extract(degrees.isel(time=0, drop=True), 0, 0)


def test_named_points_give_one_table_each_and_are_checked_first(tmp_path):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    places = {"probe north": place_in_square(transform, crs, 0, 0), "probe-2": place_in_square(transform, crs, 3, 6)}
    points = tmp_path / "points.csv"
    # A table as a spreadsheet writes it: a byte-order mark, spaces around the names, a further column.
    points.write_text(" name , longitude , latitude , depth\n" + "".join(
        f"{name},{lon!r},{lat!r},10 cm\n" for name, (lon, lat) in places.items()), encoding="utf-8-sig")

    written = write_points(source, points, tmp_path / "tables")

    assert [path.name for path in written] == ["probe north.csv", "probe-2.csv"]
    assert pd.read_csv(written[1])["ET"].iloc[0] == pytest.approx(3 / 100 + 6 / 10000)
    assert json.loads((tmp_path / "tables" / "probe-2.csv.manifest.json").read_text())["point"]["name"] == "probe-2"

    # A point outside the grid stops the call before any table is written.
    lon, lat = place_in_square(transform, crs, 0, 20)
    points.write_text(f"name,longitude,latitude\ninside,{places['probe-2'][0]!r},{places['probe-2'][1]!r}\noutside,{lon!r},{lat!r}\n")
    with pytest.raises(ValueError, match="Point 'outside'.*lies outside the grid"):
        write_points(source, points, tmp_path / "second")
    assert not (tmp_path / "second").exists()


@pytest.mark.parametrize(
    "text, message",
    [
        ("name,longitude\na,149.0\n", "lacks the columns: latitude"),
        ("name;longitude;latitude\na;149,0;-30,0\n", "commas between the columns"),
        ("name,longitude,latitude\na,149.0,\n", "a longitude and a latitude"),
        ("name,longitude,latitude\na,east,-30.0\n", "a longitude and a latitude"),
        ("name,longitude,latitude\n", "one row per point"),
        ("name,longitude,latitude\na,149.0,-30.0\na,149.1,-30.1\n", "names of the points have to differ"),
        ("name,longitude,latitude\nfolder/a,149.0,-30.0\n", "may hold no path"),
        ("name,longitude,latitude\n,149.0,-30.0\n", "may hold no path"),
    ],
)
def test_a_faulty_table_of_points_is_refused(tmp_path, text, message):
    points = tmp_path / "points.csv"
    points.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_points(points)


def test_the_command_writes_one_table_or_one_per_named_point(tmp_path, capsys):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    longitude, latitude = place_in_square(transform, crs, 1, 2)

    assert cli.main(["point", "--input", str(source), "--lon", repr(longitude), "--lat", repr(latitude),
                     "--output", str(tmp_path / "one.csv")]) == 0
    assert f"Wrote {tmp_path / 'one.csv'}" in capsys.readouterr().out
    assert pd.read_csv(tmp_path / "one.csv")["ET"].iloc[1] == pytest.approx(1 + 1 / 100 + 2 / 10000)

    points = tmp_path / "points.csv"
    points.write_text(f"name,longitude,latitude\nA,{longitude!r},{latitude!r}\n")
    assert cli.main(["point", "--input", str(source), "--points", str(points), "--output-dir", str(tmp_path / "many")]) == 0
    assert (tmp_path / "many" / "A.csv").read_bytes() == (tmp_path / "one.csv").read_bytes()

    for arguments in (
        ["--lon", "1", "--lat", "2"],                                        # no output
        ["--lon", "1", "--output", "a.csv"],                                 # no latitude
        ["--points", str(points)],                                           # no folder
        ["--lon", "1", "--lat", "2", "--output", "a.csv", "--points", str(points), "--output-dir", "d"],
        [],
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["point", "--input", str(source), *arguments])
        assert stopped.value.code == 2


# The workflow: a run at a point.

def workflow_inputs(tmp_path):
    """Synthetic inputs of the stages after the ET module, with rain and soil that differ from place to place."""
    base = tmp_path / "native"
    (base / "ssebop").mkdir(parents=True)
    (base / "inputs/met/era5land/stack").mkdir(parents=True)
    grid = raster(np.ones((120, 120)), Affine(30, 0, 498200, 0, -30, 6101800))
    days = pd.date_range("2020-01-01", "2020-01-06")
    rows, columns = np.meshgrid(np.arange(120), np.arange(120), indexing="ij")
    place = xr.DataArray(1. + rows / 1000. + columns / 100000., dims=grid.dims, coords=grid.coords)
    daily = (place.expand_dims(time=days) * xr.DataArray(1 + np.arange(6) / 10., dims="time", coords={"time": days})).transpose("time", "y", "x")
    seb = xr.Dataset({"ET": daily * 2, "E_t": daily * 1.3, "E_s": daily * .7, "ndvi_interp": daily * 0 + .65,
                      "f_t": daily * 0 + .65, "elevation": grid * 100})
    seb.rio.write_crs(grid.rio.crs).rio.write_transform(grid.rio.transform()).to_netcdf(
        base / "ssebop/et_daily_ssebop_2020-01-01_2020-01-06.nc")
    geographic = raster(np.ones((4, 4)), Affine(.008983152841195215, 0, 8.982, 0, -.008983152841195215, 55.064), "EPSG:4326")
    source = geographic.rename({"y": "lat", "x": "lon"}).rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    slope = xr.DataArray(1 + np.arange(16).reshape(4, 4) / 40., dims=source.dims, coords=source.coords)
    rain = (source * slope * 5).expand_dims(time=pd.date_range("2020-01-01", "2020-01-31")).rename("precipitation")
    rain.attrs["units"] = "mm day-1"
    rain.to_netcdf(base / "inputs/met/era5land/stack/precipitation_daily_2020-01-01_2020-01-31.nc")
    fields = {"porosity": (.45, "m3 m-3"), "wilting_point": (.12, "m3 m-3"), "available_water_capacity": (.2, "m3 m-3"),
              "b_coefficient": (4.5, "1"), "conductivity_sat": (8., "mm day-1")}
    soil = xr.Dataset()
    for name, (value, units) in fields.items():
        # Porosity and conductivity change over the area; the other limits stay inside them.
        factor = slope if name in ("porosity", "conductivity_sat") else 1.
        soil[name] = (source * value * (1 + (factor - 1) / 10)).expand_dims(layer=[1, 2])
        soil[name].attrs.update(units=units, layer_bottoms_mm=[50., 200.])
    soil = soil.assign_coords(layer_depth=("layer", [50., 200.])).rio.write_crs("EPSG:4326")
    soil.to_netcdf(base / "inputs/soil.nc")
    # A place inside the square of row 60, column 61.
    x, y = 498200 + 61 * 30 + 11., 6101800 - 60 * 30 - 7.
    return base, Transformer.from_crs(grid.rio.crs, "EPSG:4326", always_xy=True).transform(x, y)


def configuration(tmp_path, base, area):
    path = tmp_path / "run.toml"
    path.write_text(f"""
[run]
name = "native"
root = "{tmp_path}"
start = "2020-01-01"
end = "2020-01-06"
{area}
state_timing = "end"

[soil]
source = "custom"
file = "{base / 'inputs/soil.nc'}"
""")
    return load_config(path)


def test_a_run_at_a_point_covers_the_square_that_holds_it_and_writes_its_table(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]")
    assert config["run"]["point"] == config["run"]["center"] == [longitude, latitude]
    assert config["run"]["chip_size_m"] == 30.0
    plan = run_config(config, ["preprocess", "run"], dry_run=True)
    assert [Path(name).name for name in plan["products"]] == ["SSEBop_ET.nc", "SWEB_RZSM.nc", "point_series.csv"]
    assert not (base / "products").exists()

    run_config(config, ["preprocess", "run"])

    window = json.loads((base / "chip-window.json").read_text())
    assert window["shape"] == [1, 1] and window["size_m"] == 30.0
    assert window["bounds"] == [498200 + 61 * 30, 6101800 - 61 * 30, 498200 + 62 * 30, 6101800 - 60 * 30]
    table = pd.read_csv(base / "products/point_series.csv")
    with xr.open_dataset(base / "products/SWEB_RZSM.nc", decode_coords="all") as result:
        assert (result.sizes["y"], result.sizes["x"]) == (1, 1)
        assert len(table) == result.sizes["time"] == 6
        for name in ("precipitation", "effective_precipitation", "et_forcing", "actual_et_default", "profile_sm_default"):
            np.testing.assert_array_equal(table[name].to_numpy(dtype=result[name].dtype), result[name].values[:, 0, 0])
        for layer in (1, 2):
            np.testing.assert_array_equal(table[f"rzsm_default_layer_{layer}"].to_numpy(dtype="float32"),
                                          result["rzsm_default"].sel(layer=layer).values[:, 0, 0])
        # The requested ET is that of row 60, column 61 of the source, on each day.
        np.testing.assert_allclose(result["et_forcing"].values[:, 0, 0],
                                   2 * (1 + 60 / 1000 + 61 / 100000) * (1 + np.arange(6) / 10), rtol=1e-6)
    manifest = json.loads((base / "products/point_series.csv.manifest.json").read_text())
    assert manifest["point"] == dict(longitude=longitude, latitude=latitude)
    assert manifest["square"]["centre"] == [498200 + 61.5 * 30, 6101800 - 60.5 * 30]
    assert manifest["square"]["distance_of_the_point_from_the_centre_m"] == pytest.approx(np.hypot(4, 8), abs=.05)


def test_a_run_at_a_point_equals_its_square_in_a_run_over_a_larger_area(tmp_path):
    """Columns do not exchange water, so one square alone gives what it gives among its neighbours."""
    base, (longitude, latitude) = workflow_inputs(tmp_path / "point")
    run_config(configuration(tmp_path / "point", base, f"point = [{longitude!r}, {latitude!r}]"), ["preprocess", "run"])
    wide_base, _ = workflow_inputs(tmp_path / "wide")
    run_config(configuration(tmp_path / "wide", wide_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300"),
               ["preprocess", "run"])
    with xr.open_dataset(wide_base / "products/SWEB_RZSM.nc") as wide:
        assert (wide.sizes["y"], wide.sizes["x"]) == (10, 10)
        # Rain and soil differ across the larger area, so the comparison is no formality.
        assert float(wide["precipitation"].isel(time=0).max() - wide["precipitation"].isel(time=0).min()) > 1e-3
        assert float(wide["soil_porosity"].isel(layer=0).max() - wide["soil_porosity"].isel(layer=0).min()) > 1e-5

    from_wide = pd.read_csv(write_point_series(wide_base / "products/SWEB_RZSM.nc", (longitude, latitude), tmp_path / "wide.csv"))
    at_point = pd.read_csv(base / "products/point_series.csv")

    assert list(from_wide.columns) == list(at_point.columns)
    for name in at_point.columns:
        if name == "date":
            assert list(from_wide[name]) == list(at_point[name])
        else:
            # Rain and soil are resampled to the squares of each run, which moves the last digits of single precision.
            np.testing.assert_allclose(from_wide[name].to_numpy(float), at_point[name].to_numpy(float), rtol=1e-6, atol=1e-9, err_msg=name)
    assert np.abs(from_wide["rzsm_default_layer_1"] - at_point["rzsm_default_layer_1"]).max() < 2e-7


@pytest.mark.parametrize(
    "area, message",
    [
        ("point = [9.0, 55.04]\ncenter = [9.0, 55.04]", "run.point stands alone"),
        ("point = [9.0, 55.04]\nchip_size_m = 300", "run.point stands alone"),
        ("point = [9.0, 55.04]\nextent = [8.9, 55.0, 9.1, 55.1]", "run.point stands alone"),
        ("point = [9.0, 95.0]", "within the UTM domain"),
        ("point = [9.0]", "within the UTM domain"),
        ("", "exactly one of run.point, run.center or run.extent"),
    ],
)
def test_a_point_stands_alone_in_the_configuration(tmp_path, area, message):
    with pytest.raises(ValueError, match=message):
        configuration(tmp_path, tmp_path, area)


def test_a_run_at_a_point_refuses_the_calibration_to_an_area(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(f'[run]\nname = "a"\nroot = "{tmp_path}"\nstart = "2020-01-01"\nend = "2020-12-31"\n'
                    'point = [9.0, 55.04]\n\n[calibration]\nenabled = true\n')
    with pytest.raises(ValueError, match="no area for the calibration"):
        load_config(path)


def test_the_template_of_a_run_at_a_point_plans_one_square_with_the_settings_of_the_area_template():
    root = Path(__file__).resolve().parents[2] / "pipeline" / "global"
    point, area = load_config(root / "point.toml"), load_config(root / "workflow.toml")

    assert point["run"]["point"] == point["run"]["center"] == [149.88, -30.26]
    assert point["run"]["chip_size_m"] == 30.0 and not point["calibration"]["enabled"]
    # Apart from the area and the name of the run, both templates state the same settings.
    different = {"name", "point", "center", "chip_size_m", "extent"}
    assert {k: v for k, v in point["run"].items() if k not in different} == {k: v for k, v in area["run"].items() if k not in different}
    for section in ("soil", "model", "ssebop"):
        assert point[section] == area[section], section
    plan = run_config(point, ["prepare", "ssebop", "preprocess", "run"], dry_run=True)
    assert [Path(name).name for name in plan["products"]] == ["SSEBop_ET.nc", "SWEB_RZSM.nc", "point_series.csv"]
    assert not (root / "outputs").exists()

