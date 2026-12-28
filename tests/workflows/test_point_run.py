"""
Script: test_point_run.py
Objective: Verify the table of daily series at a point and the run at a point of the workflow: the square that holds the point is taken, its values equal those of the file, a run of one square equals that square of a larger run, and a run at a point takes the rain rule and the dry bound of the station collections, derived from stand-ins for the 2 downloads.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic output files, synthetic workflow inputs and stand-ins for GSSM1km and OpenLandMap in temporary folders; no network.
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
from pysweb.workflow_native import chosen_dry_bound, derives_dry_bound, holdout_protocol, rain_product, rain_rule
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


# Files as the package and its users write them.

def daily_file(path, xs, ys, crs="EPSG:4326", dims=("lat", "lon"), times=None, extra=None):
    """A small output file on given centres; value = day + row / 100 + column / 10000."""
    times = DAYS if times is None else times
    place = np.arange(len(ys))[:, None] / 100 + np.arange(len(xs))[None, :] / 10000
    daily = (np.arange(len(times))[:, None, None] + place[None]).astype("float32")
    dataset = xr.Dataset({"ET": (("time", *dims), daily, dict(units="mm day-1"))},
                         coords={"time": times, dims[0]: ys, dims[1]: xs})
    for name, variable in (extra or {}).items():
        dataset[name] = variable
    dataset.rio.set_spatial_dims(x_dim=dims[1], y_dim=dims[0]).rio.write_crs(crs).to_netcdf(path)
    return path


@pytest.mark.parametrize("spacing", [1 / 120, 1 / 3600, 1 / 60, .008983152841195215, .00025, .01])
def test_a_grid_whose_stored_degrees_are_rounded_is_read(tmp_path, spacing):
    """The preprocessing stores longitudes and latitudes rounded to 6 decimals, so their steps differ in the last one."""
    xs = np.round(149.0 + spacing / 2 + spacing * np.arange(7), 6)
    ys = np.round(-30.05 - spacing / 2 - spacing * np.arange(5), 6)
    source = daily_file(tmp_path / "rounded.nc", xs, ys)
    with xr.open_dataset(source, decode_coords="all") as dataset:
        for row in range(5):
            for column in range(7):
                for east, north in ((-.45, -.45), (.45, .45), (0., 0.)):
                    place = (149.0 + (column + .5 + east) * spacing, -30.05 - (row + .5 + north) * spacing)
                    assert locate(dataset, *place)[:2] == (row, column)
        assert locate(dataset, xs[3], ys[2])[2]["size"] == pytest.approx([spacing, spacing], rel=1e-3)


def test_a_grid_whose_squares_change_in_size_is_refused(tmp_path):
    xs, ys = 149.0 + .01 * np.arange(7), -30.0 - .01 * np.arange(5)
    stretched = xs + .0002 * np.arange(7) ** 2
    with xr.open_dataset(daily_file(tmp_path / "stretched.nc", stretched, ys), decode_coords="all") as dataset:
        with pytest.raises(ValueError, match="not regular along lon"):
            locate(dataset, 149.03, -30.02)
    moved = ys.copy()
    moved[2] -= .0002
    with xr.open_dataset(daily_file(tmp_path / "moved.nc", xs, moved), decode_coords="all") as dataset:
        with pytest.raises(ValueError, match="not regular along lat"):
            locate(dataset, 149.03, -30.02)
    # A centre within a hundredth of a square of its place is rounding, and the grid is read.
    moved = ys.copy()
    moved[2] -= .00005
    with xr.open_dataset(daily_file(tmp_path / "rounding.nc", xs, moved), decode_coords="all") as dataset:
        assert locate(dataset, 149.03, -30.02)[:2] == (2, 3)


@pytest.mark.parametrize("kind", ["utm", "degrees"])
def test_a_place_is_taken_just_inside_each_side_of_the_grid_and_refused_just_outside(tmp_path, kind):
    source = tmp_path / "product.nc"
    transform, crs = product(source, kind)
    # Shares of a square beyond the centre of an outer square: towards the first row, the last row, west and east.
    # The first row lies in the north of the file in UTM and in the south of the file in degrees.
    first_row = float(np.sign(-transform.e))
    sides = [(0, 3, 0., first_row), (5, 3, 0., -first_row), (2, 0, -1., 0.), (2, 7, 1., 0.)]
    with xr.open_dataset(source, decode_coords="all") as dataset:
        for row, column, east, north in sides:
            assert locate(dataset, *place_in_square(transform, crs, row, column, .49 * east, .49 * north))[:2] == (row, column)
            with pytest.raises(ValueError, match="outside the grid"):
                locate(dataset, *place_in_square(transform, crs, row, column, .51 * east, .51 * north))


def test_the_fields_of_each_scene_are_listed_with_the_dates_of_the_scenes(tmp_path):
    """SSEBop_ET.nc holds fields per Landsat scene beside its daily ones; they change in time on an axis of their own."""
    xs, ys = 149.0 + .01 * np.arange(4), -30.0 - .01 * np.arange(3)
    scenes = pd.to_datetime(["2024-01-02T23:51:08", "2024-01-18T23:51:02"])
    place = np.arange(3)[:, None] / 100 + np.arange(4)[None, :] / 10000
    extra = {
        "lst_K": (("scene_time", "lat", "lon"), np.stack([300 + place, 310 + place]).astype("float32"), dict(units="K")),
        "QA_PIXEL": (("scene_time", "lat", "lon"), np.full((2, 3, 4), 21824, dtype="uint16")),
        "dt_climatology": (("dayofyear", "lat", "lon"), np.stack([place, place + 1]).astype("float32"), dict(units="K")),
    }
    source = daily_file(tmp_path / "SSEBop_ET.nc", xs, ys, extra=extra)
    with xr.open_dataset(source) as dataset:
        dataset = dataset.assign_coords(scene_time=scenes, dayofyear=[1, 2]).load()
    dataset.to_netcdf(source)

    written = write_point_series(source, (149.02, -30.01), tmp_path / "probe.csv")

    assert list(pd.read_csv(written).columns) == ["date", "ET"]
    manifest = json.loads((tmp_path / "probe.csv.manifest.json").read_text())
    assert manifest["values_on_other_times"] == {
        "lst_K": dict(values=[300.0102, 310.0102], units="K", scene_time=["2024-01-02T23:51:08", "2024-01-18T23:51:02"]),
        "QA_PIXEL": dict(values=[21824, 21824], scene_time=["2024-01-02T23:51:08", "2024-01-18T23:51:02"]),
    }
    # A climatology by day of the year does not change from year to year: it stays among the fixed values.
    assert manifest["fixed_values"] == {"dt_climatology": dict(values=[0.0102, 1.0102], units="K", dayofyear=[1, 2])}
    assert manifest["variables_left_out"] == []


@pytest.mark.parametrize(
    "times, message",
    [
        (pd.to_datetime(["2024-01-01T00", "2024-01-01T12", "2024-01-02T00", "2024-01-02T12", "2024-01-03T00"]), "one row per day"),
        (pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"]), "one row per day"),
        (np.arange(5), "not stored as dates"),
        (pd.to_datetime([]), "holds no day"),
    ],
)
def test_a_file_without_one_dated_value_per_day_is_refused_before_a_file_is_written(tmp_path, times, message):
    xs, ys = 149.0 + .01 * np.arange(4), -30.0 - .01 * np.arange(3)
    source = daily_file(tmp_path / "times.nc", xs, ys, times=times)
    with pytest.raises(ValueError, match=message):
        write_point_series(source, (149.02, -30.01), tmp_path / "out" / "probe.csv")
    assert not (tmp_path / "out").exists()


def test_variables_that_a_table_of_numbers_cannot_hold_are_named_and_colliding_ones_refused(tmp_path):
    xs, ys = 149.0 + .01 * np.arange(4), -30.0 - .01 * np.arange(3)
    layered = (("time", "layer", "lat", "lon"), np.zeros((5, 2, 3, 4), dtype="float32") + np.array([7., 9.])[None, :, None, None])
    text = (("time",), np.array(["a", "b", "c", "d", "e"]))
    dated = (("time",), pd.date_range("2030-01-01", periods=5).to_numpy())
    wide = (("time", "layer", "band", "lat", "lon"), np.zeros((5, 2, 3, 3, 4), dtype="float32"))
    source = daily_file(tmp_path / "kinds.nc", xs, ys, extra=dict(rzsm=layered, note=text, scene_day=dated, wide=wide))
    with xr.open_dataset(source) as dataset:
        dataset = dataset.assign_coords(layer=[10, 20]).load()
    dataset.to_netcdf(source)
    written = write_point_series(source, (149.02, -30.01), tmp_path / "probe.csv")
    table = pd.read_csv(written)
    # The columns of a layered variable carry the labels of the layers, here 10 and 20.
    assert list(table.columns) == ["date", "ET", "rzsm_layer_10", "rzsm_layer_20"]
    assert list(table["rzsm_layer_10"]) == [7.] * 5 and list(table["rzsm_layer_20"]) == [9.] * 5
    assert sorted(json.loads((tmp_path / "probe.csv.manifest.json").read_text())["variables_left_out"]) == ["note", "scene_day", "wide"]

    single = (("time", "lat", "lon"), np.full((5, 3, 4), -1., dtype="float32"))
    source = daily_file(tmp_path / "collide.nc", xs, ys, extra=dict(rzsm=layered, rzsm_layer_0=single))
    with pytest.raises(ValueError, match="Two variables of the file give the column 'rzsm_layer_0'"):
        write_point_series(source, (149.02, -30.01), tmp_path / "collide.csv")
    source = daily_file(tmp_path / "date.nc", xs, ys, extra=dict(date=single))
    with pytest.raises(ValueError, match="give the column 'date'"):
        write_point_series(source, (149.02, -30.01), tmp_path / "date.csv")
    assert not (tmp_path / "collide.csv").exists() and not (tmp_path / "date.csv").exists()


def test_a_variable_stored_layer_first_gives_the_columns_of_one_stored_time_first(tmp_path):
    xs, ys = 149.0 + .01 * np.arange(4), -30.0 - .01 * np.arange(3)
    values = (np.arange(5)[:, None, None, None] + np.array([.25, .5])[None, :, None, None] + np.zeros((1, 1, 3, 4))).astype("float32")
    first = daily_file(tmp_path / "time_first.nc", xs, ys, extra=dict(sm=(("time", "layer", "lat", "lon"), values)))
    second = daily_file(tmp_path / "layer_first.nc", xs, ys, extra=dict(sm=(("layer", "time", "lat", "lon"), values.transpose(1, 0, 2, 3))))
    tables = [pd.read_csv(write_point_series(source, (149.02, -30.01), tmp_path / f"{source.stem}.csv")) for source in (first, second)]
    pd.testing.assert_frame_equal(*tables)
    assert list(tables[0]["sm_layer_1"]) == [.5, 1.5, 2.5, 3.5, 4.5]


def test_the_manifest_holds_short_numbers_and_null_for_a_missing_value(tmp_path):
    xs, ys = 149.0 + .01 * np.arange(4), -30.0 - .01 * np.arange(3)
    porosity = np.full((2, 3, 4), .2, dtype="float32")
    porosity[1] = np.nan
    source = daily_file(tmp_path / "soil.nc", xs, ys, extra=dict(soil_porosity=(("layer", "lat", "lon"), porosity)))
    write_point_series(source, (149.02, -30.01), tmp_path / "probe.csv")
    text = (tmp_path / "probe.csv.manifest.json").read_text()
    # 0.2 and not 0.20000000298023224, the wider number that a plain cast of single precision gives.
    assert json.loads(text)["fixed_values"]["soil_porosity"]["values"] == [.2, None]
    assert "0.2000000" not in text and "NaN" not in text


def test_names_of_points_stay_as_written_and_cannot_meet_in_one_file_or_leave_the_folder(tmp_path):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    place = "{:.6f},{:.6f}".format(*place_in_square(transform, crs, 2, 3))
    table = tmp_path / "probes.csv"
    table.write_text(f" name , longitude , latitude \n007,{place}\nNA,{place}\nnull,{place}\n  padded  ,{place}\n")
    assert [name for name, _, _ in read_points(table)] == ["007", "NA", "null", "padded"]
    written = write_points(source, table, tmp_path / "tables")
    assert sorted(path.name for path in written) == ["007.csv", "NA.csv", "null.csv", "padded.csv"]
    # Names that are all digits stay text as well: station 007 is not station 7.
    table.write_text(f"name,longitude,latitude\n007,{place}\n1.50,{place}\n")
    assert [name for name, _, _ in read_points(table)] == ["007", "1.50"]

    longitude, latitude = place_in_square(transform, crs, 2, 3)
    table.write_text(f"name,longitude,latitude\nSite,{place}\nsite,{place}\n")
    for points in (table, [("Site", longitude, latitude), ("site", longitude, latitude)], [("same", longitude, latitude)] * 2):
        with pytest.raises(ValueError, match="names of the points have to differ"):
            write_points(source, points, tmp_path / "twice")
    for name in ("../outside", "folder/inside", "", "..", "back\\slash"):
        with pytest.raises(ValueError, match="may hold no path and may not be empty"):
            write_points(source, [(name, longitude, latitude)], tmp_path / "paths")
    assert not (tmp_path / "twice").exists() and not (tmp_path / "paths").exists() and not (tmp_path / "outside.csv").exists()


def test_the_source_is_never_replaced_and_is_read_for_its_checksum_once_per_call(tmp_path, monkeypatch):
    from pysweb.io import provenance
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    longitude, latitude = place_in_square(transform, crs, 2, 3)
    before = sha256(source)
    for output in (source, tmp_path / "." / "product.nc"):
        with pytest.raises(ValueError, match="take the place of its source file"):
            write_point_series(source, (longitude, latitude), output)
    assert sha256(source) == before

    alone = json.loads(Path(str(write_point_series(source, (longitude, latitude), tmp_path / "alone" / "west.csv", name="west"))
                            + ".manifest.json").read_text())
    read = []
    original = provenance.sha256
    monkeypatch.setattr(provenance, "sha256", lambda path: read.append(Path(path).name) or original(path))
    points = [("west", longitude, latitude), ("east", *place_in_square(transform, crs, 2, 6)), ("south", *place_in_square(transform, crs, 5, 3))]
    written = write_points(source, points, tmp_path / "tables")
    # The source once, and each table once for its own checksum.
    assert sorted(read) == ["east.csv", "product.nc", "south.csv", "west.csv"]
    in_table = json.loads(Path(str(written[0]) + ".manifest.json").read_text())
    assert in_table["inputs"] == alone["inputs"] and in_table["inputs"][0]["sha256"] == before
    # The manifest of a point in a table of points is the one that the point alone gets.
    assert {key: value for key, value in in_table.items() if key != "output"} == {key: value for key, value in alone.items() if key != "output"}


def test_a_table_that_cannot_be_written_whole_leaves_the_earlier_one(tmp_path, monkeypatch):
    source = tmp_path / "product.nc"
    transform, crs = product(source)
    point = place_in_square(transform, crs, 2, 3)
    written = write_point_series(source, point, tmp_path / "probe.csv")
    earlier = written.read_bytes()

    def half(self, path, **options):
        Path(path).write_text("date,ET\n2024-01-01,")
        raise OSError("no space left")

    monkeypatch.setattr(pd.DataFrame, "to_csv", half)
    with pytest.raises(OSError, match="no space left"):
        write_point_series(source, point, tmp_path / "probe.csv")
    assert written.read_bytes() == earlier
    assert sorted(path.name for path in tmp_path.iterdir()) == ["probe.csv", "probe.csv.manifest.json", "product.nc"]


# The workflow: a run at a point.

WILTING_POINT = '[model]\ndry_bound = "wilting-point"\n'


def aridity_words(base, place="in the square that holds the point"):
    """The dry bound of a run that names none, as the plan words it."""
    return f"aridity rule, from the Global Aridity Index {place}; record in {base / 'dry_bound/reference.json'}"


GSMAP = "gsmap-v8-gauge-adjusted"
ALL_RAIN = '[forcing.precipitation]\neffective_rainfall = "none"\n'
GSSM_SQUARE = .008983152841195215
SOIL_SQUARE = 1 / 480.


def workflow_inputs(tmp_path, squares=120):
    """Synthetic inputs of the stages after the ET module, with rain and soil that differ from place to place."""
    base = tmp_path / "native"
    (base / "ssebop").mkdir(parents=True)
    (base / "inputs/met/gsmap").mkdir(parents=True)
    grid = raster(np.ones((squares, squares)), Affine(30, 0, 498200, 0, -30, 6101800))
    days = pd.date_range("2020-01-01", "2020-01-06")
    rows, columns = np.meshgrid(np.arange(squares), np.arange(squares), indexing="ij")
    place = xr.DataArray(1. + rows / 1000. + columns / 100000., dims=grid.dims, coords=grid.coords)
    daily = (place.expand_dims(time=days) * xr.DataArray(1 + np.arange(6) / 10., dims="time", coords={"time": days})).transpose("time", "y", "x")
    seb = xr.Dataset({"ET": daily * 2, "E_t": daily * 1.3, "E_s": daily * .7, "ndvi_interp": daily * 0 + .65,
                      "f_t": daily * 0 + .65, "elevation": grid * 100})
    seb.rio.write_crs(grid.rio.crs).rio.write_transform(grid.rio.transform()).to_netcdf(
        base / "ssebop/et_daily_ssebop_2020-01-01_2020-01-06.nc")
    geographic = raster(np.ones((8, 12)), Affine(GSSM_SQUARE, 0, 8.95, 0, -GSSM_SQUARE, 55.07), "EPSG:4326")
    source = geographic.rename({"y": "lat", "x": "lon"}).rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    slope = xr.DataArray(1 + np.arange(96).reshape(8, 12) / 240., dims=source.dims, coords=source.coords)
    rain = (source * slope * 5).expand_dims(time=pd.date_range("2020-01-01", "2020-01-31")).rename("precipitation")
    # The rain of the workflow is that of GSMaP, and its file states the product.
    rain.attrs.update(units="mm day-1", product="gsmap-v8-gauge-adjusted")
    rain.to_netcdf(base / "inputs/met/gsmap/precipitation_daily_2020-01-01_2020-01-31.nc")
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
    # A place inside the square of the middle row and the column after the middle one.
    row, column = squares // 2, squares // 2 + 1
    x, y = 498200 + column * 30 + 11., 6101800 - row * 30 - 7.
    return base, Transformer.from_crs(grid.rio.crs, "EPSG:4326", always_xy=True).transform(x, y)


def configuration(tmp_path, base, area, settings="", soil=None, end="2020-01-06"):
    path = tmp_path / "run.toml"
    soil = soil if soil is not None else f'[soil]\nsource = "custom"\nfile = "{base / "inputs/soil.nc"}"\n'
    path.write_text(f"""
[run]
name = "native"
root = "{tmp_path}"
start = "2020-01-01"
end = "{end}"
{area}
state_timing = "end"

{soil}
{settings}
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
    # The run over the area names the rain rule that a run at a point has by default.
    run_config(configuration(tmp_path / "wide", wide_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300",
                             ALL_RAIN), ["preprocess", "run"])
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
    # Both runs took one dry factor: the stand-in gives one aridity index everywhere. Where the index changes over
    # an area, a run at a point takes that of its square and a run over the area the mean, and their bounds differ.
    with xr.open_dataset(base / "products/SWEB_RZSM.nc") as one, xr.open_dataset(wide_base / "products/SWEB_RZSM.nc") as wide:
        assert one.attrs["dry_reference_factor"] == wide.attrs["dry_reference_factor"] == .5


@pytest.mark.parametrize(
    "area, message",
    [
        ("point = [9.0, 55.04]\ncenter = [9.0, 55.04]", "run.point stands alone"),
        ("point = [9.0, 55.04]\nchip_size_m = 300", "run.point stands alone"),
        ("point = [9.0, 55.04]\nextent = [8.9, 55.0, 9.1, 55.1]", "run.point stands alone"),
        # A faulty point is named as the point, in whatever way it is faulty.
        ("point = [9.0, 95.0]", "run.point requires .longitude, latitude. in degrees"),
        ("point = [9.0]", "run.point requires .longitude, latitude. in degrees"),
        ("point = [-30.26, 149.88]", "run.point requires .longitude, latitude. in degrees"),
        ("point = [9.0, 55.04, 120.0]", "run.point requires .longitude, latitude. in degrees"),
        ("point = []", "run.point requires .longitude, latitude. in degrees"),
        ("point = [9.0, 85.0]", "run.point requires .longitude, latitude. in degrees"),
        ('point = ["9.0 E", "55.04 N"]', "run.point requires .longitude, latitude. in degrees"),
        ('point = [9.0, 55.04]\ngrid_mode = "legacy"', "run.point requires the native grid of Landsat"),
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
    # Dates of the calibration do not change that.
    path.write_text(path.read_text() + 'start = "2020-03-01"\nend = "2020-10-31"\n')
    with pytest.raises(ValueError, match="no area for the calibration"):
        load_config(path)


# Rain and dry bound: the defaults of a run and what a configuration can name.

def rain_of(base):
    with xr.open_dataset(base / "products/SWEB_RZSM.nc") as result:
        return (result["precipitation"].values[:, 0, 0].astype(float), result["effective_precipitation"].values[:, 0, 0].astype(float),
                result.attrs["effective_rainfall_method"])


def test_all_rain_enters_the_soil_in_a_run_at_a_point_unless_the_configuration_names_the_reduction(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path / "point")
    config = configuration(tmp_path / "point", base, f"point = [{longitude!r}, {latitude!r}]")
    assert "forcing" not in config and rain_rule(config) == "none" and rain_product(config) == GSMAP
    plan = run_config(config, ["preprocess", "run"])
    assert plan["run_settings"] == dict(rain_product=GSMAP, effective_rainfall="none", dry_bound=aridity_words(base))
    rain, effective, method = rain_of(base)
    assert rain.min() > 5 and method == "Precomputed from preprocessing: none: equal to the daily precipitation"
    np.testing.assert_array_equal(effective, rain)

    # The reduction of Smith (1992) is one table away and needs no holdout period.
    reduced_base, _ = workflow_inputs(tmp_path / "reduced")
    reduced = configuration(tmp_path / "reduced", reduced_base, f"point = [{longitude!r}, {latitude!r}]",
                            '[forcing.precipitation]\neffective_rainfall = "smith1992"\n')
    assert rain_rule(reduced) == "smith1992" and "holdout_start" not in reduced["run"]
    assert run_config(reduced, ["preprocess", "run"])["run_settings"]["effective_rainfall"] == "smith1992"
    same_rain, less, method = rain_of(reduced_base)
    np.testing.assert_array_equal(same_rain, rain)
    assert method.startswith("Precomputed from preprocessing using Smith (1992)")
    # About 160 mm in the month: the monthly reduction keeps about 3 quarters of it.
    assert np.all(less < .8 * rain) and np.all(less > .7 * rain)

    # One square asked for as an area keeps the default of the package, the reduction.
    area_base, _ = workflow_inputs(tmp_path / "area")
    area = configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 30")
    area_plan = run_config(area, ["preprocess", "run"])
    assert rain_rule(area) is None and area_plan["run_settings"]["effective_rainfall"] == "smith1992"
    # No table at a point either: the square was asked for as an area.
    assert [Path(name).name for name in area_plan["products"]] == ["SSEBop_ET.nc", "SWEB_RZSM.nc"]
    assert not (area_base / "products/point_series.csv").exists()
    np.testing.assert_array_equal(rain_of(area_base)[1], less)


@pytest.mark.parametrize(
    "forcing, spinup, boundary, expected",
    [
        ({}, None, None, False),
        ({}, None, "2020-12-31", False),
        ({"precipitation": {"effective_rainfall": "none"}}, None, None, False),
        ({"precipitation": {}}, None, None, False),
        # A run that ran before this rule keeps its path: a rain table with a development boundary.
        ({"precipitation": {"effective_rainfall": "none"}}, None, "2020-12-31", True),
        ({"retrieval": {}}, None, "2020-12-31", True),
        ({"precipitation": {}, "precipitation_qc": {}}, None, None, True),
        ({}, {"enabled": True, "source_year": 2020, "repeats": 2, "tolerance": .01, "minimum_fraction": .9}, "2020-12-31", True),
        ({}, {"enabled": False}, None, False),
    ],
)
def test_the_rain_table_alone_does_not_ask_for_a_holdout_period(forcing, spinup, boundary, expected):
    config = dict(run={}, forcing=forcing, **({"spinup": spinup} if spinup else {}))
    assert holdout_protocol(config, boundary) is expected


def test_a_rain_table_is_accepted_without_a_holdout_period_and_other_forcing_tables_are_not(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    area = f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300"
    assert rain_rule(configuration(tmp_path, base, area, ALL_RAIN)) == "none"
    with pytest.raises(ValueError, match="Forcing support requires a development boundary"):
        configuration(tmp_path, base, area, ALL_RAIN + '[forcing.precipitation_qc]\nmaximum_annual_ratio = 2.0\n')


# The rain product: GSMaP unless the configuration names the rain of ERA5-Land.

ERA5_RAIN = '[forcing.precipitation]\nproduct = "era5-land"\n'


def era5_rain(base, factor=2.):
    """The precipitation file of the ERA5-Land download, which states no product; here with other rain than GSMaP."""
    folder = base / "inputs/met/era5land/stack"
    folder.mkdir(parents=True)
    with xr.open_dataset(base / "inputs/met/gsmap/precipitation_daily_2020-01-01_2020-01-31.nc") as source:
        rain = (source.load() * factor)
    rain.precipitation.attrs = dict(units="mm day-1")
    rain.to_netcdf(folder / "precipitation_daily_2020-01-01_2020-01-31.nc")


def test_the_rain_is_that_of_gsmap_unless_the_configuration_names_era5_land(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path / "gsmap")
    place = f"point = [{longitude!r}, {latitude!r}]"
    era5_rain(base)
    config = configuration(tmp_path / "gsmap", base, place)
    assert rain_product(config) == GSMAP
    run_config(config, ["preprocess", "run"])
    gsmap = rain_of(base)[0]

    other_base, _ = workflow_inputs(tmp_path / "era5")
    era5_rain(other_base)
    other = configuration(tmp_path / "era5", other_base, place, ERA5_RAIN)
    assert rain_product(other) == "era5-land" and "holdout_start" not in other["run"]
    assert run_config(other, ["preprocess", "run"])["run_settings"]["rain_product"] == "era5-land"
    np.testing.assert_allclose(rain_of(other_base)[0], 2. * gsmap, rtol=1e-6)

    # A product that the workflow cannot download needs a precipitation file of its own.
    with pytest.raises(ValueError, match="forcing.precipitation.product is 'gsmap-v8-gauge-adjusted' or 'era5-land'"):
        configuration(tmp_path / "era5", other_base, place, '[forcing.precipitation]\nproduct = "chirps"\n')


def test_a_file_that_states_another_product_than_the_run_is_refused(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    place = f"point = [{longitude!r}, {latitude!r}]"
    rain = base / "inputs/met/gsmap/precipitation_daily_2020-01-01_2020-01-31.nc"
    with xr.open_dataset(rain) as source:
        other = source.load()
    other.precipitation.attrs["product"] = "another-product"
    other.to_netcdf(rain)
    with pytest.raises(ValueError, match="states product 'another-product', configuration names 'gsmap-v8-gauge-adjusted'"):
        run_config(configuration(tmp_path, base, place), ["preprocess"])


def test_a_folder_prepared_with_the_rain_of_era5_land_alone_says_what_to_do(tmp_path):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    era5_rain(base)
    (base / "inputs/met/gsmap/precipitation_daily_2020-01-01_2020-01-31.nc").unlink()
    with pytest.raises(FileNotFoundError, match='holds the rain of ERA5-Land alone.*prepare.*product = "era5-land"'):
        run_config(configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]"), ["preprocess"])


@pytest.mark.parametrize(
    "run, message",
    [
        ('point = [9.0, 60.5]', "GSMaP has rain between 60 S and 60 N from 1998-01-01"),
        ('point = [9.0, -62.0]', "GSMaP has rain between 60 S and 60 N from 1998-01-01"),
        ('point = [9.0, 55.04]\nsensors = ["LT05"]\nstart = "1997-06-01"\nend = "1997-12-31"', 'product = "era5-land"'),
    ],
)
def test_gsmap_has_no_rain_beyond_60_degrees_or_before_1998(tmp_path, run, message):
    def write(settings):
        lines = dict(start='start = "2020-01-01"', end='end = "2020-01-06"')
        for line in run.splitlines():
            lines[line.split(" = ")[0]] = line
        path = tmp_path / "run.toml"
        path.write_text(f'[run]\nname = "a"\nroot = "{tmp_path}"\n' + "\n".join(lines.values()) + f"\n{settings}")
        return load_config(path)

    with pytest.raises(ValueError, match=message):
        write("")
    # The rain of ERA5-Land has no such limit.
    assert rain_product(write(ERA5_RAIN)) == "era5-land"


def test_the_download_stage_fetches_gsmap_for_whole_months_around_the_run_once(tmp_path, monkeypatch):
    import pysweb
    from pysweb.met import gsmap
    from pysweb.workflow_native import buffered_extent
    weather, rain = [], []
    monkeypatch.setattr(pysweb.ssebop, "prepare_inputs", lambda **options: weather.append(options))

    def stand_in(extent, start, end, output_dir, gee_project, **options):
        rain.append(dict(extent=list(extent), start=str(pd.Timestamp(start).date()), end=str(pd.Timestamp(end).date()),
                         folder=Path(output_dir), project=gee_project))
        target = Path(output_dir) / f"precipitation_daily_{pd.Timestamp(start):%Y-%m-%d}_{pd.Timestamp(end):%Y-%m-%d}.nc"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"rain")
        Path(str(target) + ".record.json").write_text(json.dumps(dict(extent=[float(v) for v in extent], start=rain[-1]["start"], end=rain[-1]["end"])))
        return target

    monkeypatch.setattr(gsmap, "daily_precipitation", stand_in)
    base = tmp_path / "native"
    place = 'point = [9.0, 55.04]\ngee_project = "test-project"'
    config = configuration(tmp_path, base, place, soil='[soil]\nsource = "openlandmap"\n')
    run_config(config, ["prepare"])
    assert len(weather) == 1 and weather[0]["met_source"] == "era5land"
    # The squares of GSMaP around the run with its processing margin, and whole months, which the rain rule needs.
    assert rain == [dict(extent=buffered_extent(config["run"]["extent"], 14400), start="2020-01-01", end="2020-01-31",
                         folder=base / "inputs/met/gsmap", project="test-project")]
    assert rain[0]["extent"] == weather[0]["extent"]
    run_config(config, ["prepare"])
    assert len(weather) == 2 and len(rain) == 1
    # Another period asks for its own months.
    later = configuration(tmp_path, base, place, soil='[soil]\nsource = "openlandmap"\n', end="2020-02-10")
    run_config(later, ["prepare"])
    assert [(request["start"], request["end"]) for request in rain] == [("2020-01-01", "2020-01-31"), ("2020-01-01", "2020-02-29")]
    # With the rain of ERA5-Land, GSMaP is not asked for.
    run_config(configuration(tmp_path, base, place, ERA5_RAIN, soil='[soil]\nsource = "openlandmap"\n'), ["prepare"])
    assert len(weather) == 4 and len(rain) == 2
    # Another place in the same folder has other squares: the file of the first place is not taken for it.
    moved = configuration(tmp_path, base, 'point = [9.5, 55.3]\ngee_project = "test-project"', soil='[soil]\nsource = "openlandmap"\n')
    run_config(moved, ["prepare"])
    assert len(rain) == 3 and rain[2]["extent"] == buffered_extent(moved["run"]["extent"], 14400) != rain[0]["extent"]
    assert (rain[2]["start"], rain[2]["end"]) == ("2020-01-01", "2020-01-31")


def test_a_run_that_names_its_own_precipitation_file_keeps_the_product_of_that_file():
    """The station workflow names its file; GSMaP is the default only where the workflow downloads the rain itself."""
    from pysweb.workflow_native import native_plan
    run = dict(start="2020-01-01", end="2020-12-31", state_timing="start", root="/tmp", name="station", holdout_start="2020-07-01",
               extent=[9.0, 55.0, 9.1, 55.1])
    own = dict(run=run, forcing=dict(retrieval=dict(meteorology_files=dict(precipitation="/data/rain.nc"))))
    assert rain_product(own) is None and "run_settings" not in native_plan(own, ["preprocess"])
    named = dict(run=run, forcing=dict(retrieval=dict(meteorology_files=dict(precipitation="/data/rain.nc")),
                                       precipitation=dict(product="a-gauge-network")))
    assert rain_product(named) == "a-gauge-network" and "run_settings" not in native_plan(named, ["preprocess"])
    # Beyond 60 degrees the file of the run is still its own business.
    far = dict(run=dict(run, extent=[9.0, 65.0, 9.1, 65.1]), forcing=own["forcing"])
    assert "run_settings" not in native_plan(far, ["preprocess"])


# The dry bound: the aridity rule by default, and what a configuration can name.

def bound_of(base):
    with xr.open_dataset(base / "products/SWEB_RZSM.nc") as result:
        return (result.attrs["dry_reference_factor"], result.attrs["reference_artifact_id"], result.attrs.get("extraction_threshold"))


def test_the_dry_bound_follows_the_aridity_of_the_place_unless_the_configuration_names_another_bound(tmp_path, aridity_stand_in):
    """With soil of any source: the aridity rule holds no soil."""
    base, (longitude, latitude) = workflow_inputs(tmp_path / "default")
    place = f"point = [{longitude!r}, {latitude!r}]"
    config = configuration(tmp_path / "default", base, place)
    assert derives_dry_bound(config) and chosen_dry_bound(config) == "aridity"
    assert run_config(config, ["preprocess", "run"])["run_settings"]["dry_bound"] == aridity_words(base)
    # The index of the stand-in, 0.3, lies in the dry range: the upper soil dries to half its wilting point.
    record = json.loads((base / "dry_bound/reference.json").read_text())
    assert record["aridity"]["index"] == .3 and bound_of(base) == (.5, record["artifact_id"], None)
    assert aridity_stand_in == [[longitude, latitude, longitude, latitude]]

    # Half the wilting point whatever the climate: no record and no request.
    named_base, _ = workflow_inputs(tmp_path / "named")
    named = configuration(tmp_path / "named", named_base, place, '[model]\ndry_bound = "half-wilting-point"\n')
    assert not derives_dry_bound(named)
    assert run_config(named, ["preprocess", "run"])["run_settings"]["dry_bound"] == "half the wilting point in the upper soil"
    assert bound_of(named_base) == (.5, "half-wilting-point-v1", None) and not (named_base / "dry_bound").exists()
    assert len(aridity_stand_in) == 1

    plain_base, _ = workflow_inputs(tmp_path / "plain")
    plain = configuration(tmp_path / "plain", plain_base, place, WILTING_POINT)
    assert run_config(plain, ["preprocess", "run"])["run_settings"]["dry_bound"] == "wilting point"
    assert bound_of(plain_base) == (1., "half-wilting-point-v1", "wilting-point") and not (plain_base / "dry_bound").exists()
    assert len(aridity_stand_in) == 1
    # An area takes the same default, over the squares that it touches.
    area_base, _ = workflow_inputs(tmp_path / "area")
    area = configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300")
    assert run_config(area, ["preprocess", "run"])["run_settings"]["dry_bound"] == aridity_words(area_base, "over the area of the run")
    wide = json.loads((area_base / "dry_bound/reference.json").read_text())
    assert bound_of(area_base)[:2] == (.5, wide["artifact_id"]) and len(aridity_stand_in) == 2


@pytest.mark.parametrize(
    "settings, soil, message",
    [
        ('[model]\ndry_bound = "air-dry"\n', None, "model.dry_bound must be one of"),
        ('[model]\ndry_bound = "gssm1km"\nreference_file = "record.json"\n', '[soil]\nsource = "openlandmap"\n', "Name the dry bound once"),
        ('[model]\ndry_bound = "wilting-point"\nextraction_threshold = "reference"\n', None, "Name the dry bound once"),
        # The factor from GSSM1km is a ratio to the wilting point of OpenLandMap.
        ('[model]\ndry_bound = "gssm1km"\n', None, 'derived with the OpenLandMap soil.*"wilting-point".*model.reference_file'),
        ('[model]\ndry_bound = "wilting-point"\n[calibration]\nenabled = true\n', None, "cannot be combined with the wilting point"),
    ],
)
def test_a_dry_bound_is_named_once_and_in_the_words_of_the_guide(tmp_path, settings, soil, message):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    with pytest.raises(ValueError, match=message):
        configuration(tmp_path, base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300", settings, soil)


def stand_in_series(extent, dates, base=.03, missing=()):
    """GSSM1km stand-in over an extent: every square has its own dry end, base + row/500 + column/5000.

    The value of a day follows from its date, so that requests of single years join into one series.
    """
    left, bottom, right, top = extent
    first_column, last_column = int(np.floor(left / GSSM_SQUARE)) - 1, int(np.ceil(right / GSSM_SQUARE)) + 1
    first_row, last_row = int(np.floor(-top / GSSM_SQUARE)) - 1, int(np.ceil(-bottom / GSSM_SQUARE)) + 1
    columns, rows = np.arange(first_column, last_column), np.arange(first_row, last_row)
    grid = raster(np.ones((len(rows), len(columns))), Affine(GSSM_SQUARE, 0, first_column * GSSM_SQUARE, 0, -GSSM_SQUARE, -first_row * GSSM_SQUARE),
                  "EPSG:4326")
    dry_end = base + (rows[:, None] - rows[0]) / 500. + (columns[None, :] - columns[0]) / 5000.
    day = (pd.DatetimeIndex(dates) - pd.Timestamp("2000-01-01")).days.to_numpy()
    # The years before 2005 are drier by 0.01, so that the early part of the record shows in the 1st percentile.
    swing = xr.DataArray((day % 100) / 99. - .05 * (day < 1827), dims="time", coords={"time": pd.DatetimeIndex(dates)})
    series = (grid * dry_end + .2 * swing).transpose("time", "y", "x").astype("float64")
    # 5% of the days without a value: under the 99% that a square needs.
    if missing == "all":
        series.values[day % 20 == 0] = np.nan
    for row, column in ([] if missing == "all" else missing):
        series.values[day % 20 == 0, row, column] = np.nan
    series = series.rio.write_crs("EPSG:4326").rio.write_transform(grid.rio.transform()).rename("reference_ssm")
    series.attrs.update(units="m3 m-3", source_asset="stand-in")
    return series


def stand_in_soil(extent, gee_project, cache_dir=None, sand=40., clay=20., organic_matter=2.5, calls=None):
    """OpenLandMap stand-in over an extent, written to the cache as a download is: the same soil in every square."""
    from pysweb.soil import openlandmap
    left, bottom, right, top = extent
    first_column, last_column = int(np.floor(left / SOIL_SQUARE)), int(np.ceil(right / SOIL_SQUARE))
    first_row, last_row = int(np.floor(-top / SOIL_SQUARE)), int(np.ceil(-bottom / SOIL_SQUARE))
    grid = raster(np.ones((last_row - first_row, last_column - first_column)),
                  Affine(SOIL_SQUARE, 0, first_column * SOIL_SQUARE, 0, -SOIL_SQUARE, -first_row * SOIL_SQUARE), "EPSG:4326")
    values = dict(sand=sand, clay=clay, soc=organic_matter / 1.72 * 10 / openlandmap.OPENLANDMAP_SOC_SCALE)
    predictors = {}
    for key, value in values.items():
        # Clay rises with depth, so the wilting point of each depth is its own.
        depth = xr.DataArray(1 + (np.arange(5) / 10. if key == "clay" else np.zeros(5)), dims="band", coords={"band": np.arange(1, 6)})
        field = (grid * value * depth).transpose("band", "y", "x").astype("float32")
        field = field.rio.write_crs("EPSG:4326").rio.write_transform(grid.rio.transform())
        field.attrs.update(source_asset=openlandmap.OPENLANDMAP_DATASETS[key], openlandmap_encoding=openlandmap.OPENLANDMAP_ENCODING)
        predictors[key] = field
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            # One file per request, as the downloads name their files after the extent.
            field.rename(key).to_dataset().to_netcdf(Path(cache_dir) / f"{key}_{abs(hash(tuple(extent))):x}.nc")
    if calls is not None:
        calls.append(tuple(extent))
    return predictors


def landsat_grid(squares=400):
    """A grid of 30 m squares, 12 km wide, with a place 4 m and 8 m off the centre of the square in its middle.

    The grid lies 4 degrees west of the central meridian of its zone, so it is turned by 3 degrees against
    the squares of GSSM1km, and a rectangle on it does not touch every square of its envelope in degrees.
    """
    grid = raster(np.zeros((squares, squares)), Affine(30, 0, 244000, 0, -30, 6106600))
    x, y = 244000 + (squares // 2 + .5) * 30 + 4., 6106600 - (squares // 2 + .5) * 30 + 8.
    return grid, list(Transformer.from_crs(grid.rio.crs, "EPSG:4326", always_xy=True).transform(x, y))


def squares_touched(bounds, crs, series):
    """Squares of the series that a rectangle touches, found from places on its edge and inside it, 5 m apart."""
    left, bottom, right, top = bounds
    x, y = np.meshgrid(np.arange(left, right + .1, 5.), np.arange(bottom, top + .1, 5.))
    longitude, latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x.ravel(), y.ravel())
    transform = series.rio.transform()
    columns = np.floor((np.asarray(longitude) - transform.c) / transform.a).astype(int)
    rows = np.floor((np.asarray(latitude) - transform.f) / transform.e).astype(int)
    return sorted(set(zip(rows.tolist(), columns.tolist())))


def expected_dry_end(series, squares):
    """Mean of the 1st percentiles of the squares, weighted by their areas on the sphere."""
    transform = series.rio.transform()
    first = np.array([np.nanquantile(series.values[:, row, column], .01, method="linear") for row, column in squares])
    top = np.radians([transform.f + row * transform.e for row, _ in squares])
    weight = np.sin(top) - np.sin(top + np.radians(transform.e))
    return float(np.sum(first * weight) / np.sum(weight))


RECORD = pd.date_range("2000-03-05", "2020-12-31")


@pytest.fixture
def stand_ins(monkeypatch):
    """The downloads from Earth Engine, replaced by stand-ins that record what was asked for."""
    from pysweb.soil import openlandmap
    from pysweb.swb import preprocess
    asked = dict(series=[], soil=[], missing=(), base=.03)

    def series(*, extent, dates, reference_ssm_asset, gee_project):
        assert reference_ssm_asset == preprocess.GSSM_ASSET
        asked["series"].append((tuple(extent), str(dates[0].date()), str(dates[-1].date())))
        return stand_in_series(extent, dates, asked["base"], asked["missing"])

    # The whole record as one series, for what a test expects.
    asked["record"] = lambda: stand_in_series(asked["series"][-1][0], RECORD, asked["base"], asked["missing"])
    monkeypatch.setattr(preprocess, "_load_reference_ssm", series)
    monkeypatch.setattr(preprocess, "_initialize_ee", lambda project: None)
    monkeypatch.setattr(openlandmap, "_load_openlandmap_predictors",
                        lambda extent, gee_project, cache_dir=None: stand_in_soil(extent, gee_project, cache_dir, calls=asked["soil"]))
    return asked


def upper_soil_of_the_stand_in():
    """Wilting point and field capacity of the upper 50 mm of the stand-in soil, from the pedotransfer functions."""
    from argparse import Namespace
    from pysweb.soil import openlandmap
    predictors = stand_in_soil((9., 55., 9.01, 55.01), "test-project")
    grid = Namespace(lat_dim="y", lon_dim="x", latitudes=predictors["clay"].y.values, longitudes=predictors["clay"].x.values)
    arrays = openlandmap.process_soil_properties_from_openlandmap(
        Namespace(dtype="float64", openlandmap_maximum_om_percent=8.), grid, predictors, reproject_to_template=lambda da, *a, **k: da)
    wilting, water = (np.unique(arrays[name].isel(layer=0).values) for name in ("wilting_point", "available_water_capacity"))
    deeper = np.unique(arrays["wilting_point"].isel(layer=1).values)
    assert len(wilting) == len(water) == len(deeper) == 1 and .13 < wilting[0] < .15 and deeper[0] > wilting[0] + .005
    return float(wilting[0]), float(wilting[0] + water[0])


def square_of(series, longitude, latitude):
    transform = series.rio.transform()
    return int(np.floor((latitude - transform.f) / transform.e)), int(np.floor((longitude - transform.c) / transform.a))


def squares_of(record, series):
    transform = series.rio.transform()
    return sorted((int(round((cell["latitude"] - transform.f) / transform.e - .5)), int(round((cell["longitude"] - transform.c) / transform.a - .5)))
                  for cell in record["spatial_support"]["cells"])


def test_the_bound_from_gssm1km_at_a_point_takes_the_square_that_holds_the_point_and_the_whole_record(tmp_path, stand_ins):
    from pysweb import gssm_bound
    from pysweb.swb.formulation import load_reference
    _, point = landsat_grid()

    record = gssm_bound.derive(tmp_path / "dry_bound", gee_project="test-project", name="probe", point=point)

    # One request per year of the record, from 5 March 2000 to the end of 2020, around the point.
    spans = sorted(request[1:] for request in stand_ins["series"])
    assert len(spans) == 21 and spans[0] == ("2000-03-05", "2000-12-31") and spans[-1] == ("2020-01-01", "2020-12-31")
    assert all(first[5:] == "01-01" and last[5:] == "12-31" for first, last in spans[1:])
    extents = {request[0] for request in stand_ins["series"]}
    assert len(extents) == 1
    west, south, east, north = extents.pop()
    assert west < point[0] < east and south < point[1] < north and east - west < 4 * GSSM_SQUARE and north - south < 4 * GSSM_SQUARE
    series = stand_ins["record"]()
    assert squares_of(record, series) == [square_of(series, *point)]
    derivation = json.loads((tmp_path / "dry_bound/derivation.json").read_text())
    assert derivation["point"] == point and derivation["squares_touched"] == derivation["squares_retained"] == 1
    assert derivation["climatology"] == ["2000-03-05", "2020-12-31"] and derivation["soil"] == "OpenLandMap"
    assert record["climatology"]["start"] == "2000-03-05" and record["climatology"]["end"] == "2020-12-31"
    assert record["climatology"]["expected_days"] == len(RECORD) == 7607

    assert gssm_bound.COVERAGE_POLICY == dict(minimum_valid_fraction=.99, minimum_area_fraction=.5,
                                              exclude_cells_without_hydraulics=True, partial_hydraulic_area_tolerance=.9)
    dry_end, (wilting_point, field_capacity) = expected_dry_end(series, [square_of(series, *point)]), upper_soil_of_the_stand_in()
    assert record["area_mean_gssm_p01"] == pytest.approx(dry_end, rel=1e-9)
    # The years before 2011 enter: the same square over 2011 to 2020 alone has another 1st percentile.
    late = stand_in_series(stand_ins["series"][-1][0], pd.date_range("2011-01-01", "2020-12-31"))
    assert abs(expected_dry_end(late, [square_of(late, *point)]) - dry_end) > 1e-6
    assert record["hydraulic_support"]["means"]["wilting_point"] == pytest.approx(wilting_point, rel=1e-9)
    assert record["hydraulic_support"]["means"]["field_capacity"] == pytest.approx(field_capacity, rel=1e-9)
    assert record["hydraulic_support"]["provenance"]["maximum_organic_matter_percent"] == 8.
    assert record["dry_reference_factor"] == pytest.approx(dry_end / wilting_point, rel=1e-9) and record["dry_reference_factor"] < .5
    assert record["site"] == "probe"
    assert load_reference(tmp_path / "dry_bound/reference.json") == record
    assert derivation["dry_reference_factor"] == record["dry_reference_factor"] and derivation["artifact_id"] == record["artifact_id"]
    assert derivation["reference_sha256"] == sha256(tmp_path / "dry_bound/reference.json")

    # The soil is asked for once, over the one square with a margin of 0.01 degrees.
    assert len(stand_ins["soil"]) == 1
    soil, cell = stand_ins["soil"][0], record["spatial_support"]["cells"][0]
    edge = GSSM_SQUARE / 2 + .01
    assert soil == pytest.approx((cell["longitude"] - edge, cell["latitude"] - edge, cell["longitude"] + edge, cell["latitude"] + edge), abs=1e-9)
    again = gssm_bound.derive(tmp_path / "dry_bound", gee_project="test-project", name="probe", point=point)
    assert again == record and len(stand_ins["series"]) == 21
    # Another point in the same folder asks for its own series and takes the soil files of its own request.
    elsewhere = [point[0] + .02, point[1] - .01]
    moved = gssm_bound.derive(tmp_path / "dry_bound", gee_project="test-project", name="probe", point=elsewhere)
    assert len(stand_ins["series"]) == 42 and moved["artifact_id"] != record["artifact_id"]
    assert {source["path"] for source in moved["sources"]}.isdisjoint(source["path"] for source in record["sources"][1:])
    assert json.loads((tmp_path / "dry_bound/derivation.json").read_text())["point"] == elsewhere


def test_the_bound_from_gssm1km_over_an_area_takes_the_squares_that_the_area_touches(tmp_path, stand_ins):
    from pysweb import gssm_bound
    from pysweb.io.grids import centered_template
    grid, point = landsat_grid()
    # An area of 5.1 km: 170 squares of 30 m, 85 to each side of the corner of the grid nearest to the point.
    area = centered_template(grid, point, 5100.0)
    assert [float(v) for v in area.rio.bounds()] == [244000 + 116 * 30, 6106600 - 285 * 30, 244000 + 286 * 30, 6106600 - 115 * 30]
    # One square inside the area lacks 5% of its days.
    stand_ins["missing"] = ((6, 6),)

    record = gssm_bound.derive(tmp_path / "dry_bound", gee_project="test-project", name="field", grid=area)

    series = stand_ins["record"]()
    # At 55 degrees north a square of GSSM1km is about 1,000 m high and 570 m wide. The turned rectangle
    # leaves out squares at the corners of its envelope in degrees.
    touched = squares_touched([float(v) for v in area.rio.bounds()], str(area.rio.crs), series)
    rows, columns = {row for row, _ in touched}, {column for _, column in touched}
    assert (6, 6) in touched and len(touched) == 64 and len(rows) * len(columns) == 70
    kept = [square for square in touched if square != (6, 6)]
    assert squares_of(record, series) == kept
    selection = record["support_selection"]
    derivation = json.loads((tmp_path / "dry_bound/derivation.json").read_text())
    assert derivation["area_bounds"] == [float(v) for v in area.rio.bounds()] and derivation["area_crs"] == str(area.rio.crs)
    assert selection["candidate_cell_count"] == derivation["squares_touched"] == len(touched)
    assert selection["retained_cell_count"] == derivation["squares_retained"] == len(kept)
    assert [cell["reason"] for cell in selection["candidate_cells"] if not cell["retained"]] == ["insufficient_temporal_coverage"]
    assert {key: selection[key] for key in ("minimum_valid_fraction", "minimum_area_fraction", "exclude_cells_without_hydraulics")} == \
        dict(minimum_valid_fraction=.99, minimum_area_fraction=.5, exclude_cells_without_hydraulics=True)
    dry_end, (wilting_point, _) = expected_dry_end(series, kept), upper_soil_of_the_stand_in()
    assert record["area_mean_gssm_p01"] == pytest.approx(dry_end, rel=1e-9)
    # The squares differ in their dry end, so a square too many or too few would show.
    assert abs(expected_dry_end(series, touched) - dry_end) > 1e-6 and abs(expected_dry_end(series, kept[1:]) - dry_end) > 1e-6
    assert record["dry_reference_factor"] == pytest.approx(dry_end / wilting_point, rel=1e-9)
    # The series is asked for over the area with a margin of 2.5 km on each side; the turn of the grid widens the envelope.
    asked = stand_ins["series"][0][0]
    centre = Transformer.from_crs(area.rio.crs, "EPSG:4326", always_xy=True).transform(244000 + 201 * 30, 6106600 - 200 * 30)
    assert 5100 + 5000 <= Geod(ellps="WGS84").inv(asked[0], centre[1], asked[2], centre[1])[2] <= 5100 + 5000 + 800
    # The soil reaches 0.01 degrees beyond the outer edges of the squares that enter.
    assert len(stand_ins["soil"]) == 1
    soil, cells = stand_ins["soil"][0], record["spatial_support"]["cells"]
    edge = GSSM_SQUARE / 2 + .01
    assert soil[0] == pytest.approx(min(cell["longitude"] for cell in cells) - edge, abs=1e-9)
    assert soil[3] == pytest.approx(max(cell["latitude"] for cell in cells) + edge, abs=1e-9)


def test_a_wet_dry_end_leaves_the_wilting_point_as_the_bound(tmp_path, stand_ins):
    from pysweb import gssm_bound
    _, point = landsat_grid()
    stand_ins["base"] = .3
    record = gssm_bound.derive(tmp_path / "dry_bound", gee_project="test-project", name="probe", point=point)
    assert record["area_mean_gssm_p01"] > .3 and record["dry_reference_factor"] == 1.


def test_a_place_without_a_bound_from_gssm1km_names_the_reason_and_the_way_out(tmp_path, stand_ins):
    from pysweb import gssm_bound
    grid, point = landsat_grid()
    with pytest.raises(ValueError, match="Give the point of a run at a point, or the grid of a run over an area"):
        gssm_bound.derive(tmp_path / "both", gee_project="test-project", name="probe", point=point, grid=grid)
    # Organic matter of 2.5% lies above a limit of 1%, so no square has soil estimates.
    with pytest.raises(ValueError, match="cannot be derived from GSSM1km at .*hydraulic"):
        gssm_bound.derive(tmp_path / "organic", gee_project="test-project", name="probe", point=point, maximum_organic_matter_percent=1.)
    # No square of GSSM1km has values on enough days.
    stand_ins["missing"] = "all"
    with pytest.raises(ValueError, match='cannot be derived from GSSM1km at .*No GSSM cells meet the temporal coverage.*"wilting-point".*model.reference_file'):
        gssm_bound.derive(tmp_path / "none", gee_project="test-project", name="probe", point=point)
    assert not (tmp_path / "none/reference.json").exists()


def test_a_yearly_request_is_asked_again_after_a_fault_of_the_service_and_no_more_than_4_times(tmp_path, stand_ins, monkeypatch):
    from pysweb import gssm_bound
    from pysweb.swb import preprocess
    _, point = landsat_grid()
    monkeypatch.setattr(gssm_bound, "RETRY_PAUSE_SECONDS", 0)
    answer, failed = preprocess._load_reference_ssm, []

    def unsteady(**request):
        year = request["dates"][0].year
        # The years 2003 and 2012 fail twice before they answer.
        if year in (2003, 2012) and failed.count(year) < 2:
            failed.append(year)
            raise ConnectionError("503 Server Error: Service Unavailable")
        return answer(**request)

    monkeypatch.setattr(preprocess, "_load_reference_ssm", unsteady)
    record = gssm_bound.derive(tmp_path / "unsteady", gee_project="test-project", name="probe", point=point)
    assert sorted(failed) == [2003, 2003, 2012, 2012] and len(stand_ins["series"]) == 21

    monkeypatch.setattr(preprocess, "_load_reference_ssm", answer)
    steady = gssm_bound.derive(tmp_path / "steady", gee_project="test-project", name="probe", point=point)
    assert steady["dry_reference_factor"] == record["dry_reference_factor"] and steady["area_mean_gssm_p01"] == record["area_mean_gssm_p01"]

    # A service that stays down ends the run after 4 attempts per year, and nothing is left behind as a series.
    attempts = []

    def down(**request):
        attempts.append(request["dates"][0].year)
        raise ConnectionError("503 Server Error: Service Unavailable")

    monkeypatch.setattr(preprocess, "_load_reference_ssm", down)
    with pytest.raises(ConnectionError, match="Service Unavailable"):
        gssm_bound.derive(tmp_path / "down", gee_project="test-project", name="probe", point=point)
    assert max(attempts.count(year) for year in set(attempts)) == 4 and not list((tmp_path / "down").glob("*.nc"))

    # A year that the product does not hold is no fault of the service: it is not asked again.
    asked = []

    def absent(**request):
        asked.append(request["dates"][0].year)
        raise ValueError("No gssm1km image found for year 2000.")

    monkeypatch.setattr(preprocess, "_load_reference_ssm", absent)
    with pytest.raises(ValueError, match="cannot be derived from GSSM1km at .*No gssm1km image found"):
        gssm_bound.derive(tmp_path / "absent", gee_project="test-project", name="probe", point=point)
    assert max(asked.count(year) for year in set(asked)) == 1


OPENLANDMAP = '[soil]\nsource = "openlandmap"\n'
FROM_GSSM = '[model]\ndry_bound = "gssm1km"\n'


def test_a_run_derives_its_dry_bound_from_gssm1km_where_the_configuration_asks_for_it(tmp_path, stand_ins):
    base, (longitude, latitude) = workflow_inputs(tmp_path / "point")
    place = f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\""
    config = configuration(tmp_path / "point", base, place, FROM_GSSM, OPENLANDMAP)
    assert derives_dry_bound(config) and chosen_dry_bound(config) == "gssm1km"
    assert chosen_dry_bound(configuration(tmp_path / "point", base, place, "", OPENLANDMAP)) == "aridity"
    plan = run_config(config, ["preprocess", "run"], dry_run=True)
    assert plan["run_settings"] == dict(rain_product=GSMAP, effective_rainfall="none",
        dry_bound="GSSM1km of 2000 to 2020 in the square that holds the point; record in " + str(base / "dry_bound/reference.json"))
    assert not (base / "dry_bound").exists()

    run_config(config, ["preprocess"])
    record = json.loads((base / "dry_bound/reference.json").read_text())
    assert record["site"] == "native" and 0 < record["dry_reference_factor"] < .5 and len(record["spatial_support"]["cells"]) == 1
    assert json.loads((base / "dry_bound/derivation.json").read_text())["point"] == [longitude, latitude]
    run_config(config, ["run"])
    assert bound_of(base) == (record["dry_reference_factor"], record["artifact_id"], None)
    assert rain_of(base)[2].endswith("none: equal to the daily precipitation")
    assert (base / "products/point_series.csv").exists()

    # Over an area, the squares that the grid of the run touches enter: 300 m lie in 1 or 2 of them.
    area_base, _ = workflow_inputs(tmp_path / "area")
    area = configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300\ngee_project = \"test-project\"",
                         FROM_GSSM, OPENLANDMAP)
    assert run_config(area, ["preprocess", "run"])["run_settings"]["dry_bound"].startswith("GSSM1km of 2000 to 2020 over the area of the run")
    wide = json.loads((area_base / "dry_bound/reference.json").read_text())
    derivation = json.loads((area_base / "dry_bound/derivation.json").read_text())
    assert derivation["area_bounds"] == [498200 + 56 * 30, 6101800 - 65 * 30, 498200 + 66 * 30, 6101800 - 55 * 30]
    assert 1 <= len(wide["spatial_support"]["cells"]) <= 4 and bound_of(area_base)[:2] == (wide["dry_reference_factor"], wide["artifact_id"])

    # A record that the configuration names is taken as it is, and nothing is derived.
    other = tmp_path / "other"
    other_base, _ = workflow_inputs(other)
    wetter = dict(record, dry_reference_factor=.75)
    from pysweb.swb.formulation import canonical_id
    wetter["artifact_id"] = canonical_id(wetter)
    (other / "record.json").write_text(json.dumps(wetter))
    given = configuration(other, other_base, place, '[model]\nreference_file = "record.json"\n', OPENLANDMAP)
    requests = len(stand_ins["series"])
    assert run_config(given, ["preprocess", "run"])["run_settings"]["dry_bound"] == "reference record " + str(other / "record.json")
    assert len(stand_ins["series"]) == requests and not (other_base / "dry_bound").exists()
    assert bound_of(other_base) == (.75, wetter["artifact_id"], None)


def test_the_workflow_hands_the_place_and_the_soil_limit_to_the_derivation(tmp_path, stand_ins, monkeypatch):
    from pysweb import gssm_bound
    handed = []
    monkeypatch.setattr(gssm_bound, "derive", lambda directory, **options: handed.append(dict(directory=directory, **options)))
    base, (longitude, latitude) = workflow_inputs(tmp_path / "point")
    place = f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\""
    run_config(configuration(tmp_path / "point", base, place, FROM_GSSM, OPENLANDMAP + "maximum_organic_matter_percent = 6.5\n"), ["preprocess"])
    assert handed == [dict(directory=base / "dry_bound", gee_project="test-project", name="native", point=[longitude, latitude],
                           maximum_organic_matter_percent=6.5)]
    area_base, _ = workflow_inputs(tmp_path / "area")
    run_config(configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300\ngee_project = \"test-project\"",
                             FROM_GSSM, OPENLANDMAP), ["preprocess"])
    grid = handed[1].pop("grid")
    assert handed[1] == dict(directory=area_base / "dry_bound", gee_project="test-project", name="native", maximum_organic_matter_percent=8.0)
    assert (grid.sizes["y"], grid.sizes["x"]) == (10, 10) and str(grid.rio.crs) == "EPSG:32632"


def test_the_run_stage_waits_for_the_dry_bound_of_the_preprocess_stage(tmp_path, stand_ins):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\"", FROM_GSSM, OPENLANDMAP)
    with pytest.raises(FileNotFoundError, match="the preprocess stage writes the dry bound of the run"):
        run_config(config, ["run"])


def test_the_templates_plan_the_defaults_of_a_point_and_of_an_area():
    root = Path(__file__).resolve().parents[2] / "pipeline" / "global"
    # A reader may have run a template in place, so the folder is compared with itself and need not be clean.
    before = {str(path.relative_to(root)): path.stat().st_mtime_ns for path in sorted(root.rglob("*")) if path.is_file()}
    point, area = load_config(root / "point.toml"), load_config(root / "workflow.toml")

    assert point["run"]["point"] == point["run"]["center"] == [149.88, -30.26]
    assert point["run"]["chip_size_m"] == 30.0 and not point["calibration"]["enabled"]
    # Apart from the area and the name of the run, both templates state the same settings.
    different = {"name", "point", "center", "chip_size_m", "extent"}
    assert {k: v for k, v in point["run"].items() if k not in different} == {k: v for k, v in area["run"].items() if k not in different}
    for section in ("soil", "model", "ssebop"):
        assert point[section] == area[section], section
    assert "forcing" not in point and "forcing" not in area
    stages = ["prepare", "ssebop", "preprocess", "run"]
    plan = run_config(point, stages, dry_run=True)
    assert [Path(name).name for name in plan["products"]] == ["SSEBop_ET.nc", "SWEB_RZSM.nc", "point_series.csv"]
    # Both take the rain of GSMaP and the aridity rule; the point lets all rain enter the soil.
    assert plan["run_settings"] == dict(rain_product=GSMAP, effective_rainfall="none", dry_bound=aridity_words(Path(plan["run_directory"])))
    area_plan = run_config(area, stages, dry_run=True)
    assert area_plan["run_settings"] == dict(rain_product=GSMAP, effective_rainfall="smith1992",
        dry_bound=aridity_words(Path(area_plan["run_directory"]), "over the area of the run"))
    assert {str(path.relative_to(root)): path.stat().st_mtime_ns for path in sorted(root.rglob("*")) if path.is_file()} == before


def test_the_options_that_the_templates_keep_as_comments_load_once_their_marks_are_removed(tmp_path):
    root = Path(__file__).resolve().parents[2] / "pipeline" / "global"

    def chosen(template, *lines):
        text = (root / template).read_text(encoding="utf-8")
        for line in lines:
            assert text.count("# " + line) == 1, line
            text = text.replace("# " + line, line)
        path = tmp_path / template
        path.write_text(text, encoding="utf-8")
        config = load_config(path)
        return config, run_config(config, ["prepare", "ssebop", "preprocess", "run"], dry_run=True)["run_settings"]

    for template in ("point.toml", "workflow.toml"):
        config, settings = chosen(template, 'dry_bound = "gssm1km"')
        assert derives_dry_bound(config) and settings["dry_bound"].startswith("GSSM1km of 2000 to 2020")
        config, settings = chosen(template, 'dry_bound = "wilting-point"')
        assert settings["dry_bound"] == "wilting point" and not derives_dry_bound(config)
        config, settings = chosen(template, 'dry_bound = "half-wilting-point"')
        assert settings["dry_bound"] == "half the wilting point in the upper soil" and not derives_dry_bound(config)
        # A stated index of 0.32 lies in the dry range of the rule.
        config, settings = chosen(template, "aridity_index = 0.32")
        assert derives_dry_bound(config) and settings["dry_bound"].startswith(
            "aridity rule, from the stated aridity index of 0.32 (dry factor 0.5); record in ")
        config, settings = chosen(template, "[forcing.precipitation]", 'product = "era5-land"')
        assert settings["rain_product"] == "era5-land" and "holdout_start" not in config["run"]
    config, settings = chosen("point.toml", 'reference_file = "reference.json"')
    assert settings["dry_bound"] == "reference record " + str(tmp_path / "reference.json")
    config, settings = chosen("workflow.toml", 'reference_file = "site_gssm_reference.json"')
    assert settings["dry_bound"] == "reference record " + str(tmp_path / "site_gssm_reference.json")
    config, settings = chosen("point.toml", "[forcing.precipitation]", 'effective_rainfall = "smith1992"')
    assert settings["effective_rainfall"] == "smith1992"
    config, settings = chosen("workflow.toml", "[forcing.precipitation]", 'effective_rainfall = "none"')
    assert settings["effective_rainfall"] == "none"
