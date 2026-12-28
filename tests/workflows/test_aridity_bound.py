"""
Script: test_aridity_bound.py
Objective: Test the dry bound from the aridity of a place: the squares of the Global Aridity Index that a request takes, the index at a point and over an area, the record that is written and kept, the command, and the place of the rule in the workflow as the default dry bound.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: A stand-in for Earth Engine that serves stored numbers on the grid of the product; the synthetic inputs of the point-run tests.
Outputs: Pytest assertions.
Usage: python -m pytest tests/workflows/test_aridity_bound.py
Dependencies: numpy, pytest, xarray, rioxarray, rasterio, pyproj; pysweb
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

from pysweb import aridity_bound, cli
from pysweb.aridity_bound import ASSET, derive, index_at, native_window, squares_on_grid
from pysweb.aridity_bound import read_squares as read_from_earth_engine
from pysweb.io.provenance import sha256
from pysweb.swb.formulation import load_reference
from pysweb.workflow import load_config, run_config
from pysweb.workflow_native import chosen_dry_bound, configured_study, derives_dry_bound
from tests.conftest import STAND_IN_BAND
from tests.io.test_native_grids import raster
from tests.workflows.test_point_run import (
    OPENLANDMAP, aridity_words, bound_of, configuration, squares_touched, workflow_inputs)

STEP = 1 / 120


def stored_numbers(rows, columns):
    """Numbers as the product stores them, different in every square near a place: the index times 10,000."""
    return 2000 + 37 * (np.asarray(rows) % 60) + 11 * (np.asarray(columns) % 50)


def square_of(longitude, latitude):
    """Row and column of the square of the product that holds a place, counted from 90 N and 180 W."""
    return int(np.floor((90 - latitude) / STEP)), int(np.floor((longitude + 180) / STEP))


def field(stored=stored_numbers, asked=None):
    """A read of the product without Earth Engine: the stored numbers of the squares around an extent."""
    def read_squares(extent, gee_project):
        if asked is not None:
            asked.append(([float(value) for value in extent], gee_project))
        column, row, columns, rows, transform = native_window(extent, STAND_IN_BAND)
        numbers = np.asarray(stored(*np.meshgrid(row + np.arange(rows), column + np.arange(columns), indexing="ij")), dtype=float)
        return squares_on_grid(np.where(numbers < 0, np.nan, numbers / 10000.), transform)
    return read_squares


# ---------------------------------------------------------------------------------------------------------
# No test reaches Earth Engine


def test_every_test_reads_a_stand_in_and_a_start_of_earth_engine_stops_a_test(aridity_stand_in):
    """On a machine that is signed in, a request of a test would otherwise go through unseen."""
    import ee

    assert aridity_bound.read_squares is not read_from_earth_engine
    squares = aridity_bound.read_squares([9., 55., 9., 55.], "test-project")
    assert squares.shape == (3, 3) and float(squares.min()) == float(squares.max()) == .3
    assert aridity_stand_in == [[9., 55., 9., 55.]]
    with pytest.raises(AssertionError, match="A test started Earth Engine; give the test a stand-in for the request"):
        ee.Initialize(project="test-project")
    # The read of the package starts the service first, so it stops as well.
    with pytest.raises(RuntimeError, match="Failed to initialize Earth Engine with project 'test-project'"):
        read_from_earth_engine([9., 55., 9., 55.], "test-project")


# ---------------------------------------------------------------------------------------------------------
# The squares that a request takes


def test_a_request_takes_the_squares_that_touch_the_place_and_one_more_on_every_side():
    # A point lies in one square; the request adds the squares around it.
    column, row, columns, rows, transform = native_window([149.88, -30.26, 149.88, -30.26], STAND_IN_BAND)
    assert (row + 1, column + 1) == square_of(149.88, -30.26) == (14431, 39585) and (columns, rows) == (3, 3)
    assert transform == Affine(STEP, 0, -180 + column * STEP, 0, -STEP, 90 - row * STEP)
    # An extent that ends on the edges of squares takes no square beyond them: 15 by 30 squares and the margin.
    column, row, columns, rows, _ = native_window([149.875, -30.5, 150., -30.25], STAND_IN_BAND)
    assert (column, row, columns, rows) == (39585 - 1, 14430 - 1, 15 + 2, 30 + 2)
    # At a corner of the product the margin ends with the product.
    assert native_window([-180., 89.99, -179.99, 90.], STAND_IN_BAND)[:4] == (0, 0, 3, 3)
    assert native_window([179.99, -90., 180., -89.99], STAND_IN_BAND)[:4] == (43200 - 3, 21600 - 3, 3, 3)


@pytest.mark.parametrize(
    "extent, band, message",
    [
        ([-185., 0., -184., 1.], STAND_IN_BAND, "has no square there"),
        ([0., 91., 1., 92.], STAND_IN_BAND, "has no square there"),
        ([10., 0., 9., 1.], STAND_IN_BAND, "west, south, east, north"),
        ([0., 0., float("nan"), 1.], STAND_IN_BAND, "west, south, east, north"),
        ([0., 0., 1., 1.], dict(STAND_IN_BAND, crs="EPSG:3857"), "not the one that this module reads"),
        ([0., 0., 1., 1.], dict(STAND_IN_BAND, crs_transform=[STEP, 0, -180, 0, STEP, -90]), "not the one that this module reads"),
        ([0., 0., 1., 1.], dict(STAND_IN_BAND, crs_transform=[-STEP, 0, 180, 0, -STEP, 90]), "not the one that this module reads"),
        ([0., 0., 1., 1.], dict(STAND_IN_BAND, crs_transform=[STEP, 1e-4, -180, 0, -STEP, 90]), "not the one that this module reads"),
        ([0., 0., 1., 1.], dict(STAND_IN_BAND, crs_transform=[STEP, 0, -180, 1e-4, -STEP, 90]), "not the one that this module reads"),
    ],
)
def test_a_place_outside_the_product_or_another_grid_is_refused(extent, band, message):
    with pytest.raises(ValueError, match=message):
        native_window(extent, band)


class Service:
    """Earth Engine as far as the module asks it: the description of the image and its numbers on a grid."""

    def __init__(self, stored=stored_numbers, band=STAND_IN_BAND, faults=0, fault=None, shape=None, description_faults=0):
        self.stored, self.band, self.faults, self.shape = stored, band, faults, shape
        self.description_faults = description_faults
        self.fault = fault if fault is not None else RuntimeError("503 Service Unavailable")
        self.assets, self.requests, self.descriptions, self.filled, self.named = [], [], 0, [], []
        self.data = SimpleNamespace(computePixels=self.pixels)

    def Image(self, asset):
        self.assets.append(asset)
        service = self

        class Image:
            def select(self, band):
                assert band == 0
                return self

            def toInt32(self):
                return self

            def unmask(self, value):
                service.filled.append(value)
                return self

            def rename(self, name):
                service.named.append(name)
                return self

            def getInfo(self):
                service.descriptions += 1
                if service.description_faults > 0:
                    service.description_faults -= 1
                    raise service.fault
                return dict(bands=[dict(service.band)])

        return Image()

    def pixels(self, request):
        self.requests.append(request)
        if self.faults > 0:
            self.faults -= 1
            raise self.fault
        grid, moved = request["grid"], request["grid"]["affineTransform"]
        columns, rows = grid["dimensions"]["width"], grid["dimensions"]["height"]
        column, row = round((moved["translateX"] + 180) / STEP), round((90 - moved["translateY"]) / STEP)
        numbers = self.stored(*np.meshgrid(row + np.arange(rows), column + np.arange(columns), indexing="ij"))
        values = np.zeros(self.shape or (rows, columns), dtype=[("aridity", "<i4")])
        values["aridity"] = np.resize(numbers, values.shape)
        return values


@pytest.fixture
def earth_engine(monkeypatch):
    """Put a stand-in service in the place of Earth Engine; the list holds the projects that were initialised."""
    import pysweb.swb.preprocess as preprocess

    projects, pauses = [], []
    monkeypatch.setattr(preprocess, "_initialize_ee", projects.append)
    monkeypatch.setattr(aridity_bound.time, "sleep", pauses.append)

    def install(**settings):
        service = Service(**settings)
        monkeypatch.setitem(sys.modules, "ee", service)
        return service

    return SimpleNamespace(install=install, projects=projects, pauses=pauses)


def test_the_read_asks_the_squares_of_the_product_itself_and_a_square_without_a_number_has_no_value(earth_engine):
    row, column = square_of(149.88, -30.26)
    # The square north of the place has no number, as over the sea.
    service = earth_engine.install(stored=lambda rows, columns: np.where((rows == row - 1) & (columns == column), -1, stored_numbers(rows, columns)))
    squares = read_from_earth_engine([149.88, -30.26, 149.88, -30.26], "test-project")
    assert earth_engine.projects == ["test-project"] and service.assets == [ASSET, ASSET] and service.descriptions == 1
    # Squares without a number are asked for as -1, which no index can be, under the name that is read back.
    assert service.filled == [-1] and service.named == ["aridity"]
    assert service.requests == [dict(expression=service.requests[0]["expression"], fileFormat="NUMPY_NDARRAY", grid=dict(
        dimensions=dict(width=3, height=3), crsCode="EPSG:4326",
        affineTransform=dict(scaleX=STEP, shearX=0, translateX=-180 + (column - 1) * STEP, shearY=0, scaleY=-STEP,
                             translateY=90 - (row - 1) * STEP)))]
    expected = stored_numbers(*np.meshgrid(row - 1 + np.arange(3), column - 1 + np.arange(3), indexing="ij")) / 10000.
    expected[0, 1] = np.nan
    np.testing.assert_array_equal(squares.values, expected)
    assert str(squares.rio.crs) == "EPSG:4326" and squares.dims == ("y", "x")
    # The coordinates are the centres of the squares.
    np.testing.assert_allclose(squares.x.values, -180 + (column - 1 + np.arange(3) + .5) * STEP, rtol=0, atol=1e-12)
    np.testing.assert_allclose(squares.y.values, 90 - (row - 1 + np.arange(3) + .5) * STEP, rtol=0, atol=1e-12)
    # A stored 0 is an index of 0, the driest place, and no missing value.
    earth_engine.install(stored=lambda rows, columns: np.where((rows == row) & (columns == column), 0, stored_numbers(rows, columns)))
    driest = read_from_earth_engine([149.88, -30.26, 149.88, -30.26], "test-project")
    assert float(driest.values[1, 1]) == 0. and np.isfinite(driest.values).all()
    assert index_at(driest, point=[149.88, -30.26])[0] == 0.
    # The largest stored number stands for an index of 6.5535 and more.
    assert float(read_from_earth_engine([9., 55., 9., 55.], "test-project").max()) < 6.5535
    earth_engine.install(stored=lambda rows, columns: np.full(np.shape(rows), 65535))
    assert float(read_from_earth_engine([9., 55., 9., 55.], "test-project").max()) == 6.5535


class ServiceRefusal(Exception):
    """A fault as Earth Engine raises it: a class of its own, and no ValueError."""


@pytest.mark.parametrize("fault", [RuntimeError("503 Service Unavailable"), ConnectionError("connection reset"),
                                   ServiceRefusal("Too many concurrent aggregations")])
def test_a_request_is_asked_again_after_a_fault_and_no_more_than_4_times(earth_engine, fault):
    """Earth Engine does not tell a fault of the service from one of the request, so every fault is asked again."""
    service = earth_engine.install(faults=3, fault=fault)
    assert read_from_earth_engine([9., 55., 9., 55.], "test-project").shape == (3, 3)
    assert len(service.requests) == 4 and earth_engine.pauses == [20, 40, 60]
    earth_engine.pauses.clear()
    service = earth_engine.install(faults=4, fault=fault)
    with pytest.raises(type(fault), match=str(fault)):
        read_from_earth_engine([9., 55., 9., 55.], "test-project")
    assert len(service.requests) == 4 and earth_engine.pauses == [20, 40, 60]
    # The description of the image is a request as well.
    earth_engine.pauses.clear()
    service = earth_engine.install(description_faults=2, fault=fault)
    assert read_from_earth_engine([9., 55., 9., 55.], "test-project").shape == (3, 3)
    assert service.descriptions == 3 and len(service.requests) == 1 and earth_engine.pauses == [20, 40]
    earth_engine.pauses.clear()
    service = earth_engine.install(description_faults=4, fault=fault)
    with pytest.raises(type(fault), match=str(fault)):
        read_from_earth_engine([9., 55., 9., 55.], "test-project")
    assert service.descriptions == 4 and service.requests == [] and earth_engine.pauses == [20, 40, 60]


def test_an_answer_on_another_grid_than_was_asked_for_is_refused(earth_engine):
    earth_engine.install(shape=(3, 4))
    with pytest.raises(ValueError, match="another grid of the Global Aridity Index than was asked for"):
        read_from_earth_engine([9., 55., 9., 55.], "test-project")
    earth_engine.install(band=dict(STAND_IN_BAND, crs="EPSG:3857"))
    with pytest.raises(ValueError, match="not the one that this module reads"):
        read_from_earth_engine([9., 55., 9., 55.], "test-project")


# ---------------------------------------------------------------------------------------------------------
# The index of a place


def test_the_index_at_a_point_is_that_of_the_square_that_holds_it():
    squares = field()([8.9, 54.9, 9.1, 55.1], None)
    step = STEP
    for longitude, latitude in [(9., 55.), (8.9004, 54.9003), (9.0996, 55.0997), (9.0431, 54.9787)]:
        row, column = square_of(longitude, latitude)
        index, support = index_at(squares, point=[longitude, latitude])
        assert index == stored_numbers(row, column) / 10000.
        assert support == dict(squares=1, squares_with_a_value=1, lowest_index=index, highest_index=index)
        # Every place inside the same square has the same index, up to its edges.
        west, north = -180 + column * step, 90 - row * step
        for east_share, south_share in ((.001, .001), (.999, .001), (.001, .999), (.999, .999), (.5, .5)):
            assert index_at(squares, point=[west + east_share * step, north - south_share * step])[0] == index
        # Just beyond an edge lies the next square, which holds another number.
        assert index_at(squares, point=[west + 1.001 * step, north - .5 * step])[0] == stored_numbers(row, column + 1) / 10000.
        assert index_at(squares, point=[west + .5 * step, north - 1.001 * step])[0] == stored_numbers(row + 1, column) / 10000.
    for outside in ([8.88, 55.], [9.12, 55.], [9., 54.88], [9., 55.12]):
        with pytest.raises(ValueError, match="has no square at the point"):
            index_at(squares, point=outside)
    for nothing in (dict(), dict(point=[9., 55.], grid=squares)):
        with pytest.raises(ValueError, match="Give the point of a run at a point, or the grid of a run over an area"):
            index_at(squares, **nothing)


def landsat_grid(squares=120):
    """A grid of 30 m in UTM zone 32, turned against the squares of the product: 4 degrees west of its meridian."""
    return raster(np.ones((squares, squares)), Affine(30, 0, 243000, 0, -30, 6106600))


def test_the_index_over_an_area_is_the_mean_of_the_squares_that_the_area_touches():
    grid = landsat_grid()
    bounds = [float(value) for value in grid.rio.bounds()]
    from rasterio.warp import transform_bounds
    extent = transform_bounds(grid.rio.crs, "EPSG:4326", *bounds, densify_pts=21)
    squares = field()(extent, None)
    touched = squares_touched(bounds, str(grid.rio.crs), squares)
    # 3.6 km on squares of about 0.5 by 0.9 km: some squares of the window are not touched by the turned area.
    assert 20 < len(touched) < squares.size
    row, column = square_of(squares.x.values[0], squares.y.values[0])
    numbers = np.array([stored_numbers(row + r, column + c) for r, c in touched]) / 10000.
    index, support = index_at(squares, grid=grid)
    # The mean is rounded to 6 decimals, so that it is one number on every machine.
    assert index == round(float(numbers.mean()), 6) and index == pytest.approx(numbers.mean(), abs=5e-7)
    assert support == dict(squares=len(touched), squares_with_a_value=len(touched), lowest_index=numbers.min(), highest_index=numbers.max())
    # Squares without a value are left out of the mean and counted.
    first = touched[0]
    lost = field(lambda rows, columns: np.where((rows == row + first[0]) & (columns == column + first[1]), -1, stored_numbers(rows, columns)))(extent, None)
    index, support = index_at(lost, grid=grid)
    assert index == round(float(numbers[1:].mean()), 6) and (support["squares"], support["squares_with_a_value"]) == (len(touched), len(touched) - 1)
    # A point on that square has no index: the squares beside it are no answer for it.
    centre = [-180 + (column + first[1] + .5) * STEP, 90 - (row + first[0] + .5) * STEP]
    with pytest.raises(ValueError, match="has no value there, as over the sea"):
        index_at(lost, point=centre)
    assert index_at(squares, point=centre)[0] == numbers[0]
    sea = field(lambda rows, columns: np.full(np.shape(rows), -1))(extent, None)
    for place in (dict(grid=grid), dict(point=[float(sea.x[2]), float(sea.y[2])])):
        with pytest.raises(ValueError, match="has no value there, as over the sea"):
            index_at(sea, **place)


# ---------------------------------------------------------------------------------------------------------
# The record


@pytest.fixture
def product(monkeypatch):
    """The Global Aridity Index of these tests: a number of its own in every square; the list holds the requests."""
    asked = []
    monkeypatch.setattr(aridity_bound, "read_squares", field(asked=asked))
    return asked


def test_a_stated_index_gives_the_record_without_a_request(tmp_path, product):
    record = derive(tmp_path / "bound", name="farm", aridity_index=.45)
    assert product == [] and record["dry_reference_factor"] == pytest.approx(.75, abs=1e-12)
    assert record["aridity"]["index"] == .45 and record["site"] == "farm"
    assert record["sources"] == [dict(name="Aridity index stated by the user")]
    assert load_reference(tmp_path / "bound/reference.json") == record
    made = json.loads((tmp_path / "bound/derivation.json").read_text())
    assert made == dict(
        bound="aridity", request=dict(bound="aridity", name="farm", stated_index=.45), aridity_index=.45, stated=True,
        dry_reference_factor=record["dry_reference_factor"],
        rule=dict(dry_factor=.5, up_to_index=.4, wilting_point_from_index=.5, between="a straight line"),
        source=dict(name="Aridity index stated by the user"), reference=str(tmp_path / "bound/reference.json"),
        reference_sha256=sha256(tmp_path / "bound/reference.json"), artifact_id=record["artifact_id"])
    assert sorted(path.name for path in (tmp_path / "bound").iterdir()) == ["derivation.json", "reference.json"]
    # A stated index goes before the place: nothing is read at the point either.
    with_place = derive(tmp_path / "placed", name="farm", aridity_index=.45, point=[9.05, 55.03], gee_project="test-project")
    assert product == [] and with_place["dry_reference_factor"] == record["dry_reference_factor"]
    assert json.loads((tmp_path / "placed/derivation.json").read_text())["request"] == dict(
        bound="aridity", name="farm", stated_index=.45, point=[9.05, 55.03])
    for index in (-.1, float("nan"), "0.45", True):
        with pytest.raises(ValueError, match="number of 0 or more"):
            derive(tmp_path / "refused", name="farm", aridity_index=index)
    assert not (tmp_path / "refused").exists()
    # An index of 0 is a stated index as any other: the driest place, and no reason to read the map.
    driest = derive(tmp_path / "driest", name="farm", aridity_index=0, point=[9.05, 55.03], gee_project="test-project")
    assert product == [] and driest["aridity"]["index"] == 0. and driest["dry_reference_factor"] == .5
    made = json.loads((tmp_path / "driest/derivation.json").read_text())
    assert made["stated"] is True and made["request"] == dict(bound="aridity", name="farm", stated_index=0., point=[9.05, 55.03])
    assert derive(tmp_path / "driest", name="farm", aridity_index=0., point=[9.05, 55.03]) == driest and product == []


def test_the_record_at_a_point_takes_the_square_that_holds_the_point(tmp_path, product):
    longitude, latitude = 9.0431, 54.9787
    record = derive(tmp_path / "bound", name="probe", gee_project="test-project", point=[longitude, latitude])
    index = stored_numbers(*square_of(longitude, latitude)) / 10000.
    assert product == [([longitude, latitude, longitude, latitude], "test-project")]
    assert record["aridity"]["index"] == index and record["dry_reference_factor"] == .5 and index < .4
    source = record["sources"][0]
    assert source["earth_engine_asset"] == ASSET and source["support"] == "the square of the product that holds the point"
    assert source["name"] == "Global Aridity Index and Potential Evapotranspiration Database, version 3"
    assert "10.1038/s41597-022-01493-1" in source["reference"] and source["licence"] == "CC BY 4.0"
    assert (source["squares"], source["squares_with_a_value"], source["lowest_index"], source["highest_index"]) == (1, 1, index, index)
    made = json.loads((tmp_path / "bound/derivation.json").read_text())
    assert made["request"] == dict(bound="aridity", name="probe", point=[longitude, latitude], asset=ASSET)
    assert (made["bound"], made["point"], made["aridity_index"], made["stated"], made["squares"]) == ("aridity", [longitude, latitude], index, False, 1)
    assert made["artifact_id"] == record["artifact_id"] and made["reference_sha256"] == sha256(tmp_path / "bound/reference.json")


def test_the_record_over_an_area_takes_the_mean_of_the_squares_that_the_area_touches(tmp_path, product):
    grid = landsat_grid()
    record = derive(tmp_path / "bound", name="field", gee_project="test-project", grid=grid)
    bounds = [float(value) for value in grid.rio.bounds()]
    (extent, project), = product
    squares = field()(extent, None)
    row, column = square_of(squares.x.values[0], squares.y.values[0])
    numbers = np.array([stored_numbers(row + r, column + c) for r, c in squares_touched(bounds, str(grid.rio.crs), squares)]) / 10000.
    assert project == "test-project" and record["aridity"]["index"] == round(float(numbers.mean()), 6)
    source = record["sources"][0]
    assert source["support"] == "the mean of the squares of the product that the area of the run touches"
    assert (source["squares"], source["lowest_index"], source["highest_index"]) == (len(numbers), numbers.min(), numbers.max())
    made = json.loads((tmp_path / "bound/derivation.json").read_text())
    assert made["request"] == dict(bound="aridity", name="field", area_bounds=bounds, area_crs="EPSG:32632", asset=ASSET)
    assert made["area_bounds"] == bounds and "point" not in made


def test_a_folder_with_the_record_of_the_same_request_is_left_as_it_is(tmp_path, product):
    folder, place = tmp_path / "bound", dict(name="probe", gee_project="test-project", point=[9.0431, 54.9787])
    record = derive(folder, **place)
    before = {path.name: (sha256(path), path.stat().st_mtime_ns) for path in folder.iterdir()}
    assert derive(folder, **place) == record and len(product) == 1
    assert {path.name: (sha256(path), path.stat().st_mtime_ns) for path in folder.iterdir()} == before
    # Another name, another place or a stated index is another request, and the record is written anew.
    assert derive(folder, **dict(place, name="other"))["site"] == "other" and len(product) == 2
    moved = derive(folder, **dict(place, name="other", point=[9.0431, 54.9987]))
    assert moved["aridity"]["index"] != record["aridity"]["index"] and len(product) == 3
    stated = derive(folder, name="other", aridity_index=.47, point=[9.0431, 54.9987])
    assert stated["aridity"]["index"] == .47 and len(product) == 3
    assert derive(folder, **dict(place, name="other", point=[9.0431, 54.9987])) == moved and len(product) == 4
    # A record that was changed after it was written is not kept.
    path = folder / "reference.json"
    path.write_text(path.read_text().replace('"other"', '"another"'))
    assert derive(folder, **dict(place, name="other", point=[9.0431, 54.9987])) == moved and len(product) == 5
    assert load_reference(path) == moved
    # Nor is a record that was changed and sealed again, which the package would take: the account knows its checksum.
    resealed_record = dict(json.loads(path.read_text()), site="another")
    from pysweb.swb.formulation import canonical_id as sealed
    resealed_record["artifact_id"] = sealed(resealed_record)
    path.write_text(json.dumps(resealed_record))
    assert load_reference(path)["site"] == "another"
    assert derive(folder, **dict(place, name="other", point=[9.0431, 54.9987])) == moved and load_reference(path) == moved
    product.pop()
    # A record of another rule under an account that still fits it is refused by the package, and written anew.
    from pysweb.swb.formulation import canonical_id
    other_rule = json.loads(path.read_text())
    other_rule["aridity"]["dry_end"] = .3
    other_rule["artifact_id"] = canonical_id(other_rule)
    path.write_text(json.dumps(other_rule))
    account = json.loads((folder / "derivation.json").read_text())
    (folder / "derivation.json").write_text(json.dumps(dict(account, reference_sha256=sha256(path))))
    with pytest.raises(ValueError, match="another aridity rule"):
        load_reference(path)
    assert derive(folder, **dict(place, name="other", point=[9.0431, 54.9987])) == moved and len(product) == 6
    # A damaged account is no reason to stop either.
    (folder / "derivation.json").write_text("{")
    assert derive(folder, **dict(place, name="other", point=[9.0431, 54.9987])) == moved and len(product) == 7
    assert json.loads((folder / "derivation.json").read_text())["artifact_id"] == moved["artifact_id"]


def test_a_place_without_an_index_names_the_reason_and_the_way_out(tmp_path, monkeypatch):
    monkeypatch.setattr(aridity_bound, "read_squares", field(lambda rows, columns: np.full(np.shape(rows), -1)))
    way_out = (r'State the index \(model.aridity_index in a configuration, --aridity-index on the command line\), or name another '
               r'dry bound as model.dry_bound: "half-wilting-point", "gssm1km" or "wilting-point"\.$')
    with pytest.raises(ValueError, match=r"^The aridity index cannot be read at \[160.0, -35.0\]: the Global Aridity Index has no value "
                                         r"there, as over the sea\. " + way_out):
        derive(tmp_path / "sea", name="sea", gee_project="test-project", point=[160., -35.])
    with pytest.raises(ValueError, match=r"^The aridity index cannot be read for the area of the run: .*as over the sea\. " + way_out):
        derive(tmp_path / "sea", name="sea", gee_project="test-project", grid=landsat_grid())
    assert not (tmp_path / "sea").exists()
    with pytest.raises(ValueError, match="Give the aridity index, the point of a run at a point, or the grid of a run over an area"):
        derive(tmp_path / "sea", name="sea", gee_project="test-project")
    # No answer of Earth Engine, as without an account: the same way out, and one full stop.
    def no_service(extent, gee_project):
        raise RuntimeError("Failed to initialize Earth Engine with project ''.")
    monkeypatch.setattr(aridity_bound, "read_squares", no_service)
    with pytest.raises(RuntimeError, match=r"^The aridity index cannot be read at \[9.0, 55.0\]: Failed to initialize Earth Engine with "
                                           r"project ''\. " + way_out):
        derive(tmp_path / "sea", name="sea", gee_project="", point=[9., 55.])
    monkeypatch.setattr(aridity_bound, "read_squares", lambda extent, gee_project: (_ for _ in ()).throw(ServiceRefusal("Image.load: not found")))
    with pytest.raises(RuntimeError, match=r"^The aridity index cannot be read for the area of the run: Image.load: not found\. " + way_out):
        derive(tmp_path / "sea", name="sea", gee_project="test-project", grid=landsat_grid())
    assert not (tmp_path / "sea").exists()
    with pytest.raises(ValueError, match="Give the point of a run at a point, or the grid of a run over an area"):
        derive(tmp_path / "sea", name="sea", gee_project="test-project", point=[9., 55.], grid=landsat_grid())


def test_the_command_writes_the_record_of_a_stated_index_or_of_a_point(tmp_path, product, capsys):
    assert cli.COMMANDS["dry-bound"][:2] == ("pysweb.aridity_bound", "main")
    assert cli.main(["dry-bound", "--name", "farm", "--aridity-index", "0.45", "--output-dir", str(tmp_path / "stated")]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["Aridity index 0.4500: the upper soil dries to 0.7500 of its wilting point",
                       f"Wrote {tmp_path / 'stated/reference.json'}"]
    assert load_reference(tmp_path / "stated/reference.json")["aridity"]["index"] == .45 and product == []
    assert cli.main(["dry-bound", "--name", "probe", "--point", "9.0431", "54.9787", "--gee-project", "test-project",
                     "--output-dir", str(tmp_path / "point")]) == 0
    index = stored_numbers(*square_of(9.0431, 54.9787)) / 10000.
    assert capsys.readouterr().out.splitlines()[0] == f"Aridity index {index:.4f}: the upper soil dries to 0.5000 of its wilting point"
    assert product == [([9.0431, 54.9787, 9.0431, 54.9787], "test-project")]
    for arguments, message in (
            (["--name", "probe", "--point", "9.0431", "54.9787"], "--point needs --gee-project"),
            (["--name", "probe", "--aridity-index", "-0.2"], "number of 0 or more"),
            (["--name", "probe"], "one of the arguments --aridity-index --point is required"),
            (["--name", "probe", "--aridity-index", "0.3", "--point", "9", "55"], "not allowed with argument")):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["dry-bound", *arguments, "--output-dir", str(tmp_path / "refused")])
        assert stopped.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "refused").exists()


def test_the_command_ends_with_the_message_where_earth_engine_gives_no_answer(tmp_path, monkeypatch, capsys):
    def no_service(extent, gee_project):
        raise ServiceRefusal("Not signed up for Earth Engine")
    monkeypatch.setattr(aridity_bound, "read_squares", no_service)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["dry-bound", "--name", "probe", "--point", "9", "55", "--gee-project", "test-project", "--output-dir", str(tmp_path / "out")])
    printed = capsys.readouterr().err
    assert stopped.value.code == 2 and "The aridity index cannot be read at [9.0, 55.0]: Not signed up for Earth Engine. State the index" in printed
    assert "--aridity-index on the command line" in printed and not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------------------
# The rule in the workflow


def test_a_run_takes_the_index_of_its_place_and_the_factor_that_follows(tmp_path, monkeypatch):
    """Dry, between and wetter: the square that holds the point decides, and its neighbours hold other numbers."""
    for label, number, factor in (("dry", 3000, .5), ("between", 4500, .75), ("wetter", 8000, 1.)):
        base, (longitude, latitude) = workflow_inputs(tmp_path / label)
        # The numbers of the product are moved so that the square of the point holds the number of this case.
        shift = number - stored_numbers(*square_of(longitude, latitude))
        asked = []
        monkeypatch.setattr(aridity_bound, "read_squares", field(lambda rows, columns: stored_numbers(rows, columns) + shift, asked))
        config = configuration(tmp_path / label, base, f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\"")
        assert chosen_dry_bound(config) == "aridity" and derives_dry_bound(config) and not configured_study(config)
        plan = run_config(config, ["preprocess", "run"])
        assert plan["run_settings"]["dry_bound"] == aridity_words(base)
        record = json.loads((base / "dry_bound/reference.json").read_text())
        assert record["aridity"]["index"] == number / 10000. and record["site"] == "native"
        assert record["dry_reference_factor"] == pytest.approx(factor, abs=1e-12)
        assert bound_of(base) == (record["dry_reference_factor"], record["artifact_id"], None)
        assert asked == [([longitude, latitude, longitude, latitude], "test-project")]
        # The run stage alone reads the record and asks nothing.
        run_config(config, ["run"])
        assert len(asked) == 1 and bound_of(base)[1] == record["artifact_id"]


def test_an_area_takes_the_mean_index_of_the_squares_that_it_touches(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(aridity_bound, "read_squares", field(asked=asked))
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300")
    assert run_config(config, ["preprocess", "run"])["run_settings"]["dry_bound"] == aridity_words(base, "over the area of the run")
    made = json.loads((base / "dry_bound/derivation.json").read_text())
    bounds = [498200 + 56 * 30, 6101800 - 65 * 30, 498200 + 66 * 30, 6101800 - 55 * 30]
    assert made["area_bounds"] == bounds and made["area_crs"] == "EPSG:32632"
    squares = field()(asked[0][0], None)
    row, column = square_of(squares.x.values[0], squares.y.values[0])
    numbers = np.array([stored_numbers(row + r, column + c) for r, c in squares_touched(bounds, "EPSG:32632", squares)]) / 10000.
    # 300 m lie in 1 to 4 squares of the product.
    assert 1 <= len(numbers) <= 4 == max(4, len(numbers)) and made["squares"] == len(numbers)
    assert made["aridity_index"] == round(float(numbers.mean()), 6)
    assert bound_of(base)[:2] == (made["dry_reference_factor"], made["artifact_id"])


def test_a_stated_index_needs_no_request_and_is_the_bound_of_the_run(tmp_path, aridity_stand_in):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]", "[model]\naridity_index = 0.45\n")
    assert config["model"]["aridity_index"] == .45 and chosen_dry_bound(config) == "aridity"
    plan = run_config(config, ["preprocess", "run"])
    assert plan["run_settings"]["dry_bound"] == ("aridity rule, from the stated aridity index of 0.45 (dry factor 0.75); "
                                                 f"record in {base / 'dry_bound/reference.json'}")
    record = json.loads((base / "dry_bound/reference.json").read_text())
    assert aridity_stand_in == [] and record["sources"] == [dict(name="Aridity index stated by the user")]
    assert bound_of(base) == (pytest.approx(.75, abs=1e-12), record["artifact_id"], None)
    # The word of the default may be written out, with or without the index.
    named = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]", '[model]\ndry_bound = "aridity"\naridity_index = 0.45\n')
    assert chosen_dry_bound(named) == "aridity" and run_config(named, ["run"])["run_settings"] == plan["run_settings"]
    # An index of 0 is stated as any other: nothing is read, and the plan says so.
    for written in ("0", "0.0"):
        driest = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]", f"[model]\naridity_index = {written}\n")
        assert run_config(driest, ["preprocess", "run"])["run_settings"]["dry_bound"] == (
            f"aridity rule, from the stated aridity index of 0 (dry factor 0.5); record in {base / 'dry_bound/reference.json'}")
        record = json.loads((base / "dry_bound/reference.json").read_text())
        assert aridity_stand_in == [] and record["aridity"]["index"] == 0. and bound_of(base) == (.5, record["artifact_id"], None)
    # The record of a stated 0 is no record of the map, and the other way round.
    from_the_map = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]")
    with pytest.raises(ValueError, match="was written for another dry bound, another place or another run"):
        run_config(from_the_map, ["run"])
    run_config(from_the_map, ["preprocess"])
    with pytest.raises(ValueError, match="was written for another dry bound, another place or another run"):
        run_config(driest, ["run"])


REFUSED = (r"dry_bound/reference.json was written for another dry bound, another place or another run than this configuration "
           r"names; run the preprocess stage again")


def test_a_record_of_another_setting_is_not_taken_by_a_later_stage(tmp_path, aridity_stand_in):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    place = f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\""
    from_the_map = configuration(tmp_path, base, place)
    with pytest.raises(FileNotFoundError, match=r'dry_bound/reference.json: the preprocess stage writes the dry bound of the run\. Run that '
                                                r'stage first, or name a bound that needs no record: model.dry_bound = "half-wilting-point"'):
        run_config(from_the_map, ["run"])
    run_config(from_the_map, ["preprocess", "run"])
    path = base / "dry_bound/reference.json"
    written = json.loads(path.read_text())
    assert written["aridity"]["index"] == .3 and len(aridity_stand_in) == 1 and bound_of(base)[:2] == (.5, written["artifact_id"])
    # A stated index is another request than the index of the map, also where the 2 numbers agree.
    for settings, soil in (("[model]\naridity_index = 0.3\n", None), ("[model]\naridity_index = 0.47\n", None),
                           ('[model]\ndry_bound = "gssm1km"\n', OPENLANDMAP)):
        with pytest.raises(ValueError, match=REFUSED):
            run_config(configuration(tmp_path, base, place, settings, soil), ["run"])
    # A record that was changed by hand is not taken either.
    original = path.read_text()
    path.write_text(original.replace('"native"', '"elsewhere"'))
    with pytest.raises(ValueError, match=REFUSED):
        run_config(from_the_map, ["run"])
    path.write_text(original)
    run_config(from_the_map, ["run"])
    # A stated index replaces the record at the preprocess stage, and then the map is the other setting.
    stated = configuration(tmp_path, base, place, "[model]\naridity_index = 0.47\n")
    run_config(stated, ["preprocess", "run"])
    replaced = json.loads(path.read_text())
    assert replaced["aridity"]["index"] == .47 and len(aridity_stand_in) == 1
    assert bound_of(base) == (pytest.approx(.85, abs=1e-12), replaced["artifact_id"], None)
    with pytest.raises(ValueError, match=REFUSED):
        run_config(from_the_map, ["run"])
    # A bound that needs no record leaves the record aside.
    run_config(configuration(tmp_path, base, place, '[model]\ndry_bound = "half-wilting-point"\n'), ["run"])
    assert bound_of(base) == (.5, "half-wilting-point-v1", None)
    run_config(configuration(tmp_path, base, place, '[model]\ndry_bound = "wilting-point"\n'), ["run"])
    assert bound_of(base) == (1., "half-wilting-point-v1", "wilting-point") and json.loads(path.read_text()) == replaced


def test_a_record_of_another_place_or_another_run_is_not_taken_by_a_later_stage(tmp_path, aridity_stand_in):
    """The record in the folder of a run has to be the one that this run wrote for its place."""
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    place = f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\""
    config = configuration(tmp_path, base, place)
    run_config(config, ["preprocess", "run"])
    folder = base / "dry_bound"
    kept = {name: (folder / name).read_text() for name in ("reference.json", "derivation.json")}

    def restored():
        for name, text in kept.items():
            (folder / name).write_text(text)
        run_config(config, ["run"])

    # A record that the command wrote for another place, into the folder of this run.
    derive(folder, name="native", gee_project="test-project", point=[longitude + .2, latitude + .1])
    with pytest.raises(ValueError, match=REFUSED):
        run_config(config, ["run"])
    restored()
    # A record of the same place under another name.
    derive(folder, name="elsewhere", gee_project="test-project", point=[longitude, latitude])
    with pytest.raises(ValueError, match=REFUSED):
        run_config(config, ["run"])
    restored()
    # A record of the rule for a wetter place, valid in itself and under the name of this run, in the place of the
    # record that the stage wrote: the account holds the checksum of the record that belongs to it.
    from pysweb.swb.references import aridity_reference
    (folder / "reference.json").write_text(json.dumps(aridity_reference(.8, site="native", source=dict(name="Aridity index stated by the user"))))
    assert load_reference(folder / "reference.json")["dry_reference_factor"] == 1.
    with pytest.raises(ValueError, match=REFUSED):
        run_config(config, ["run"])
    restored()
    # An account without the word of its bound, as an earlier form wrote it, or one that cannot be read.
    account = json.loads(kept["derivation.json"])
    (folder / "derivation.json").write_text(json.dumps({key: value for key, value in account.items() if key != "bound"}))
    with pytest.raises(ValueError, match=REFUSED):
        run_config(config, ["run"])
    (folder / "derivation.json").write_text("{")
    with pytest.raises(ValueError, match=REFUSED):
        run_config(config, ["run"])
    # Without the account, the record alone is no record of this run.
    (folder / "derivation.json").unlink()
    with pytest.raises(FileNotFoundError, match="the preprocess stage writes the dry bound of the run"):
        run_config(config, ["run"])
    restored()

    # Over an area, the area of the record has to be the area of the run.
    area_base, _ = workflow_inputs(tmp_path / "area")
    area = configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300")
    run_config(area, ["preprocess", "run"])
    made = area_base / "dry_bound/derivation.json"
    account = json.loads(made.read_text())
    run_config(area, ["run"])
    for changed in (dict(area_bounds=[value + 30. for value in account["area_bounds"]]), dict(area_crs="EPSG:32633"),
                    dict(area_bounds=None), dict(point=account["area_bounds"][:2], area_bounds=None)):
        made.write_text(json.dumps({**account, **changed}))
        with pytest.raises(ValueError, match=REFUSED):
            run_config(area, ["run"])
    # A coordinate that differs in a digit beyond the millimetre is the same area.
    made.write_text(json.dumps(dict(account, area_bounds=[value + 1e-8 for value in account["area_bounds"]])))
    run_config(area, ["run"])


def test_the_stages_of_a_fit_take_the_record_of_the_run(tmp_path, aridity_stand_in, monkeypatch):
    """The benchmark, the fit and the run each receive the record that the preprocess stage wrote."""
    import pysweb.swb

    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300\ngee_project = \"test-project\"",
                           '[calibration]\nenabled = true\nstart = "2020-01-02"\nend = "2020-01-04"\n[model]\naridity_index = 0.45\n')
    # The reference soil moisture of the fit is present, so nothing is fetched for it.
    squares = raster(np.ones((8, 12)), Affine(.008983152841195215, 0, 8.95, 0, -.008983152841195215, 55.07), "EPSG:4326")
    reference = (squares * .25).expand_dims(time=pd.date_range("2020-01-01", "2020-01-06")).rename("reference_ssm")
    reference.attrs["units"] = "m3 m-3"
    reference.to_netcdf(base / "inputs/reference_ssm_native.nc")
    order, fitted = [], []
    monkeypatch.setattr(pysweb.swb, "preprocess", lambda **settings: order.append(("preprocess", (base / "dry_bound/reference.json").exists())))
    monkeypatch.setattr(pysweb.swb, "calibrate", lambda **settings: fitted.append((settings.get("reference_file"), "benchmark_output" in settings)))
    run_config(config, ["preprocess"])
    # The record is written before the work of the stage begins.
    assert order == [("preprocess", True), ("preprocess", True)]
    record = str(base / "dry_bound/reference.json")
    run_config(config, ["benchmark"])
    run_config(config, ["calibrate"])
    assert fitted == [(record, True), (record, False)]
    assert json.loads((base / "dry_bound/reference.json").read_text())["dry_reference_factor"] == pytest.approx(.75, abs=1e-12)


def test_a_run_without_an_answer_of_earth_engine_stops_before_the_work_of_the_stage(tmp_path, monkeypatch):
    """With soil, rain and ET of one's own and no account, the stage names the way out at once."""
    import pysweb.swb

    def no_service(extent, gee_project):
        raise RuntimeError("Failed to initialize Earth Engine with project ''.")

    monkeypatch.setattr(aridity_bound, "read_squares", no_service)
    worked = []
    monkeypatch.setattr(pysweb.swb, "preprocess", lambda **settings: worked.append(settings))
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]")
    with pytest.raises(RuntimeError, match=r"The aridity index cannot be read at .*Failed to initialize Earth Engine with project ''\. "
                                           r"State the index \(model.aridity_index in a configuration"):
        run_config(config, ["preprocess"])
    assert worked == [] and not (base / "dry_bound").exists() and not (base / "run_inputs").exists()
    # The stated index is the way out, and so is a bound that needs no record.
    for settings in ("[model]\naridity_index = 0.3\n", '[model]\ndry_bound = "half-wilting-point"\n'):
        run_config(configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]", settings), ["preprocess"])
    assert len(worked) == 2


def test_the_workflow_hands_the_place_and_the_stated_index_to_the_derivation(tmp_path, monkeypatch):
    handed = []
    monkeypatch.setattr(aridity_bound, "derive", lambda directory, **options: handed.append(dict(directory=directory, **options)))
    base, (longitude, latitude) = workflow_inputs(tmp_path / "point")
    place = f"point = [{longitude!r}, {latitude!r}]\ngee_project = \"test-project\""
    run_config(configuration(tmp_path / "point", base, place), ["preprocess"])
    run_config(configuration(tmp_path / "point", base, f"point = [{longitude!r}, {latitude!r}]", "[model]\naridity_index = 0.45\n"), ["preprocess"])
    assert handed == [dict(directory=base / "dry_bound", gee_project="test-project", name="native", point=[longitude, latitude], aridity_index=None),
                      dict(directory=base / "dry_bound", gee_project="", name="native", point=[longitude, latitude], aridity_index=.45)]
    area_base, _ = workflow_inputs(tmp_path / "area")
    run_config(configuration(tmp_path / "area", area_base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300\ngee_project = \"test-project\""),
               ["preprocess"])
    grid = handed[2].pop("grid")
    assert handed[2] == dict(directory=area_base / "dry_bound", gee_project="test-project", name="native", aridity_index=None)
    assert (grid.sizes["y"], grid.sizes["x"]) == (10, 10) and str(grid.rio.crs) == "EPSG:32632"


@pytest.mark.parametrize(
    "settings, soil, message",
    [
        ('[model]\ndry_bound = "gssm1km"\naridity_index = 0.3\n', OPENLANDMAP, "model.aridity_index belongs to the aridity rule"),
        ('[model]\ndry_bound = "half-wilting-point"\naridity_index = 0.3\n', None, "model.aridity_index belongs to the aridity rule"),
        # An index of 0 is a stated index as well.
        ('[model]\ndry_bound = "half-wilting-point"\naridity_index = 0\n', None, "model.aridity_index belongs to the aridity rule"),
        ('[model]\nreference_file = "record.json"\naridity_index = 0.0\n', None, "model.aridity_index belongs to the aridity rule"),
        ('[model]\ndry_bound = "wilting-point"\naridity_index = 0.3\n', None, "model.aridity_index belongs to the aridity rule"),
        ('[model]\nreference_file = "record.json"\naridity_index = 0.3\n', None, "model.aridity_index belongs to the aridity rule"),
        ('[model]\nextraction_threshold = "wilting-point"\naridity_index = 0.3\n', None, "model.aridity_index belongs to the aridity rule"),
        ("[model]\naridity_index = -0.1\n", None, "model.aridity_index is a number of 0 or more"),
        ('[model]\naridity_index = "0.3"\n', None, "model.aridity_index is a number of 0 or more"),
        ("[model]\naridity_index = true\n", None, "model.aridity_index is a number of 0 or more"),
        ("[model]\naridity_index = nan\n", None, "model.aridity_index is a number of 0 or more"),
        ('[model]\ndry_bound = "aridity"\nreference_file = "record.json"\n', None, "Name the dry bound once"),
        # The record of GSSM1km names its squares, and a fit takes the cells of its own support.
        ('[model]\ndry_bound = "gssm1km"\n[calibration]\nenabled = true\nstart = "2020-01-02"\nend = "2020-01-04"\n', OPENLANDMAP,
         "The dry bound from GSSM1km is not available with an enabled calibration"),
    ],
)
def test_a_stated_index_belongs_to_the_rule_and_is_a_number_of_0_or_more(tmp_path, settings, soil, message):
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    with pytest.raises(ValueError, match=message):
        configuration(tmp_path, base, f"center = [{longitude!r}, {latitude!r}]\nchip_size_m = 300", settings, soil)


@pytest.mark.parametrize(
    "changes, bound, study",
    [
        ({}, "aridity", False),
        ({"model": {"dry_bound": "aridity"}}, "aridity", False),
        ({"model": {"aridity_index": .3}}, "aridity", False),
        # The rain settings alone do not make a study.
        ({"forcing": {"precipitation": {"product": "era5-land", "effective_rainfall": "none"}}}, "aridity", False),
        ({"calibration": {"enabled": True}}, "aridity", False),
        ({"spinup": {"enabled": False}}, "aridity", False),
        ({"model": {"dry_bound": "gssm1km"}}, "gssm1km", False),
        ({"model": {"dry_bound": "half-wilting-point"}}, "half-wilting-point", False),
        ({"model": {"dry_bound": "wilting-point"}}, "wilting-point", False),
        # A record or a threshold of its own states the bound of a run.
        ({"model": {"reference_file": "record.json"}}, None, False),
        ({"model": {"extraction_threshold": "wilting-point"}}, None, False),
        # The threshold of the reference is the threshold of every bound but the wilting point: the rule stays.
        ({"model": {"extraction_threshold": "reference"}}, "aridity", False),
        ({"model": {"extraction_threshold": "reference", "aridity_index": .3}}, "aridity", False),
        # An empty name is no record.
        ({"model": {"reference_file": ""}}, "aridity", False),
        # The legacy grid has no stage for a record, whatever the configuration names.
        ({"run": {"name": "run", "extent": [9., 55., 9.1, 55.1], "grid_mode": "legacy", "resolution": .01}}, None, False),
        ({"run": {"name": "run", "extent": [9., 55., 9.1, 55.1], "grid_mode": "legacy"}, "model": {"dry_bound": "aridity"}}, None, False),
        # A configured study states its bound by a record, and its compute stages ask nothing.
        ({"forcing": {"retrieval": {"meteorology_files": {"tmax": "tmax.nc"}}}}, None, True),
        ({"forcing": {"retrieval": {"meteorology_files": {"precipitation": "rain.nc"}}}}, None, True),
        ({"forcing": {"peer_runs": []}}, None, True),
        ({"forcing": {"precipitation": {}, "precipitation_qc": {}}}, None, True),
        ({"forcing": {"reconstruction": {"partition": "development"}}}, None, True),
        ({"spinup": {"enabled": True, "source_year": 2020, "repeats": 2, "tolerance": .01, "minimum_fraction": .9}}, None, True),
        ({"model": {"site_calibration_file": "site-calibration.json"}}, None, True),
        # Its own word still counts in a study.
        ({"forcing": {"peer_runs": []}, "model": {"dry_bound": "aridity"}}, "aridity", True),
    ],
)
def test_a_run_takes_the_rule_unless_it_states_its_bound_or_belongs_to_a_configured_study(changes, bound, study):
    config = {"run": {"name": "run", "point": [9., 55.]}, "model": {}, **changes}
    assert chosen_dry_bound(config) == bound and configured_study(config) == study
    assert derives_dry_bound(config) == (bound in ("aridity", "gssm1km"))


LEGACY = '''[run]
name = "legacy"
root = "{root}"
start = "2020-01-01"
end = "2020-01-06"
extent = [9.0, 55.0, 9.1, 55.1]
resolution = 0.01

[soil]
source = "custom"

[model]
{model}
'''


def test_the_legacy_grid_takes_no_word_of_a_dry_bound(tmp_path):
    """That grid has no stage that writes a record: the 2 settings are refused when the configuration is read."""
    path = tmp_path / "legacy.toml"
    for model in ('dry_bound = "aridity"', 'dry_bound = "half-wilting-point"', 'dry_bound = "wilting-point"', "aridity_index = 0.3",
                  'dry_bound = "aridity"\naridity_index = 0.3'):
        path.write_text(LEGACY.format(root=tmp_path, model=model))
        with pytest.raises(ValueError, match=r"model.dry_bound and model.aridity_index belong to the native grid of Landsat\. A run on the "
                                             r"legacy grid \(run.resolution\) takes a reference record as model.reference_file"):
            load_config(path)
    # Without them the configuration loads, and the run takes the factor of the package or its record.
    for model in ("", 'reference_file = "record.json"'):
        path.write_text(LEGACY.format(root=tmp_path, model=model))
        config = load_config(path)
        assert config["run"]["grid_mode"] == "legacy" and chosen_dry_bound(config) is None and not derives_dry_bound(config)
        assert "run_settings" not in run_config(config, dry_run=True)


def test_a_study_takes_the_rule_by_its_own_word_only(tmp_path):
    from tests.workflows.test_site_calibration_workflow import write_toml

    # A forcing table beyond the rain marks the study.
    mark = "[forcing]\npeer_runs = []"
    plain = load_config(write_toml(tmp_path, "", forcing=mark))
    assert configured_study(plain) and chosen_dry_bound(plain) is None and not derives_dry_bound(plain)
    # A stated index without the word would be read and never used.
    with pytest.raises(ValueError, match=r'model.aridity_index belongs to the aridity rule\. .*a configured study that takes the rule '
                                         r'writes model.dry_bound = "aridity" beside it'):
        load_config(write_toml(tmp_path, "aridity_index = 0.3", forcing=mark))
    named = load_config(write_toml(tmp_path, 'dry_bound = "aridity"\naridity_index = 0.3', forcing=mark))
    assert configured_study(named) and chosen_dry_bound(named) == "aridity" and derives_dry_bound(named)
    # The wilting point is refused with a repeated spin-up under either of its names.
    spinup = "\n[spinup]\nenabled = true\nsource_years = [2020]\nrepeats = 2\ntolerance = 0.01\nminimum_fraction = 0.9\n"
    for model in ('dry_bound = "wilting-point"', 'extraction_threshold = "wilting-point"'):
        path = write_toml(tmp_path, model)
        path.write_text(path.read_text() + spinup)
        with pytest.raises(ValueError, match="cannot be combined with an enabled spin-up"):
            load_config(path)


def test_the_threshold_of_the_reference_written_out_keeps_the_rule(tmp_path, aridity_stand_in):
    """`extraction_threshold = "reference"` is the threshold of every bound but the wilting point."""
    base, (longitude, latitude) = workflow_inputs(tmp_path)
    place = f"point = [{longitude!r}, {latitude!r}]"
    written_out = configuration(tmp_path, base, place, '[model]\nextraction_threshold = "reference"\n')
    assert chosen_dry_bound(written_out) == "aridity"
    assert run_config(written_out, ["preprocess", "run"])["run_settings"]["dry_bound"] == aridity_words(base)
    record = json.loads((base / "dry_bound/reference.json").read_text())
    assert bound_of(base) == (.5, record["artifact_id"], None) and len(aridity_stand_in) == 1
    stated = configuration(tmp_path, base, place, '[model]\nextraction_threshold = "reference"\naridity_index = 0.45\n')
    assert run_config(stated, ["preprocess", "run"])["run_settings"]["dry_bound"].startswith("aridity rule, from the stated aridity index of 0.45")
    assert bound_of(base)[0] == pytest.approx(.75, abs=1e-12) and len(aridity_stand_in) == 1


def test_a_configured_study_asks_nothing_in_its_compute_stages(tmp_path, aridity_stand_in, monkeypatch):
    """The preprocess stage of a study, as the station workflow calls it, with the connection closed."""
    import pysweb.swb
    from pysweb.site_workflow import offline
    from pysweb.workflow_native import run_native

    base, (longitude, latitude) = workflow_inputs(tmp_path)
    config = configuration(tmp_path, base, f"point = [{longitude!r}, {latitude!r}]")
    monkeypatch.setattr(pysweb.swb, "preprocess", lambda **settings: None)
    study = dict(config, model=dict(config.get("model", {}), site_calibration_file=str(tmp_path / "site-calibration.json")))
    with offline():
        run_native(study, ["preprocess"])
    assert aridity_stand_in == [] and not (base / "dry_bound").exists()
    # The same run without the mark of a study writes its record.
    run_native(config, ["preprocess"])
    assert len(aridity_stand_in) == 1 and (base / "dry_bound/reference.json").exists()


def test_the_station_workflow_takes_a_record_of_the_rule_as_it_is(tmp_path):
    """A station plan names the record as its reference file and derives nothing."""
    from pysweb.site_workflow import references

    derive(tmp_path / "bound", name="station", aridity_index=.62)
    record = tmp_path / "bound/reference.json"
    (tmp_path / "run").mkdir()
    plan = dict(config_values=dict(model=dict(reference_file=str(record))), base=str(tmp_path / "run"))
    assert references(plan) == [tmp_path / "run/reference-validation.json"]
    assert json.loads((tmp_path / "run/reference-validation.json").read_text()) == dict(
        passed=True, mode="reuse_fixed", path=str(record), sha256=sha256(record))
    # A record that was changed after it was written is refused by the same stage.
    record.write_text(record.read_text().replace('"station"', '"elsewhere"'))
    with pytest.raises(ValueError, match="modified reference record of the aridity rule"):
        references(plan)
