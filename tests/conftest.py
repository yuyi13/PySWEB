"""
Script: conftest.py
Objective: Keep every test away from Earth Engine. A start of the service stops the test, so a request needs a stand-in of the test; and a stand-in gives one aridity index on the squares of the Global Aridity Index, so that a run of the tests takes the aridity rule without a connection.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: None.
Outputs: The fixtures no_earth_engine and aridity_stand_in, used by every test; the second gives the list of the extents that were asked for.
Usage: Loaded by pytest.
Dependencies: numpy, pytest; pysweb
"""

import numpy as np
import pytest

# The index of the stand-in lies in the dry range of the rule: the upper soil dries to half its wilting point.
STAND_IN_INDEX = 0.3
# The grid of the product as Earth Engine describes it: squares of 30 arc seconds from 180 W and 90 N.
STAND_IN_BAND = dict(crs="EPSG:4326", crs_transform=[1 / 120, 0, -180, 0, -1 / 120, 90], dimensions=[43200, 21600])


@pytest.fixture(autouse=True)
def aridity_stand_in(monkeypatch):
    """The Global Aridity Index of the tests: one index on every square, and a list of the extents asked for."""
    from pysweb import aridity_bound

    asked = []

    def read_squares(extent, gee_project):
        asked.append([float(value) for value in extent])
        _, _, columns, rows, transform = aridity_bound.native_window(extent, STAND_IN_BAND)
        return aridity_bound.squares_on_grid(np.full((rows, columns), STAND_IN_INDEX), transform)

    monkeypatch.setattr(aridity_bound, "read_squares", read_squares)
    return asked


@pytest.fixture(autouse=True)
def no_earth_engine(monkeypatch):
    """A test that starts Earth Engine stops there: on a machine that is signed in, the request would go through."""
    try:
        import ee
    except ImportError:
        return

    def refuse(*arguments, **settings):
        raise AssertionError("A test started Earth Engine; give the test a stand-in for the request")

    monkeypatch.setattr(ee, "Initialize", refuse)
