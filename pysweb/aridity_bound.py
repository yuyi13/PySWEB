"""
Script: aridity_bound.py
Objective: Write the dry bound of a run from the aridity of its place, the default of a workflow on the native grid. The dry reference factor is half the wilting point up to an aridity index of 0.4, rises in a straight line to the wilting point at an index of 0.5 and stays there. The index is read from the Global Aridity Index, version 3, at the point of a run or over its area, or it is stated by the user.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: An aridity index stated by the user; or the point (longitude, latitude) of a run at a point, or the grid of a run over an area, with an Earth Engine project, which serves the Global Aridity Index.
Outputs: A folder with reference.json (the reference record that the run stage reads) and derivation.json (the place, the squares of the index and the result in short).
Usage: Called by the workflow (pysweb workflow) at the start of the preprocess stage, for every run on the native grid that names no other dry bound and is no configured study; from the shell, pysweb dry-bound --name my_site --aridity-index 0.32 --output-dir dry_bound, or with --point LONGITUDE LATITUDE --gee-project PROJECT; from Python, pysweb.aridity_bound.derive(directory, name=..., aridity_index=...), or with point=[lon, lat] or grid=... and gee_project=...
Dependencies: numpy, xarray, rioxarray, rasterio, affine, earthengine-api; pysweb
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import xarray as xr
from affine import Affine
from rasterio.warp import transform_bounds

from pysweb.io.grids import intersecting_cells
from pysweb.io.provenance import atomic_json, sha256

# The Global Aridity Index, version 3 (Zomer et al., 2022), as an Earth Engine image of the community catalogue.
ASSET = "projects/sat-io/open-datasets/global_ai/global_ai_yearly"
# The product stores the index times 10,000 as whole numbers. Its largest number, 65,535, stands for every index
# from 6.5535, far above the indices at which the dry factor changes.
STORED_PER_UNIT = 10000.0
PRODUCT = dict(
    name="Global Aridity Index and Potential Evapotranspiration Database, version 3",
    quantity="Mean annual precipitation over reference evapotranspiration, 1970 to 2000, squares of 30 arc seconds",
    reference="Zomer, R. J., Xu, J. and Trabucco, A. (2022), Scientific Data, 9, 409, https://doi.org/10.1038/s41597-022-01493-1",
    data="https://doi.org/10.6084/m9.figshare.7504448",
    licence="CC BY 4.0",
    earth_engine_asset=ASSET)
STATED = dict(name="Aridity index stated by the user")
# Squares of the product that a request takes beyond the place, on every side.
MARGIN_SQUARES = 1
# How often a request is asked again after a fault of the service or the connection, with a pause that grows by
# this many seconds each time.
ATTEMPTS = 4
RETRY_PAUSE_SECONDS = 20
WAY_OUT = ('State the index (model.aridity_index in a configuration, --aridity-index on the command line), or name '
           'another dry bound as model.dry_bound: "half-wilting-point", "gssm1km" or "wilting-point".')


def _asked_again(request):
    """Ask Earth Engine; after a fault, ask again.

    Earth Engine reports a fault of the service, of the connection and of the request itself as exceptions of
    its own, which do not tell the 3 apart. Every fault is therefore asked again, and the last one is passed on.
    """
    for attempt in range(ATTEMPTS):
        try:
            return request()
        except Exception:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))


def native_window(extent, band):
    """Squares of the product that touch an extent, with a margin: first column and row, counts and the transform.

    `extent` is west, south, east, north in degrees; `band` is the description of the image band that Earth
    Engine gives, with the grid of the product.
    """
    west, south, east, north = (float(value) for value in extent)
    if not (np.isfinite([west, south, east, north]).all() and west <= east and south <= north):
        raise ValueError("the extent is west, south, east, north in degrees")
    step_x, shear_x, origin_x, shear_y, step_y, origin_y = (float(value) for value in band["crs_transform"])
    width, height = (int(value) for value in band["dimensions"])
    if band["crs"] != "EPSG:4326" or shear_x or shear_y or step_x <= 0 or step_y >= 0:
        raise ValueError("the grid of the Global Aridity Index is not the one that this module reads")
    # A small tolerance keeps an extent that ends on the edge of a square from taking one more square.
    first_column = int(np.floor((west - origin_x) / step_x + 1e-9))
    first_row = int(np.floor((origin_y - north) / -step_y + 1e-9))
    # A point has no width: it still takes the square that holds it.
    end_column = max(int(np.ceil((east - origin_x) / step_x - 1e-9)), first_column + 1)
    end_row = max(int(np.ceil((origin_y - south) / -step_y - 1e-9)), first_row + 1)
    column, row = max(0, first_column - MARGIN_SQUARES), max(0, first_row - MARGIN_SQUARES)
    last_column, last_row = min(width, end_column + MARGIN_SQUARES), min(height, end_row + MARGIN_SQUARES)
    if last_column <= column or last_row <= row:
        raise ValueError("the Global Aridity Index has no square there")
    transform = Affine(step_x, 0., origin_x + column * step_x, 0., step_y, origin_y + row * step_y)
    return column, row, last_column - column, last_row - row, transform


def read_squares(extent, gee_project):
    """The aridity index on the squares of the product that touch an extent (west, south, east, north).

    The squares are those of the product itself, 30 arc seconds wide, so no value is interpolated. A square
    without a value, as over the sea, is NaN.
    """
    import ee
    from pysweb.swb.preprocess import _initialize_ee

    _initialize_ee(gee_project)
    band = _asked_again(lambda: ee.Image(ASSET).select(0).getInfo())["bands"][0]
    _, _, columns, rows, transform = native_window(extent, band)
    # Squares without a value come as -1, which no index can be.
    image = ee.Image(ASSET).select(0).toInt32().unmask(-1).rename("aridity")
    request = dict(expression=image, fileFormat="NUMPY_NDARRAY",
                   grid=dict(dimensions=dict(width=columns, height=rows), crsCode="EPSG:4326",
                             affineTransform=dict(scaleX=transform.a, shearX=0, translateX=transform.c,
                                                  shearY=0, scaleY=transform.e, translateY=transform.f)))
    stored = np.asarray(_asked_again(lambda: ee.data.computePixels(request))["aridity"], dtype=float)
    if stored.shape != (rows, columns):
        raise ValueError("Earth Engine returned another grid of the Global Aridity Index than was asked for")
    return squares_on_grid(np.where(stored < 0, np.nan, stored / STORED_PER_UNIT), transform)


def squares_on_grid(values, transform):
    """Values of the aridity index as a field on the squares of the product, with centres as coordinates."""
    values = np.asarray(values, dtype=float)
    rows, columns = values.shape
    field = xr.DataArray(values, dims=("y", "x"), name="aridity_index",
                         coords=dict(y=transform.f + (np.arange(rows) + .5) * transform.e,
                                     x=transform.c + (np.arange(columns) + .5) * transform.a))
    return field.rio.write_crs("EPSG:4326").rio.write_transform(transform)


def index_at(squares, *, point=None, grid=None):
    """The aridity index of a place, with the squares behind it.

    At a point, the square that holds the point. Over an area, the mean of the squares that the area of the run
    touches; squares without a value are left out. The mean is rounded to 6 decimals, 2 more than the product
    gives, so that it is the same number on every machine.
    """
    if (point is None) == (grid is None):
        raise ValueError("Give the point of a run at a point, or the grid of a run over an area")
    transform = squares.rio.transform()
    if point is not None:
        column = int(np.floor((float(point[0]) - transform.c) / transform.a))
        row = int(np.floor((float(point[1]) - transform.f) / transform.e))
        if not (0 <= column < squares.sizes["x"] and 0 <= row < squares.sizes["y"]):
            raise ValueError("the Global Aridity Index has no square at the point")
        values = squares.values[row:row + 1, column:column + 1].ravel()
    else:
        touched = intersecting_cells(squares, [float(value) for value in grid.rio.bounds()], str(grid.rio.crs))
        values = squares.values[touched.values]
    known = values[np.isfinite(values)]
    if not known.size:
        raise ValueError("the Global Aridity Index has no value there, as over the sea")
    index = float(known[0]) if point is not None else round(math.fsum(known.tolist()) / known.size, 6)
    return index, dict(squares=int(values.size), squares_with_a_value=int(known.size),
                       lowest_index=float(known.min()), highest_index=float(known.max()))


def derive(directory, *, name, gee_project=None, point=None, grid=None, aridity_index=None):
    """Write the reference record of the aridity rule for a place.

    The index is the stated one (`aridity_index`), or it is read from the Global Aridity Index: at a point
    (`point`), the square of the product that holds it; over an area (`grid`, the grid of the run), the mean
    of the squares that the area touches. The dry factor follows from the index
    (pysweb.swb.formulation.aridity_dry_factor). A folder that already holds the record of the same request is
    left as it is, so a later stage needs no connection.
    """
    from pysweb.swb.formulation import (ARIDITY_DRY_END, ARIDITY_WET_START, DEFAULT_DRY_FACTOR, aridity_dry_factor,
                                        load_reference)
    from pysweb.swb.references import aridity_reference

    stated = aridity_index is not None
    if point is not None and grid is not None:
        raise ValueError("Give the point of a run at a point, or the grid of a run over an area")
    if not stated and point is None and grid is None:
        raise ValueError("Give the aridity index, the point of a run at a point, or the grid of a run over an area")
    if stated:
        aridity_dry_factor(aridity_index)
    place = {}
    if point is not None:
        point = [float(value) for value in point]
        place = dict(point=point)
    elif grid is not None:
        place = dict(area_bounds=[float(value) for value in grid.rio.bounds()], area_crs=str(grid.rio.crs))
    request = dict(bound="aridity", name=str(name), **place,
                   **(dict(stated_index=float(aridity_index)) if stated else dict(asset=ASSET)))
    directory = Path(directory)
    output, made = directory / "reference.json", directory / "derivation.json"
    if output.exists() and made.exists():
        try:
            earlier = json.loads(made.read_text())
            if earlier.get("request") == request and earlier.get("reference_sha256") == sha256(output):
                return load_reference(output)
        except ValueError:
            # A record that this package refuses, or a damaged account of it: both are written anew.
            pass
    if stated:
        index, support, source = float(aridity_index), {}, dict(STATED)
    else:
        extent = ([point[0], point[1], point[0], point[1]] if point is not None else
                  list(transform_bounds(grid.rio.crs, "EPSG:4326", *grid.rio.bounds(), densify_pts=21)))
        try:
            index, support = index_at(read_squares(extent, gee_project), point=point, grid=grid)
        except Exception as error:
            # No index at this place, or no answer of Earth Engine: the message names the reason and the way out.
            where = f"at {point}" if point is not None else "for the area of the run"
            kind = ValueError if isinstance(error, ValueError) else RuntimeError
            raise kind(f"The aridity index cannot be read {where}: {str(error).rstrip('.')}. {WAY_OUT}") from error
        source = dict(PRODUCT, support="the square of the product that holds the point" if point is not None else
                      "the mean of the squares of the product that the area of the run touches", **support)
    record = aridity_reference(index, site=name, source=source)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(output, record)
    load_reference(output)
    atomic_json(made, dict(
        bound="aridity", request=request, **place, aridity_index=index, stated=stated, **support,
        dry_reference_factor=record["dry_reference_factor"],
        rule=dict(dry_factor=DEFAULT_DRY_FACTOR, up_to_index=ARIDITY_DRY_END, wilting_point_from_index=ARIDITY_WET_START,
                  between="a straight line"),
        source=source, reference=str(output), reference_sha256=sha256(output), artifact_id=record["artifact_id"]))
    return record


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pysweb dry-bound",
        description="Write the dry bound of a place from its aridity index, as a reference record for "
                    "`pysweb swb-run --reference-file`. The upper soil dries to half its wilting point up to an "
                    "aridity index of 0.4 and to the wilting point from an index of 0.5, with a straight line between.")
    parser.add_argument("--name", required=True, help="name of the place or the run, written into the record")
    parser.add_argument("--output-dir", required=True, help="folder for reference.json and derivation.json")
    place = parser.add_mutually_exclusive_group(required=True)
    place.add_argument("--aridity-index", type=float,
                       help="aridity index of the place: mean annual precipitation over reference evapotranspiration")
    place.add_argument("--point", type=float, nargs=2, metavar=("LONGITUDE", "LATITUDE"),
                       help="read the index from the Global Aridity Index, version 3, at this point (with --gee-project)")
    parser.add_argument("--gee-project", help="Earth Engine project, for --point")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.point is not None and not args.gee_project:
        parser.error("--point needs --gee-project")
    try:
        record = derive(args.output_dir, name=args.name, gee_project=args.gee_project, point=args.point,
                        aridity_index=args.aridity_index)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Aridity index {record['aridity']['index']:.4f}: the upper soil dries to "
          f"{record['dry_reference_factor']:.4f} of its wilting point")
    print(f"Wrote {Path(args.output_dir) / 'reference.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
