#!/usr/bin/env python3
"""
Script: point_series.py
Objective: Write the daily series of a PySWEB output at a point as a table: the values of the square of the grid that holds the point, with a record of that square and of the source file. A station or a probe is such a point.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: A NetCDF output of PySWEB with a time dimension and a grid (products/SWEB_RZSM.nc, products/SSEBop_ET.nc or the output of pysweb swb-run); a longitude and a latitude, or a table of named points.
Outputs: One CSV per point with one row per day and one column per daily variable, and a manifest beside each CSV.
Usage: pysweb point --input products/SWEB_RZSM.nc --lon 149.88 --lat -30.26 --output probe.csv
Dependencies: numpy, pandas, pyproj, rioxarray, xarray; pysweb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from pyproj import CRS, Geod, Transformer

from pysweb.io.provenance import input_manifest, save_output_manifest

X_NAMES = ("x", "lon", "longitude")
Y_NAMES = ("y", "lat", "latitude")
POINT_COLUMNS = ("name", "longitude", "latitude")
# A centre of a regular grid may lie this share of a square beside its place: stored coordinates are rounded,
# and the package itself rounds degrees to 6 decimals.
REGULAR_SHARE = 0.01


def _grid(dataset):
    """Names of the 2 spatial dimensions and the coordinate system of an output file."""
    x_dim = next((name for name in X_NAMES if name in dataset.dims), None)
    y_dim = next((name for name in Y_NAMES if name in dataset.dims), None)
    if x_dim is None or y_dim is None:
        raise ValueError("The file has no grid: it needs x and y, or longitude and latitude.")
    crs = dataset.rio.crs
    if crs is None:
        if x_dim == "x":
            raise ValueError("The file states no coordinate system for its x and y.")
        # Longitude and latitude without a stated system are taken as WGS 84, as elsewhere in the package.
        crs = CRS.from_epsg(4326)
    return x_dim, y_dim, CRS.from_user_input(crs)


def _stored_transform(dataset):
    """The transform that the grid mapping of the file states (origin, width, height), or None."""
    for name in dataset.coords:
        text = dataset[name].attrs.get("GeoTransform")
        parts = str(text).split() if text else []
        if len(parts) == 6:
            return [float(part) for part in parts]
    return None


def _spacing(dataset, x_dim, y_dim):
    """Width and height of one square, in the units of the grid."""
    sizes = []
    for position, dim in ((1, x_dim), (5, y_dim)):
        values = np.asarray(dataset[dim].values, dtype=float)
        if values.size > 1:
            step = (values[-1] - values[0]) / (values.size - 1)
            places = values[0] + step * np.arange(values.size)
            if not np.isfinite(step) or step == 0.0 or np.abs(values - places).max() > REGULAR_SHARE * abs(step):
                raise ValueError(f"The grid is not regular along {dim}.")
            sizes.append(abs(float(step)))
            continue
        # One square in this direction, as in a run at a point: its size stands in the transform of the file.
        stored = _stored_transform(dataset)
        size = abs(stored[position]) if stored else float("nan")
        if not np.isfinite(size) or size <= 0.0:
            raise ValueError(f"The grid has one square along {dim} and states no spacing.")
        sizes.append(size)
    return sizes[0], sizes[1]


def locate(dataset, longitude, latitude):
    """The square of the grid that holds a point given in degrees east and north.

    Returned: the row and the column of the square in the file, and a record of
    the square. A point outside the grid is refused; the nearest square is no
    answer for a place that the run did not cover.
    """
    longitude, latitude = float(longitude), float(latitude)
    if not (np.isfinite([longitude, latitude]).all() and -180.0 <= longitude <= 180.0 and -90.0 <= latitude <= 90.0):
        raise ValueError("A point needs a longitude between -180 and 180 and a latitude between -90 and 90, in degrees.")
    x_dim, y_dim, crs = _grid(dataset)
    width, height = _spacing(dataset, x_dim, y_dim)
    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_grid.transform(longitude, latitude)
    xs = np.asarray(dataset[x_dim].values, dtype=float)
    ys = np.asarray(dataset[y_dim].values, dtype=float)
    column, row = int(np.abs(xs - x).argmin()), int(np.abs(ys - y).argmin())
    # A point on the edge between 2 squares belongs to the nearer centre; the margin covers rounding only.
    if abs(xs[column] - x) > width / 2.0 * (1.0 + 1e-9) or abs(ys[row] - y) > height / 2.0 * (1.0 + 1e-9):
        west, east = xs.min() - width / 2.0, xs.max() + width / 2.0
        south, north = ys.min() - height / 2.0, ys.max() + height / 2.0
        raise ValueError(
            f"The point ({longitude}, {latitude}) lies outside the grid of the file, which spans "
            f"{west:.6g} to {east:.6g} and {south:.6g} to {north:.6g} in {crs.to_string()}."
        )
    centre_longitude, centre_latitude = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs[column], ys[row])
    distance = Geod(ellps="WGS84").inv(longitude, latitude, centre_longitude, centre_latitude)[2]
    square = dict(
        row=row,
        column=column,
        crs=crs.to_string(),
        centre=[float(xs[column]), float(ys[row])],
        centre_longitude=float(centre_longitude),
        centre_latitude=float(centre_latitude),
        size=[width, height],
        distance_of_the_point_from_the_centre_m=float(distance),
    )
    return row, column, square


def _plain(values):
    """Numbers for a JSON record; a missing value becomes null."""
    array = np.asarray(values)
    if array.dtype.kind == "M":
        # Dates of another time axis, such as the times of the Landsat scenes.
        return pd.DatetimeIndex(array.ravel()).strftime("%Y-%m-%dT%H:%M:%S").tolist()
    if array.dtype.kind == "f" and array.dtype.itemsize < 8:
        # The shortest text that gives a single-precision number back: 0.2, where a plain cast gives 0.20000000298.
        listed = np.where(np.isfinite(array), array.astype(str).astype(float), np.nan).tolist()
    else:
        listed = array.tolist()

    def clean(item):
        if isinstance(item, list):
            return [clean(entry) for entry in item]
        return None if isinstance(item, float) and not np.isfinite(item) else item

    return clean(listed)


def _days(dataset):
    """The days of the file as dates: one value per day, in the order of time."""
    if "time" not in dataset.dims:
        raise ValueError("The file has no time dimension.")
    stamps = np.asarray(dataset["time"].values)
    if stamps.dtype.kind != "M":
        raise ValueError("The time of the file is not stored as dates, so its days cannot be named.")
    if stamps.size == 0:
        raise ValueError("The file holds no day.")
    days = pd.DatetimeIndex(stamps, name="date")
    dates = days.normalize()
    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("The table has one row per day in the order of time, and the file holds days twice, "
                         "out of order or without a date.")
    return days


def extract(dataset, row, column):
    """Daily series and other values of one square.

    Returned: a table with one row per day and one column per variable that
    changes from day to day (a variable with layers gives one column per layer,
    named `<variable>_<dimension>_<label>`); a description of the columns; the
    values that do not change in time, such as the soil properties; the values
    on another time axis, such as the fields of each Landsat scene, with their
    dates; and the names of the variables that the table leaves out.
    """
    days = _days(dataset)
    x_dim, y_dim, _ = _grid(dataset)
    square = dataset.isel({y_dim: row, x_dim: column})
    columns, described, fixed, other_times, left_out = {}, {}, {}, {}, []

    def add(key, values, notes):
        if key in columns or key == days.name:
            raise ValueError(f"Two variables of the file give the column {key!r}; the table cannot hold both.")
        columns[key], described[key] = values, notes

    for name, variable in square.data_vars.items():
        others = [dim for dim in variable.dims if dim != "time"]
        if variable.dtype.kind not in "fiub" or len(others) > 1:
            # Text, dates and variables with 2 further dimensions have no place in a table of numbers.
            left_out.append(name)
            continue
        notes = {key: str(variable.attrs[key]) for key in ("units", "long_name") if key in variable.attrs}
        if "time" not in variable.dims:
            record = dict(values=_plain(variable.values), **notes)
            if others:
                record[others[0]] = _plain(variable[others[0]].values)
            # A further axis of dates is a time axis of its own: these values do change in time.
            dated = bool(others) and np.asarray(variable[others[0]].values).dtype.kind == "M"
            (other_times if dated else fixed)[name] = record
        elif not others:
            add(name, variable.values, notes)
        else:
            ordered = variable.transpose("time", others[0])
            for position, label in enumerate(_plain(ordered[others[0]].values)):
                add(f"{name}_{others[0]}_{label}", ordered.values[:, position], {**notes, others[0]: label})
    if not columns:
        raise ValueError("The file holds no variable that changes from day to day.")
    return pd.DataFrame(columns, index=days), described, fixed, other_times, left_out


def _write_csv(table, path):
    """Write the table whole or leave the earlier file as it is."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name, suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        table.to_csv(temporary, date_format="%Y-%m-%d")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_record(source):
    """The entry of the source file in a manifest: its path, checksum and size."""
    return input_manifest({}, [source])["inputs"][0]


def _manifest(settings, source, record=None):
    """Manifest of one table.

    `record` is the entry of the source file from `_source_record`. With it, a table of points reads the
    source for its checksum once, and each manifest is the one that `input_manifest` gives for that point.
    """
    if record is None:
        return input_manifest(settings, [source])
    manifest = input_manifest(settings, [])
    manifest["inputs"] = [record]
    identity = dict(component_schema=manifest["component_schema"], config=dict(settings), inputs=[record],
                    code_sha256=manifest["software"]["code_sha256"], dependencies=manifest["software"]["dependencies"])
    manifest["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return manifest


def write_point_series(source, point, output, *, name=None, _record=None):
    """Write the daily series of an output file at one point.

    `source` is a NetCDF output of PySWEB, `point` a pair of longitude and
    latitude in degrees, and `output` the CSV to write. A manifest beside the
    CSV records the square that was taken, the columns with their units, the
    values that do not change in time, the values on another time axis, and
    the source file with its checksum. The values are those of the file:
    nothing is interpolated or averaged.
    """
    source, output = Path(source), Path(output)
    longitude, latitude = (float(value) for value in point)
    if output.resolve() == source.resolve() or Path(str(output) + ".manifest.json").resolve() == source.resolve():
        raise ValueError(f"The table would take the place of its source file {source}: name another output.")
    settings = dict(command="point", longitude=longitude, latitude=latitude)
    if name is not None:
        settings["name"] = str(name)
    with xr.open_dataset(source, decode_coords="all") as dataset:
        row, column, square = locate(dataset, longitude, latitude)
        table, described, fixed, other_times, left_out = extract(dataset, row, column)
    # The checksum of the source is taken before anything is written.
    manifest = _manifest(settings, source, _record)
    _write_csv(table, output)
    manifest.update(
        point=dict(longitude=longitude, latitude=latitude, **({"name": str(name)} if name is not None else {})),
        square=square,
        days=int(len(table)),
        first_day=str(table.index[0].date()),
        last_day=str(table.index[-1].date()),
        columns=described,
        fixed_values=fixed,
        values_on_other_times=other_times,
        variables_left_out=left_out,
    )
    save_output_manifest(output, manifest)
    return output


def _checked_names(names):
    """Names of points as names of files: no path, not empty, and different whatever the case of their letters."""
    names = [str(name).strip() for name in names]
    if any(not name or name in {".", ".."} or Path(name).name != name or "\\" in name for name in names):
        raise ValueError("The name of a point becomes the name of its file: it may hold no path and may not be empty.")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("The names of the points have to differ, also apart from the case of their letters, "
                         "because each point gets a file of its name.")
    return names


def read_points(path):
    """Named points of a CSV table with the columns name, longitude and latitude."""
    try:
        # Every field is read as text, so that a name such as 007 or NA stays as it is written.
        table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False, skipinitialspace=True)
    except UnicodeDecodeError as error:
        raise ValueError(f"The table of points {path} is not UTF-8 text. Save it as CSV in UTF-8.") from error
    table.columns = [str(column).strip() for column in table.columns]
    missing = [column for column in POINT_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(
            f"The table of points {path} lacks the columns: {', '.join(missing)}. "
            "The table is read with commas between the columns and points as decimal marks."
        )
    places = table[["longitude", "latitude"]].apply(pd.to_numeric, errors="coerce")
    if not len(table) or not np.isfinite(places.to_numpy(dtype=float)).all():
        raise ValueError(f"The table of points {path} needs one row per point with a longitude and a latitude.")
    names = _checked_names(table["name"])
    return [(name, float(lon), float(lat)) for name, (lon, lat) in zip(names, places.to_numpy(dtype=float))]


def write_points(source, points, output_dir):
    """Write one table per named point; every point is checked and located before a file is written."""
    source, output_dir = Path(source), Path(output_dir)
    points = read_points(points) if isinstance(points, (str, os.PathLike)) else [tuple(point) for point in points]
    names = _checked_names(name for name, _, _ in points)
    points = [(name, float(longitude), float(latitude)) for name, (_, longitude, latitude) in zip(names, points)]
    with xr.open_dataset(source, decode_coords="all") as dataset:
        for name, longitude, latitude in points:
            try:
                locate(dataset, longitude, latitude)
            except ValueError as error:
                raise ValueError(f"Point {name!r}: {error}") from error
    record = _source_record(source)
    return [write_point_series(source, (longitude, latitude), output_dir / f"{name}.csv", name=name, _record=record)
            for name, longitude, latitude in points]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Write the daily series of a PySWEB output at a point as a table: the values of the square "
                    "of the grid that holds the point. Give one point, or a table of named points.",
    )
    parser.add_argument("--input", required=True,
                        help="NetCDF output of PySWEB: products/SWEB_RZSM.nc, products/SSEBop_ET.nc or the output of pysweb swb-run")
    parser.add_argument("--lon", type=float, help="longitude of the point, degrees east")
    parser.add_argument("--lat", type=float, help="latitude of the point, degrees north")
    parser.add_argument("--output", help="CSV to write for the one point")
    parser.add_argument("--points", help="CSV table of several points with the columns name, longitude and latitude")
    parser.add_argument("--output-dir", help="folder for one CSV per point of the table, named <name>.csv")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    one = args.lon is not None or args.lat is not None or args.output is not None
    many = args.points is not None or args.output_dir is not None
    if one == many:
        parser.error("give one point (--lon, --lat and --output) or a table of points (--points and --output-dir)")
    if one and (args.lon is None or args.lat is None or args.output is None):
        parser.error("one point needs --lon, --lat and --output")
    if many and (args.points is None or args.output_dir is None):
        parser.error("a table of points needs --points and --output-dir")
    written = ([write_point_series(args.input, (args.lon, args.lat), args.output)] if one
               else write_points(args.input, args.points, args.output_dir))
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
