"""
Script: custom.py
Objective: Load user-supplied hydraulic properties onto the canonical SWB grid.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-28
Inputs: User hydraulic properties as NetCDF, as GeoTIFF or as a profile table (CSV); CRS, units, layer depths and target grid.
Outputs: Aligned and validated SoilOutputs for the shared SWB solver.
Usage: pysweb swb-preprocess --soil-source custom --help
Dependencies: numpy, pandas, rasterio, rioxarray, xarray; pysweb
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import xarray as xr
import rioxarray
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from affine import Affine
from pysweb.soil.api import SoilOutputs
from pysweb.swb.core import SOIL_FILE_STEMS, infer_layer_bottoms, ensure_matching_grid
from pysweb.contracts import layer_bottoms

UNITS = {
    "porosity": "m3 m-3",
    "wilting_point": "m3 m-3",
    "available_water_capacity": "m3 m-3",
    "b_coefficient": "dimensionless",
    "conductivity_sat": "mm day-1",
}

# File types of a user's own soil. A NetCDF states its units and layer depths
# itself. A GeoTIFF and a profile table follow the units above by contract.
GEOTIFF_SUFFIXES = (".tif", ".tiff")
PROPERTY_SUFFIXES = (".nc", *GEOTIFF_SUFFIXES)
PROFILE_SUFFIX = ".csv"
PROFILE_DEPTH_COLUMN = "layer_bottom_mm"
PROFILE_SUPPORT = "one profile table applied to every column of the grid"


def validate_hydraulics(arrays):
    values = {key: np.asarray(da.values) for key, da in arrays.items()}
    valid = np.logical_and.reduce([np.isfinite(a) for a in values.values()])
    if not np.any(valid):
        raise ValueError("No valid custom soil values remain on the target grid.")
    por, wp, awc, b, k = [values[n] for n in UNITS]
    bad = valid & (
        (por <= 0)
        | (por > 1)
        | (wp < 0)
        | (wp >= por)
        | (awc < 0)
        | (awc > por - wp)
        | (b <= 0)
        | (k < 0)
    )
    if np.any(bad):
        raise ValueError(
            "Invalid hydraulic values: require 0 <= wilting_point < porosity <= 1, "
            "0 <= available_water_capacity <= porosity-wilting_point, b > 0 and Ksat >= 0."
        )
    return {key: da.where(valid) for key, da in arrays.items()}


def _accepted_units(name):
    accepted = {UNITS[name]}
    if name == "b_coefficient":
        accepted.add("1")
    return accepted


def _read_netcdf(path, name):
    """One property from a NetCDF, which must state its units."""
    with xr.open_dataset(path, decode_coords="all") as ds:
        if name not in ds:
            raise ValueError(
                f"Custom soil input {path} must contain variable '{name}'."
            )
        da = ds[name].load()
    unit = str(da.attrs.get("units", "")).strip()
    if unit not in _accepted_units(name):
        raise ValueError(
            f"Custom {name} requires units {UNITS[name]!r}; got {unit!r}."
        )
    return da


def _area_of_the_grid(source, grid, path):
    """The part of a raster that the model grid needs, with a margin for resampling.

    A raster of a region or a country is far larger than the area of a run, and
    memory would follow the file. The margin around the grid is 3 squares of the
    raster. Where the raster is finer than the grid, bilinear resampling reads
    the raster over one square of the grid around each centre, so the margin is
    then one square of the grid and 2 of the raster.
    """
    if source.rio.crs is None:
        # Reported as missing coordinate system by the caller.
        return source
    transform = source.rio.transform()
    if not transform.is_rectilinear:
        # A turned raster has no rows and columns along the axes of its coordinate system; it is read whole.
        return source
    west, south, east, north = transform_bounds(
        CRS.from_user_input(grid.crs), source.rio.crs, *grid.template.rio.bounds(), densify_pts=21
    )
    step_x, step_y = abs(float(transform.a)), abs(float(transform.e))
    xs, ys = np.asarray(source["x"].values, dtype=float), np.asarray(source["y"].values, dtype=float)
    # A raster that ends beside the grid has nothing to give, also where it ends inside the margin.
    if not (xs.max() + step_x / 2 > west and xs.min() - step_x / 2 < east
            and ys.max() + step_y / 2 > south and ys.min() - step_y / 2 < north):
        raise ValueError(f"Custom soil raster {path} does not cover the model grid.")
    margin_x = max(3.0 * step_x, (east - west) / grid.template.rio.width + 2.0 * step_x)
    margin_y = max(3.0 * step_y, (north - south) / grid.template.rio.height + 2.0 * step_y)
    columns = np.flatnonzero((xs + step_x / 2 > west - margin_x) & (xs - step_x / 2 < east + margin_x))
    rows = np.flatnonzero((ys + step_y / 2 > south - margin_y) & (ys - step_y / 2 < north + margin_y))
    first_column, first_row = int(columns[0]), int(rows[0])
    # Rows and columns are taken by their numbers, so a raster of one row or one column is read as any other.
    window = source.isel(x=slice(first_column, int(columns[-1]) + 1), y=slice(first_row, int(rows[-1]) + 1))
    return window.rio.write_transform(transform * Affine.translation(first_column, first_row))


def _read_geotiff(path, name, grid):
    """One property from a GeoTIFF whose bands are the layers, top layer first."""
    # Whole numbers with a scale and an offset are read as their physical values.
    with rioxarray.open_rasterio(path, mask_and_scale=True) as source:
        da = _area_of_the_grid(source, grid, path).load()
    # A GeoTIFF rarely states a unit. One that it does state has to agree.
    stated = da.attrs.get("units")
    stated = stated if isinstance(stated, (tuple, list)) else [stated]
    stated = {str(unit).strip() for unit in stated if unit and str(unit).strip()}
    if stated - _accepted_units(name):
        raise ValueError(
            f"Custom {name} requires units {UNITS[name]!r}; {path} states {sorted(stated)!r}."
        )
    da = da.rename(band="layer")
    # The variable takes the name of its property, as in a NetCDF.
    da.name = name
    da.attrs = {"units": UNITS[name]}
    return da


def _read_profile_table(path, grid, user_bottoms):
    """The five properties of one soil profile, applied to every column of the grid."""
    import pandas as pd

    # Spreadsheet programs may start a CSV with a byte-order mark; it is no part of a name.
    try:
        table = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"Soil profile table {path} is not UTF-8 text. Save it as CSV in UTF-8."
        ) from error
    table.columns = [str(column).strip() for column in table.columns]
    required = [PROFILE_DEPTH_COLUMN, *UNITS]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(
            f"Soil profile table {path} lacks the columns: {', '.join(missing)}. "
            "The table is read with commas between the columns and points as decimal marks."
        )
    values = table[required].apply(pd.to_numeric, errors="coerce")
    # A profile has no place for a missing value: every layer needs every property.
    if values.empty or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Soil profile table {path} needs one row per layer and a finite number in every cell."
        )
    bottoms = values[PROFILE_DEPTH_COLUMN].to_numpy(dtype=float)
    if user_bottoms is not None and not np.array_equal(
        np.asarray(list(user_bottoms), dtype=float), bottoms
    ):
        raise ValueError(
            "soil_layer_bottoms_mm differs from the layer_bottom_mm column of the profile table."
        )
    shape = (bottoms.size, grid.latitudes.size, grid.longitudes.size)
    arrays = {}
    for name in UNITS:
        column = values[name].to_numpy(dtype=float)
        arrays[name] = xr.DataArray(
            np.broadcast_to(column[:, None, None], shape).copy(),
            name=name,
            dims=("layer", grid.lat_dim, grid.lon_dim),
            coords={
                "layer": np.arange(1, bottoms.size + 1),
                grid.lat_dim: grid.latitudes,
                grid.lon_dim: grid.longitudes,
            },
            attrs={
                "units": UNITS[name],
                "layer_bottoms_mm": bottoms.tolist(),
                "soil_spatial_support": PROFILE_SUPPORT,
            },
        )
    return arrays


def _property_path(directory, filename):
    """The file of one property in a folder: soil_<property>.nc, .tif or .tiff.

    The folder is listed, so that an ending in capitals is found on every file
    system and the path that is returned is the name of the file on disk.
    """
    stem = Path(filename).stem
    found = sorted(
        path
        for path in (directory.iterdir() if directory.is_dir() else ())
        if path.is_file() and path.stem == stem and path.suffix.lower() in PROPERTY_SUFFIXES
    )
    if len(found) > 1:
        raise ValueError(
            f"Custom soil folder holds more than one file for {stem}: "
            f"{', '.join(path.name for path in found)}."
        )
    # A missing file is reported by the reader under its NetCDF name, as before.
    return found[0] if found else directory / filename


def source_files(soil_file=None, soil_input_dir=None):
    """The files that the reader reads, for the manifest of a preparation.

    The reader and this list resolve the files with one function, so that the
    manifest names every file that was read and no other file of the folder.
    """
    if soil_file:
        return [Path(soil_file)]
    if not soil_input_dir:
        return []
    directory = Path(soil_input_dir)
    paths = [_property_path(directory, filename) for filename in SOIL_FILE_STEMS.values()]
    return [path for path in paths if path.is_file()]


def _on_model_grid(da, grid):
    """A GeoTIFF that lies on the model grid, on the coordinates of the grid; None otherwise.

    A GeoTIFF states its grid as a transform. The coordinates that follow from it
    differ from those of the model grid in their last digits, so the comparison
    allows a millionth of the spacing. A raster on the grid is taken as it is: no
    value is interpolated, and a missing value stays within its own square. The
    raster may reach beyond the grid; it has to have the spacing of the grid and
    a square at every place of the grid.
    """
    # Coordinate systems are compared by their meaning; a GIS may write the same one in other words.
    if da.rio.crs is None or CRS.from_user_input(grid.crs) != da.rio.crs:
        return None
    y_dim, x_dim = da.rio.y_dim, da.rio.x_dim
    spacing_x, spacing_y = (abs(float(value)) for value in da.rio.resolution())
    grid_x, grid_y = (abs(float(value)) for value in grid.template.rio.resolution())
    if not np.allclose([spacing_x, spacing_y], [grid_x, grid_y], rtol=1e-6, atol=0.0):
        # A finer or coarser raster is resampled, also where some of its squares share a centre with the grid.
        return None
    order = {}
    for dim, target, spacing in (
        (y_dim, np.asarray(grid.latitudes, dtype=float), spacing_y),
        (x_dim, np.asarray(grid.longitudes, dtype=float), spacing_x),
    ):
        source = np.asarray(da[dim].values, dtype=float)
        ascending = np.argsort(source)
        ordered, tolerance = source[ascending], 1e-6 * spacing
        # For every place of the grid, the square of the raster with the same centre.
        position = np.minimum(np.searchsorted(ordered, target - tolerance), ordered.size - 1)
        if np.any(np.abs(ordered[position] - target) > tolerance):
            return None
        # Rows and columns in the order of the model grid, whichever way the raster runs.
        order[dim] = ascending[position]
    result = da.isel(order)
    rename = {a: b for a, b in ((y_dim, grid.lat_dim), (x_dim, grid.lon_dim)) if a != b}
    result = result.rename(rename) if rename else result
    result = result.assign_coords(
        {grid.lat_dim: grid.latitudes, grid.lon_dim: grid.longitudes}
    )
    result = result.rio.set_spatial_dims(x_dim=grid.lon_dim, y_dim=grid.lat_dim)
    # The rows may have changed their order, so the transform of the grid replaces that of the file.
    return result.rio.write_transform(grid.template.rio.transform())


def _read_properties(source_file, source_dir, grid, user_bottoms):
    """Read the five hydraulic properties.

    Returned with them: whether they were written on the grid (a profile table),
    and the names of the properties that came from a GeoTIFF.
    """
    if source_file and Path(source_file).suffix.lower() == PROFILE_SUFFIX:
        return _read_profile_table(Path(source_file), grid, user_bottoms), True, set()
    if source_file and Path(source_file).suffix.lower() in GEOTIFF_SUFFIXES:
        raise ValueError(
            "A GeoTIFF holds one hydraulic property. Give a folder with one file per "
            "property (soil_input_dir), named soil_<property>.tif."
        )
    arrays, from_geotiff = {}, set()
    for name, filename in SOIL_FILE_STEMS.items():
        path = Path(source_file) if source_file else _property_path(Path(source_dir), filename)
        if path.suffix.lower() in GEOTIFF_SUFFIXES:
            da = _read_geotiff(path, name, grid)
            from_geotiff.add(name)
        else:
            da = _read_netcdf(path, name)
        if "layer" not in da.dims:
            raise ValueError(f"Custom {name} requires an explicit layer dimension.")
        arrays[name] = da
    return arrays, False, from_geotiff


def load_soil_properties(*, args, grid, reproject_to_template, **kwargs):
    source_file = getattr(args, "soil_file", None)
    source_dir = getattr(args, "soil_input_dir", None)
    if bool(source_file) == bool(source_dir):
        raise ValueError(
            "Custom soil requires exactly one of soil_file or soil_input_dir."
        )
    user_bottoms = getattr(args, "soil_layer_bottoms_mm", None)
    arrays, on_grid, from_geotiff = _read_properties(source_file, source_dir, grid, user_bottoms)
    bottoms = layer_bottoms(infer_layer_bottoms(arrays, user_bottoms))
    if not user_bottoms and not any(
        any(
            k in da.attrs
            for k in ["layer_bottoms_mm", "layer_depth_mm", "layer_depths_mm"]
        )
        or "layer_depth" in da.coords
        for da in arrays.values()
    ):
        raise ValueError(
            "Custom soil requires layer_bottoms_mm metadata or soil_layer_bottoms_mm."
        )
    aligned = {}
    for name, da in arrays.items():
        if da.sizes["layer"] != len(bottoms):
            raise ValueError(f"Custom {name} layer count disagrees with layer depths.")
        own_depth = infer_layer_bottoms({name: da}, user_bottoms)
        if not np.array_equal(own_depth, bottoms):
            raise ValueError(
                "Custom hydraulic variables must share the same layer depths."
            )
        if on_grid:
            # A profile table was written on the target grid; nothing to align.
            target = da
        else:
            source_crs = da.rio.crs
            if source_crs is None:
                raise ValueError(
                    f"Custom {name} requires CRS metadata (write with rio.write_crs)."
                )
            placed = _on_model_grid(da, grid) if name in from_geotiff else None
            if placed is not None:
                target = placed
            elif (
                str(source_crs) == str(grid.crs)
                and grid.lat_dim in da.dims
                and grid.lon_dim in da.dims
            ):
                try:
                    ensure_matching_grid(
                        grid.template, {name: da}, grid.lat_dim, grid.lon_dim
                    )
                    target = da
                except ValueError:
                    target = reproject_to_template(da, grid, resampling=Resampling.bilinear)
            else:
                target = reproject_to_template(da, grid, resampling=Resampling.bilinear)
        target = target.transpose("layer", grid.lat_dim, grid.lon_dim)
        target = target.assign_coords(
            layer=np.arange(1, len(bottoms) + 1), layer_depth=("layer", bottoms)
        )
        target.attrs.update(
            units=UNITS[name],
            layer_bottoms_mm=bottoms.tolist(),
            soil_source=str(Path(source_file or source_dir).resolve()),
            soil_backend="custom",
        )
        aligned[name] = target.astype(args.dtype)
    return SoilOutputs(arrays=validate_hydraulics(aligned), layer_bottoms_mm=bottoms)
