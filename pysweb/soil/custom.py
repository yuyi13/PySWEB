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
from rasterio.enums import Resampling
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


def _read_geotiff(path, name):
    """One property from a GeoTIFF whose bands are the layers, top layer first."""
    # Whole numbers with a scale and an offset are read as their physical values.
    with rioxarray.open_rasterio(path, mask_and_scale=True) as source:
        da = source.load()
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

    table = pd.read_csv(path)
    table.columns = [str(column).strip() for column in table.columns]
    required = [PROFILE_DEPTH_COLUMN, *UNITS]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(
            f"Soil profile table {path} lacks the columns: {', '.join(missing)}."
        )
    values = table[required].apply(pd.to_numeric, errors="coerce")
    if values.empty or values.isna().any().any():
        raise ValueError(
            f"Soil profile table {path} needs one row per layer and a number in every cell."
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
    """The file of one property in a folder: soil_<property>.nc, .tif or .tiff."""
    stem = Path(filename).stem
    candidates = [directory / filename] + [
        directory / f"{stem}{suffix}" for suffix in GEOTIFF_SUFFIXES
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) > 1:
        raise ValueError(
            f"Custom soil folder holds more than one file for {stem}: "
            f"{', '.join(path.name for path in found)}."
        )
    # A missing file is reported by the reader under its NetCDF name, as before.
    return found[0] if found else candidates[0]


def _read_properties(source_file, source_dir, grid, user_bottoms):
    """Read the five hydraulic properties; True is returned when they already lie on the grid."""
    if source_file and Path(source_file).suffix.lower() == PROFILE_SUFFIX:
        return _read_profile_table(Path(source_file), grid, user_bottoms), True
    if source_file and Path(source_file).suffix.lower() in GEOTIFF_SUFFIXES:
        raise ValueError(
            "A GeoTIFF holds one hydraulic property. Give a folder with one file per "
            "property (soil_input_dir), named soil_<property>.tif."
        )
    arrays = {}
    for name, filename in SOIL_FILE_STEMS.items():
        path = Path(source_file) if source_file else _property_path(Path(source_dir), filename)
        if path.suffix.lower() in GEOTIFF_SUFFIXES:
            da = _read_geotiff(path, name)
        else:
            da = _read_netcdf(path, name)
        if "layer" not in da.dims:
            raise ValueError(f"Custom {name} requires an explicit layer dimension.")
        arrays[name] = da
    return arrays, False


def load_soil_properties(*, args, grid, reproject_to_template, **kwargs):
    source_file = getattr(args, "soil_file", None)
    source_dir = getattr(args, "soil_input_dir", None)
    if bool(source_file) == bool(source_dir):
        raise ValueError(
            "Custom soil requires exactly one of soil_file or soil_input_dir."
        )
    user_bottoms = getattr(args, "soil_layer_bottoms_mm", None)
    arrays, on_grid = _read_properties(source_file, source_dir, grid, user_bottoms)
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
            if (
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
