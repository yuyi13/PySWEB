#!/usr/bin/env python3
"""
Script: preprocess.py
Objective: Align forcing, selected soil data and optional reference SSM on the SWB model grid.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-28
Inputs: Dates, extent, forcing files, soil-source settings, optional reference SSM and output paths.
Outputs: Aligned forcing, soil-property and optional reference SSM NetCDFs with provenance manifests.
Usage: pysweb swb-preprocess --help
Dependencies: earthengine-api, numpy, pandas, pyproj, rasterio, requests, rioxarray, xarray; pysweb
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import tempfile
import types
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import ee
from pysweb.io.native_grid import native_projection, export_parameters, verify_native_grid
from pysweb.io.grids import open_template, subset_template, align_to_grid, spatial
import numpy as np
import pandas as pd
import requests
import rioxarray
import xarray as xr

from pysweb.components import (
    ComponentArgumentParser, ComponentArgument, normalise_component_arguments,
    component_variable,
)
import pysweb.soil.api as soil_api
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from pysweb.contracts import daily_data, month_bounds
from pysweb.io.provenance import atomic_netcdf, input_manifest, atomic_json, sha256
from pysweb.io.netcdf_stream import open_stream_dataset
GSSM_ASSET = "users/qianrswaterr/GlobalSSM1km0509"
GSSM_SCALE_FACTOR = 1000.0
GSSM_EXPORT_SCALE_M = 1000.0
_RAIN_WORKER_STATE: Dict[str, object] = {}
_ET_WORKER_STATE: Dict[str, object] = {}


@dataclass(frozen = True)
class TargetGrid:
    template: xr.DataArray
    latitudes: np.ndarray
    longitudes: np.ndarray
    lat_dim: str
    lon_dim: str
    crs: str
    resampling: str = "bilinear"
    mode: str = "legacy"


def _pool_context():
    try:
        return mp.get_context("fork")
    except ValueError:
        return None


def _missing_date_preview(missing_dates: pd.DatetimeIndex) -> str:
    preview = ", ".join(timestamp.strftime("%Y-%m-%d") for timestamp in missing_dates[:10])
    if len(missing_dates) > 10:
        preview = f"{preview}, ..."
    return preview


def _require_daily_coverage(
    da: xr.DataArray,
    expected_dates: Sequence[pd.Timestamp],
    label: str,
    *,
    require_complete: bool = True,
) -> xr.DataArray:
    if "time" not in da.coords:
        raise ValueError(f"{label} data must include a 'time' coordinate.")

    expected_index = pd.DatetimeIndex(expected_dates).sort_values().normalize()
    actual_times = pd.DatetimeIndex(da.coords["time"].values)
    actual_index = actual_times.normalize()
    duplicate_dates = pd.DatetimeIndex(actual_index[actual_index.duplicated(keep = False)]).unique()
    if not duplicate_dates.empty:
        raise ValueError(f"{label} data contains multiple timesteps for: {_missing_date_preview(duplicate_dates)}")

    positions_by_day = {day: idx for idx, day in enumerate(actual_index)}
    selected_days = [day for day in expected_index if day in positions_by_day]
    if require_complete:
        missing_dates = expected_index.difference(pd.DatetimeIndex(selected_days))
        if not missing_dates.empty:
            raise ValueError(f"{label} data missing requested days: {_missing_date_preview(missing_dates)}")
    elif not selected_days:
        return da.isel(time = slice(0, 0)).assign_coords(time = expected_index[:0])

    selected_index = pd.DatetimeIndex(selected_days)
    positions = [positions_by_day[day] for day in selected_index]
    selected = da.isel(time = positions)
    return selected.assign_coords(time = selected_index)


def _compute_monthly_effective_rainfall_smith(monthly_precip_mm: np.ndarray) -> np.ndarray:
    monthly = np.asarray(monthly_precip_mm, dtype = float)
    monthly_eff = np.full_like(monthly, np.nan, dtype = float)
    valid = np.isfinite(monthly)
    if not np.any(valid):
        return monthly_eff

    precip = np.maximum(monthly[valid], 0.0)
    effective = np.empty_like(precip)
    low_mask = precip <= 250.0
    effective[low_mask] = precip[low_mask] * (125.0 - 0.2 * precip[low_mask]) / 125.0
    effective[~low_mask] = 125.0 + 0.1 * precip[~low_mask]
    monthly_eff[valid] = np.clip(effective, 0.0, precip)
    return monthly_eff


def compute_effective_precipitation_smith(rain: xr.DataArray, dtype: str, *, require_full_months: bool = True) -> xr.DataArray:
    if "time" not in rain.dims:
        raise ValueError("Precipitation data must include a 'time' dimension.")
    if rain.ndim != 3:
        raise ValueError("Precipitation data must include exactly 3 dimensions (time, lat, lon).")
    spatial_dims = [dim for dim in rain.dims if dim != "time"]
    if len(spatial_dims) != 2:
        raise ValueError("Precipitation data must include exactly two spatial dimensions.")

    if require_full_months:
        start, end = month_bounds(rain.time.values[0], rain.time.values[-1])
        rain = daily_data(rain, start, end, "Full-month precipitation for effective rainfall")
    rain = rain.transpose("time", spatial_dims[0], spatial_dims[1])
    rain_values = np.asarray(rain.values, dtype = float)
    time_index = pd.to_datetime(rain.coords["time"].values)
    month_codes = (time_index.year.to_numpy(dtype = int) * 100) + time_index.month.to_numpy(dtype = int)
    _, inverse = np.unique(month_codes, return_inverse = True)

    daily_valid = np.isfinite(rain_values)
    daily_rain_nonneg = np.zeros_like(rain_values, dtype = float)
    daily_rain_nonneg[daily_valid] = np.maximum(rain_values[daily_valid], 0.0)

    daily_eff = np.full_like(rain_values, np.nan, dtype = float)
    n_month = int(inverse.max()) + 1 if inverse.size else 0
    for month_idx in range(n_month):
        month_mask = inverse == month_idx
        if not np.any(month_mask):
            continue

        month_daily = daily_rain_nonneg[month_mask, :, :]
        month_valid = daily_valid[month_mask, :, :]
        monthly_total = month_daily.sum(axis = 0, dtype = float)
        monthly_valid_count = month_valid.sum(axis = 0)
        monthly_total[monthly_valid_count != int(month_mask.sum())] = np.nan

        monthly_eff = _compute_monthly_effective_rainfall_smith(monthly_total)
        monthly_ratio = np.zeros_like(monthly_total, dtype = float)
        valid_month = np.isfinite(monthly_total) & np.isfinite(monthly_eff) & (monthly_total > 0.0)
        monthly_ratio[valid_month] = monthly_eff[valid_month] / monthly_total[valid_month]
        monthly_ratio[~np.isfinite(monthly_total)] = np.nan

        month_daily_eff = month_daily * monthly_ratio[None, :, :]
        month_daily_eff[~month_valid] = np.nan
        daily_eff[month_mask, :, :] = month_daily_eff

    effective = xr.DataArray(
        daily_eff.astype(dtype, copy = False),
        dims = rain.dims,
        coords = rain.coords,
        name = "effective_precipitation",
        attrs = {
            "long_name": "Daily effective precipitation",
            "units": "mm day-1",
            "method": "Smith (1992) CROPWAT monthly effective rainfall scaled by daily precipitation share",
            "monthly_context": "complete calendar months" if require_full_months else "explicit partial-month compatibility mode",
            "missing_data_policy": "any missing daily rainfall invalidates that cell-month",
        },
    )
    return effective


def _subset_to_extent(
    da: xr.DataArray,
    lat_dim: str,
    lon_dim: str,
    extent: Tuple[float, float, float, float],
) -> xr.DataArray:
    min_lon, min_lat, max_lon, max_lat = extent
    lat_values = da.coords[lat_dim].values
    lat_slice = slice(max_lat, min_lat) if lat_values[0] > lat_values[-1] else slice(min_lat, max_lat)
    subset = da.sel({lat_dim: lat_slice, lon_dim: slice(min_lon, max_lon)})
    if subset.sizes[lat_dim] == 0 or subset.sizes[lon_dim] == 0:
        if da.sizes.get(lat_dim, 0) == 1 and da.sizes.get(lon_dim, 0) == 1:
            return da
        raise ValueError("Extent selection removed all grid cells; adjust --extent bounds.")
    return subset


def _transform_extent(
    extent: Tuple[float, float, float, float],
    src_crs: str,
    dst_crs: str,
) -> Tuple[float, float, float, float]:
    if src_crs == dst_crs:
        return extent
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy = True)
    min_lon, min_lat, max_lon, max_lat = extent
    corners = [
        transformer.transform(min_lon, min_lat),
        transformer.transform(min_lon, max_lat),
        transformer.transform(max_lon, min_lat),
        transformer.transform(max_lon, max_lat),
    ]
    xs, ys = zip(*corners)
    return (min(xs), min(ys), max(xs), max(ys))


def _clip_to_extent(da: xr.DataArray, grid: TargetGrid, extent: Tuple[float, float, float, float]) -> xr.DataArray:
    if grid.mode == 'legacy' and da.sizes.get(da.rio.x_dim) == 1 and da.sizes.get(da.rio.y_dim) == 1:
        return da
    data_crs = da.rio.crs
    if data_crs is None:
        return da
    from rasterio.warp import transform_bounds
    minx, miny, maxx, maxy = transform_bounds(grid.crs, data_crs, *grid.template.rio.bounds(), densify_pts=21)
    try:
        res_x, res_y = da.rio.resolution()
        buffer_x = abs(res_x) * 2
        buffer_y = abs(res_y) * 2
    except Exception:
        buffer_x = buffer_y = 0.0
    return da.rio.clip_box(
        minx = minx - buffer_x,
        miny = miny - buffer_y,
        maxx = maxx + buffer_x,
        maxy = maxy + buffer_y,
        allow_one_dimensional_raster=True,
    )


def _build_target_coordinates(
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    res: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if not (max_lon > min_lon and max_lat > min_lat):
        raise ValueError("Invalid extent bounds for building target grid.")

    lon_steps = int(round((max_lon - min_lon) / res))
    lat_steps = int(round((max_lat - min_lat) / res))
    if lon_steps < 1 or lat_steps < 1:
        raise ValueError("Extent must span at least one target grid cell in each axis.")

    lon_span = lon_steps * res
    lat_span = lat_steps * res
    if not np.isclose(lon_span, max_lon - min_lon, atol = res * 1e-4):
        raise ValueError("Longitude extent is not aligned with requested resolution.")
    if not np.isclose(lat_span, max_lat - min_lat, atol = res * 1e-4):
        raise ValueError("Latitude extent is not aligned with requested resolution.")

    target_lon = min_lon + (np.arange(lon_steps, dtype = float) + 0.5) * res
    target_lat = max_lat - (np.arange(lat_steps, dtype = float) + 0.5) * res

    return np.round(target_lat, 6), np.round(target_lon, 6)


def _transform_from_center_coords(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    res_lon: float,
    res_lat: float,
):
    west = float(np.min(longitudes)) - (res_lon / 2.0)
    north = float(np.max(latitudes)) + (res_lat / 2.0)
    return from_origin(west, north, res_lon, res_lat)


def _compute_transform(latitudes: np.ndarray, longitudes: np.ndarray):
    lat_arr = np.asarray(latitudes, dtype = float)
    lon_arr = np.asarray(longitudes, dtype = float)
    if lat_arr.size < 2 or lon_arr.size < 2:
        raise ValueError("At least two coordinate values are required to infer transform.")

    res_lat = float(np.abs(np.diff(np.sort(lat_arr)).mean()))
    res_lon = float(np.abs(np.diff(np.sort(lon_arr)).mean()))
    if res_lat == 0.0 or res_lon == 0.0:
        raise ValueError("Detected zero spatial resolution in forcing data.")

    return _transform_from_center_coords(lat_arr, lon_arr, res_lon, res_lat)


def _grid_resolution(latitudes: np.ndarray, longitudes: np.ndarray) -> Tuple[float, float]:
    lat_arr = np.asarray(latitudes, dtype = float)
    lon_arr = np.asarray(longitudes, dtype = float)
    if lat_arr.size < 2 or lon_arr.size < 2:
        raise ValueError("Target grid resolution cannot be inferred from single-cell coordinates.")
    res_lat = float(np.abs(np.diff(np.sort(lat_arr)).mean()))
    res_lon = float(np.abs(np.diff(np.sort(lon_arr)).mean()))
    return res_lon, res_lat


def _prepare_template(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    res_lon: float,
    res_lat: float,
    lat_dim: str,
    lon_dim: str,
    crs: str,
) -> xr.DataArray:
    transform = _transform_from_center_coords(latitudes, longitudes, res_lon, res_lat)
    template = xr.DataArray(
        np.zeros((latitudes.size, longitudes.size), dtype = np.uint8),
        coords = {lat_dim: latitudes, lon_dim: longitudes},
        dims = (lat_dim, lon_dim),
        name = "template_mask",
    )
    template = template.rio.write_crs(crs)
    template = template.rio.write_transform(transform)
    template = template.rio.set_spatial_dims(x_dim = lon_dim, y_dim = lat_dim)
    return template


def _crop_raster_to_grid(da: xr.DataArray, grid: TargetGrid, buffer_pixels: int = 2) -> xr.DataArray:
    min_lon = float(np.min(grid.longitudes))
    max_lon = float(np.max(grid.longitudes))
    min_lat = float(np.min(grid.latitudes))
    max_lat = float(np.max(grid.latitudes))

    try:
        res_x, res_y = da.rio.resolution()
        buffer_x = abs(res_x) * buffer_pixels
        buffer_y = abs(res_y) * buffer_pixels
    except Exception:
        buffer_x = buffer_y = 0.0

    data_crs = da.rio.crs
    if data_crs is not None and str(data_crs) != grid.crs:
        minx, miny, maxx, maxy = _transform_extent((min_lon, min_lat, max_lon, max_lat), grid.crs, str(data_crs))
    else:
        minx, miny, maxx, maxy = min_lon, min_lat, max_lon, max_lat

    return da.rio.clip_box(
        minx = minx - buffer_x,
        miny = miny - buffer_y,
        maxx = maxx + buffer_x,
        maxy = maxy + buffer_y,
    )


EFFECTIVE_RAINFALL_OPTIONS = ("smith1992", "none")


def compute_effective_precipitation(rain: xr.DataArray, dtype: str, method: str = "smith1992") -> xr.DataArray:
    """Daily water input of the soil column: the Smith (1992) share of the rain, or all of it ("none")."""
    if method == "smith1992":
        return compute_effective_precipitation_smith(rain, dtype)
    if method != "none":
        raise ValueError(f"effective_rainfall must be one of {EFFECTIVE_RAINFALL_OPTIONS}")
    # As in the Smith path, a negative daily value counts as no rain; a missing day stays missing.
    effective = rain.clip(min=0.).astype(dtype).rename("effective_precipitation")
    effective.attrs = {
        "long_name": "Daily effective precipitation",
        "units": "mm day-1",
        "method": "none: equal to the daily precipitation",
    }
    return effective


def _reproject_to_template(
    data: xr.DataArray,
    grid: TargetGrid,
    resampling: Resampling = Resampling.bilinear,
) -> xr.DataArray:
    method = grid.resampling if resampling == Resampling.bilinear else resampling.name
    result = align_to_grid(data, grid.template, resampling=method)
    rename = {a:b for a,b in (("y",grid.lat_dim),("x",grid.lon_dim)) if a != b}
    result = result.rename(rename) if rename else result
    return result.rio.set_spatial_dims(x_dim=grid.lon_dim, y_dim=grid.lat_dim)


def _broadcast_single_pixel(data: xr.DataArray, grid: TargetGrid) -> xr.DataArray | None:
    if grid.mode != 'legacy':
        return None
    if grid.lat_dim in data.dims and grid.lon_dim in data.dims:
        lat_name = grid.lat_dim
        lon_name = grid.lon_dim
    elif "y" in data.dims and "x" in data.dims:
        lat_name = "y"
        lon_name = "x"
    else:
        return None

    if data.sizes.get(lat_name, 0) != 1 or data.sizes.get(lon_name, 0) != 1:
        return None

    single = data.isel({lat_name: 0, lon_name: 0})
    if "time" in single.dims:
        values = np.asarray(single.values, dtype = float)
        return xr.DataArray(
            np.broadcast_to(values[:, None, None], (values.shape[0], grid.latitudes.size, grid.longitudes.size)),
            dims = ("time", grid.lat_dim, grid.lon_dim),
            coords = {
                "time": single.coords["time"].values,
                grid.lat_dim: grid.latitudes,
                grid.lon_dim: grid.longitudes,
            },
            name = data.name,
            attrs = data.attrs,
        )

    return xr.DataArray(
        np.full((grid.latitudes.size, grid.longitudes.size), float(single.values), dtype = float),
        dims = (grid.lat_dim, grid.lon_dim),
        coords = {grid.lat_dim: grid.latitudes, grid.lon_dim: grid.longitudes},
        name = data.name,
        attrs = data.attrs,
    )


def _generate_month_paths(root: Path, pattern: str, start: pd.Timestamp, end: pd.Timestamp) -> List[Path]:
    months = pd.period_range(start = start, end = end, freq = "M")
    paths = []
    for period in months:
        path = root / str(period.year) / pattern.format(year = period.year, month = period.month)
        if not path.exists():
            raise FileNotFoundError(f"Missing precipitation file: {path}")
        paths.append(path)
    return paths


def _generate_year_paths(root: Path, pattern: str, start: pd.Timestamp, end: pd.Timestamp) -> List[Path]:
    paths = []
    for year in range(start.year, end.year + 1):
        path = root / pattern.format(year = year)
        if not path.exists():
            raise FileNotFoundError(f"Missing precipitation file: {path}")
        paths.append(path)
    return paths


def _generate_daily_paths(root: Path, pattern: str, dates: Sequence[pd.Timestamp]) -> List[Path]:
    paths = []
    missing = []
    for date in dates:
        path = root / pattern.format(year = date.year, month = date.month, day = date.day, date = date)
        if not path.exists():
            missing.append(str(path))
        else:
            paths.append(path)
    if missing:
        suffix = " ..." if len(missing) > 5 else ""
        raise FileNotFoundError(f"Missing ET raster(s): {', '.join(missing[:5])}{suffix}")
    return paths


def _ensure_date_inputs(args: argparse.Namespace) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if args.date_range:
        if args.start_date or args.end_date:
            raise ValueError("--date-range cannot be combined with --start-date or --end-date.")
        args.start_date, args.end_date = args.date_range
    if not args.start_date or not args.end_date:
        raise ValueError("Both --start-date and --end-date (or --date-range) are required.")

    start = pd.to_datetime(args.start_date)
    end = pd.to_datetime(args.end_date)
    if end < start:
        raise ValueError("End date precedes start date.")
    return start, end


def _build_target_grid(args: argparse.Namespace) -> TargetGrid:
    if getattr(args, "grid_template", None):
        bounds = getattr(args,'template_extent',None)
        template = subset_template(open_template(args.grid_template, args.grid_template_var),
            bounds if bounds is not None else args.extent,
            extent_crs=args.template_extent_crs if bounds is not None else 'EPSG:4326')
        projected = template.rio.crs.is_projected
        lat_dim, lon_dim = ("y", "x") if projected else ("lat", "lon")
        if not projected:
            template = template.rename(y=lat_dim, x=lon_dim).rio.set_spatial_dims(x_dim=lon_dim, y_dim=lat_dim)
        return TargetGrid(template, template[lat_dim].values, template[lon_dim].values,
                          lat_dim, lon_dim, str(template.rio.crs), args.resampling, args.grid_mode)
    if args.extent is None:
        raise ValueError("--extent must be provided (MIN_LON MIN_LAT MAX_LON MAX_LAT).")
    min_lon, min_lat, max_lon, max_lat = args.extent
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("--extent requires MIN_LON < MAX_LON and MIN_LAT < MAX_LAT.")

    if args.sm_res is None:
        raise ValueError("Provide grid_template or an explicit legacy sm_res")
    res = float(args.sm_res)
    if res <= 0.0:
        raise ValueError("--sm-res must be positive.")

    target_lat, target_lon = _build_target_coordinates(min_lon, max_lon, min_lat, max_lat, res)
    template = _prepare_template(target_lat, target_lon, res, res, args.lat_dim, args.lon_dim, args.crs)
    return TargetGrid(
        template = template,
        latitudes = template.coords[args.lat_dim].values,
        longitudes = template.coords[args.lon_dim].values,
        lat_dim = args.lat_dim,
        lon_dim = args.lon_dim,
        crs = args.crs,
    )


def _standard_encoding(dtype: str) -> Dict[str, object]:
    storage_dtype = np.dtype(dtype)
    return {
        "zlib": True,
        "complevel": 4,
        "dtype": storage_dtype.name,
        "_FillValue": storage_dtype.type(np.nan) if storage_dtype.kind == 'f' else None,
    }


def _print_progress(label: str, index: int, total: int) -> None:
    if total <= 0:
        return
    bar_len = 20
    filled = int(bar_len * index / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    end_char = "\n" if index == total else "\r"
    print(f"{label} [{bar}] {index}/{total}", end = end_char, flush = True)


def _load_rain_file_for_window(
    path: Path,
    rain_var: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    extent: Optional[Tuple[float, float, float, float]],
    grid: TargetGrid,
    lat_dim: str,
    lon_dim: str,
) -> Optional[xr.DataArray]:
    expected_dates = pd.date_range(start = start, end = end, freq = "D")
    with xr.open_dataset(path, decode_coords="all") as ds:
        if rain_var not in ds:
            raise KeyError(f"Variable '{rain_var}' not found in precipitation dataset: {path}")
        da = _require_daily_coverage(
            ds[rain_var],
            expected_dates,
            "Precipitation",
            require_complete = False,
        )
        if da.sizes.get("time", 0) == 0:
            return None
        da = spatial(da)
        if extent:
            if da.rio.crs is not None:
                da = _clip_to_extent(da, grid, extent)
            else:
                da = _subset_to_extent(da, lat_dim, lon_dim, extent)
        return da.load()


def _init_rain_worker(
    grid: TargetGrid,
    rain_var: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    extent: Optional[Tuple[float, float, float, float]],
    lat_dim: str,
    lon_dim: str,
) -> None:
    global _RAIN_WORKER_STATE
    _RAIN_WORKER_STATE = {
        "grid": grid,
        "rain_var": rain_var,
        "start": start,
        "end": end,
        "extent": extent,
        "lat_dim": lat_dim,
        "lon_dim": lon_dim,
    }


def _load_rain_file_task(task: Tuple[int, str]) -> Tuple[int, Optional[xr.DataArray]]:
    idx, path_str = task
    state = _RAIN_WORKER_STATE
    da = _load_rain_file_for_window(
        path = Path(path_str),
        rain_var = str(state["rain_var"]),
        start = pd.Timestamp(state["start"]),
        end = pd.Timestamp(state["end"]),
        extent = state["extent"],
        grid = state["grid"],
        lat_dim = str(state["lat_dim"]),
        lon_dim = str(state["lon_dim"]),
    )
    return idx, da


def _prepare_et_file_component(
    path: Path,
    var_name: str,
    out_name: str,
    long_name: str,
    units: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    grid: TargetGrid,
    extent: Optional[Tuple[float, float, float, float]],
    lat_dim: str,
    lon_dim: str,
    dtype: str,
) -> xr.DataArray:
    expected_dates = pd.date_range(start = start_date, end = end_date, freq = "D")
    layers: List[xr.DataArray] = []
    with open_stream_dataset(path, [var_name], decode_coords="all") as ds:
        if var_name not in ds:
            raise KeyError(f"Variable '{var_name}' not found in ET dataset: {path}")
        da = spatial(ds[var_name])
        if "time" not in da.coords:
            raise ValueError(f"ET variable '{var_name}' must include a time coordinate.")
        da = _require_daily_coverage(da, expected_dates, f"ET variable '{var_name}'")

        for time_idx in range(da.sizes["time"]):
            daily = da.isel(time = time_idx)
            daily_time = pd.Timestamp(daily.coords["time"].values).normalize()
            if "time" in daily.coords and "time" not in daily.dims:
                daily = daily.drop_vars("time")
            if extent:
                if daily.rio.crs is not None:
                    daily = _clip_to_extent(daily, grid, extent)
                else:
                    daily = _subset_to_extent(daily, lat_dim, lon_dim, extent)
            daily = daily.load()

            broadcast = _broadcast_single_pixel(daily, grid)
            if broadcast is not None:
                daily = broadcast
            else:
                daily = _reproject_to_template(daily, grid, resampling = Resampling.bilinear)
            daily = daily.astype(dtype)
            daily = daily.expand_dims(time = [np.datetime64(daily_time)])
            layers.append(daily)

    result = xr.concat(layers, dim = "time")
    result.name = out_name
    result.attrs.update({"long_name": long_name, "units": units, "source_variable": var_name})
    return result


def _prepare_et_daily_layer(
    path: Path,
    date: pd.Timestamp,
    grid: TargetGrid,
    band_name: str,
    dtype: str,
) -> xr.DataArray:
    da_full = rioxarray.open_rasterio(path, masked = True)
    if da_full.rio.crs is None:
        da_full = da_full.rio.write_crs(grid.crs)

    descriptions = getattr(da_full.rio, "descriptions", None) or ()
    band_index = None
    if band_name in descriptions:
        band_index = descriptions.index(band_name)
    elif "band" in da_full.coords:
        band_labels = [str(val) for val in da_full.coords["band"].values.tolist()]
        if band_name in band_labels:
            band_index = band_labels.index(band_name)

    if band_index is None:
        if "band" in da_full.coords and da_full.coords["band"].size > 0:
            warnings.warn(
                f"{band_name} band not found in {path}; defaulting to first band.",
                RuntimeWarning,
                stacklevel = 2,
            )
            band_index = 0
        else:
            raise ValueError(f"{band_name} band not found in {path}")

    da = da_full.isel(band = band_index)
    if "band" in da.dims:
        da = da.squeeze("band", drop = True)
    da = _crop_raster_to_grid(da, grid, buffer_pixels = 2)
    da = da.astype("float64") * 86400.0
    da = _reproject_to_template(da, grid, resampling = Resampling.bilinear)
    da = da.astype(dtype)
    da = da.assign_coords(time = date).expand_dims("time")
    da.attrs.update({"units": "mm day-1"})
    return da


def _init_et_worker(grid: TargetGrid, band_name: str, dtype: str) -> None:
    global _ET_WORKER_STATE
    _ET_WORKER_STATE = {
        "grid": grid,
        "band_name": band_name,
        "dtype": dtype,
    }


def _load_et_daily_task(task: Tuple[int, str, str]) -> Tuple[int, xr.DataArray]:
    idx, path_str, date_str = task
    state = _ET_WORKER_STATE
    da = _prepare_et_daily_layer(
        path = Path(path_str),
        date = pd.Timestamp(date_str),
        grid = state["grid"],
        band_name = str(state["band_name"]),
        dtype = str(state["dtype"]),
    )
    return idx, da


def resolve_rain_file(rain_file, start: pd.Timestamp, end: pd.Timestamp) -> Path:
    """The precipitation file that preprocessing reads: a stack file gives way to the one of the same folder for the window."""
    path = Path(rain_file).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Precipitation file not found: {path}")
    if path.name.startswith("precipitation_daily_"):
        companion = path.with_name(f"precipitation_daily_{start:%Y-%m-%d}_{end:%Y-%m-%d}.nc")
        if companion.exists():
            path = companion
    return path


def process_precipitation(args: argparse.Namespace, grid: TargetGrid, start: pd.Timestamp, end: pd.Timestamp) -> xr.DataArray:
    expected_dates = pd.date_range(start = start, end = end, freq = "D")
    if args.rain_file:
        path = resolve_rain_file(args.rain_file, start, end)
        with xr.open_dataset(path, decode_coords="all") as ds:
            if args.rain_var not in ds:
                raise KeyError(f"Variable '{args.rain_var}' not found in precipitation dataset: {path}")
            rain = spatial(_require_daily_coverage(ds[args.rain_var], expected_dates, "Precipitation"))
            if args.extent:
                extent = tuple(args.extent)
                if rain.rio.crs is not None:
                    rain = _clip_to_extent(rain, grid, extent)
                else:
                    rain = _subset_to_extent(rain, grid.lat_dim, grid.lon_dim, extent)
            rain = rain.load()
        if rain.sizes.get("time", 0) == 0:
            raise ValueError("No precipitation data found in the requested date range.")
        rain = _require_daily_coverage(rain, expected_dates, "Precipitation")
    else:
        month_pattern = args.rain_filename_pattern or "ANUClimate_v2-0_rain_daily_{year}{month:02d}.nc"
        rain_root = Path(args.rain_root).expanduser().resolve()
        if "{month" in month_pattern:
            month_paths = _generate_month_paths(rain_root, month_pattern, start, end)
        else:
            month_paths = _generate_year_paths(rain_root, month_pattern, start, end)

        data_arrays: List[xr.DataArray] = []
        total_paths = len(month_paths)
        extent = tuple(args.extent) if args.extent else None
        if args.workers > 1 and total_paths > 1:
            effective_workers = min(args.workers, total_paths)
            print(
                f"Rain processing with process workers: requested={args.workers}, "
                f"effective={effective_workers}, files={total_paths}",
                flush = True,
            )
            with ProcessPoolExecutor(
                max_workers = effective_workers,
                mp_context = _pool_context(),
                initializer = _init_rain_worker,
                initargs = (
                    grid,
                    args.rain_var,
                    start,
                    end,
                    extent,
                    args.lat_dim,
                    args.lon_dim,
                ),
            ) as executor:
                futures = [
                    executor.submit(_load_rain_file_task, (idx, str(path)))
                    for idx, path in enumerate(month_paths, start = 1)
                ]
                completed = 0
                for future in as_completed(futures):
                    _, da = future.result()
                    if da is not None:
                        data_arrays.append(da)
                    completed += 1
                    _print_progress("Rain files", completed, total_paths)
        else:
            for idx, path in enumerate(month_paths, start = 1):
                _print_progress("Rain files", idx, total_paths)
                da = _load_rain_file_for_window(
                    path = path,
                    rain_var = args.rain_var,
                    start = start,
                    end = end,
                    extent = extent,
                    grid = grid,
                    lat_dim = args.lat_dim,
                    lon_dim = args.lon_dim,
                )
                if da is not None:
                    data_arrays.append(da)

        if not data_arrays:
            raise ValueError("No precipitation data found in the requested date range.")
        rain = xr.concat(data_arrays, dim = "time").sortby("time")
        rain = _require_daily_coverage(rain, expected_dates, "Precipitation")

    broadcast = _broadcast_single_pixel(rain, grid)
    rain = broadcast if broadcast is not None else _reproject_to_template(rain, grid, resampling = Resampling.bilinear)
    rain = rain.astype(args.dtype)
    rain.name = "precipitation"
    rain.attrs.update({"long_name": "Daily precipitation", "units": "mm day-1"})
    return rain


def process_et(args: argparse.Namespace, grid: TargetGrid, dates: Sequence[pd.Timestamp]) -> Dict[str, xr.DataArray]:
    args = argparse.Namespace(**normalise_component_arguments(vars(args)))
    if args.et_file:
        path = Path(args.et_file).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"ET file not found: {path}")

        extent = tuple(args.extent) if args.extent else None
        components: Dict[str, xr.DataArray] = {}
        with xr.open_dataset(path, decode_coords="all") as ds:
            transpiration_var = component_variable(ds, "E_t", args.transpiration_var)
            tasks = [(transpiration_var, "E_t", "Daily plant transpiration", "mm day-1")]
            if args.soil_evaporation_var:
                evaporation_var = component_variable(ds, "E_s", args.soil_evaporation_var)
                tasks.append((evaporation_var, "E_s", "Daily soil evaporation", "mm day-1"))
            else:
                if args.et_var not in ds:
                    raise KeyError(f"Variable '{args.et_var}' not found in ET dataset: {path}")
                tasks.append((args.et_var, "et", "Daily evapotranspiration", "mm day-1"))
            # Validate optional fraction aliases without adding a new forcing output.
            if "f_t" in ds or "Tc" in ds:
                component_variable(ds, "f_t")
            tasks.append((args.ndvi_var, "ndvi", "Daily NDVI", "1"))
            has_ndvi = args.ndvi_var in ds

        active_tasks = [task for task in tasks if task[1] != "ndvi" or has_ndvi]
        if args.workers > 1 and len(active_tasks) > 1:
            print(
                "ET file processing uses sequential component reads to avoid "
                "duplicating large NetCDF arrays across worker processes.",
                flush = True,
            )
        for var_name, out_name, long_name, units in active_tasks:
            components[out_name] = _prepare_et_file_component(
                path = path,
                var_name = var_name,
                out_name = out_name,
                long_name = long_name,
                units = units,
                start_date = dates[0],
                end_date = dates[-1],
                grid = grid,
                extent = extent,
                lat_dim = args.lat_dim,
                lon_dim = args.lon_dim,
                dtype = args.dtype,
            )

        if "E_s" in components:
            et = (components["E_s"] + components["E_t"]).astype(args.dtype)
            et.name = "et"
            et.attrs.update({"long_name": "Daily evapotranspiration", "units": "mm day-1", "formula": "ET_a = E_s + E_t"})
            components["et"] = et
        for name in ("E_s", "E_t"):
            if name in components:
                components[name].attrs["description"] = "SEB forcing component before soil-water limitation"
                components[name].attrs["formula"] = {"E_s": "E_s = ET_a - E_t", "E_t": "E_t = f_t * ET_a"}[name]
        return components

    et_root = Path(args.et_root).expanduser().resolve()
    et_pattern = args.et_filename_pattern or "GLDAS_2.2_ET_SM_{year:04d}-{month:02d}-{day:02d}.tif"
    et_paths = _generate_daily_paths(et_root, et_pattern, dates)
    total_days = len(dates)
    band_name = args.et_var or "Evap_tavg"

    layers: List[xr.DataArray] = []
    if args.workers > 1 and total_days > 1:
        effective_workers = min(args.workers, total_days)
        print(
            f"ET daily processing with process workers: requested={args.workers}, "
            f"effective={effective_workers}, days={total_days}",
            flush = True,
        )
        ordered_layers: List[Optional[xr.DataArray]] = [None] * total_days
        with ProcessPoolExecutor(
            max_workers = effective_workers,
            mp_context = _pool_context(),
            initializer = _init_et_worker,
            initargs = (grid, band_name, args.dtype),
        ) as executor:
            futures = [
                executor.submit(_load_et_daily_task, (idx, str(path), date.strftime("%Y-%m-%d")))
                for idx, (path, date) in enumerate(zip(et_paths, dates), start = 1)
            ]
            completed = 0
            for future in as_completed(futures):
                idx, da = future.result()
                ordered_layers[idx - 1] = da
                completed += 1
                _print_progress("ET days", completed, total_days)
        layers = [layer for layer in ordered_layers if layer is not None]
    else:
        for idx, (path, date) in enumerate(zip(et_paths, dates), start = 1):
            _print_progress("ET days", idx, total_days)
            layers.append(
                _prepare_et_daily_layer(
                    path = path,
                    date = date,
                    grid = grid,
                    band_name = band_name,
                    dtype = args.dtype,
                )
            )

    et = xr.concat(layers, dim = "time")
    et.name = "et"
    et.attrs.update({"long_name": "Daily evapotranspiration", "units": "mm day-1"})
    return {"et": et}


def _parse_gssm_band_date(name: str) -> pd.Timestamp:
    match = re.fullmatch(r"band_(\d{4})_(\d{2})_(\d{2})_classification", name)
    if match is None:
        raise ValueError(f"Unsupported GSSM band name: {name}")
    year, month, day = match.groups()
    return pd.Timestamp(f"{year}-{month}-{day}")


def _initialize_ee(gee_project: str) -> None:
    try:
        ee.Initialize(project = gee_project)
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize Earth Engine with project '{gee_project}'.") from exc


def _validate_reference_source(reference_source: str) -> None:
    if reference_source != "gssm1km":
        raise ValueError(f"Unsupported reference_source '{reference_source}'. Only 'gssm1km' is supported.")


def _matching_gssm_image_ids(indices: Sequence[str], year: int) -> List[str]:
    prefix = f"SM{year}"
    return sorted(index for index in indices if index.startswith(prefix))


def _rename_reference_ssm(da: xr.DataArray) -> xr.DataArray:
    renamed = da.rename("reference_ssm")
    renamed.attrs.update(
        {
            "long_name": "Reference surface soil moisture",
            "units": "m3 m-3",
            "source": "gssm1km",
        }
    )
    return renamed


def _region_json_from_extent(extent: Tuple[float, float, float, float]) -> Dict[str, object]:
    min_lon, min_lat, max_lon, max_lat = [float(value) for value in extent]
    return {
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat],
        ]],
        "geodesic": False,
        "evenOdd": True,
    }


def _open_downloaded_raster(raw_bytes: bytes, name: str) -> xr.DataArray:
    with tempfile.TemporaryDirectory(prefix = f"{name}_") as temp_dir:
        temp_path = Path(temp_dir) / f"{name}.tif"
        temp_path.write_bytes(raw_bytes)
        try:
            return rioxarray.open_rasterio(temp_path, masked = True).load()
        except Exception:
            if not zipfile.is_zipfile(temp_path):
                raise
            with zipfile.ZipFile(temp_path) as archive:
                tif_members = [member for member in archive.namelist() if member.lower().endswith(".tif")]
                if not tif_members:
                    raise RuntimeError(f"Earth Engine download for '{name}' did not contain a GeoTIFF.")
                extracted_path = Path(temp_dir) / Path(tif_members[0]).name
                extracted_path.write_bytes(archive.read(tif_members[0]))
            return rioxarray.open_rasterio(extracted_path, masked = True).load()


def _download_ee_multiband_image(
    image: ee.Image,
    extent: Tuple[float, float, float, float],
    name: str,
    scale_m: float,
) -> xr.DataArray:
    band_names = image.bandNames().getInfo()
    projection = native_projection(image, band_names)
    url = image.getDownloadURL(
        {
            "name": name,
            **export_parameters(projection, extent),
            "filePerBand": False,
            "format": "GEO_TIFF",
        }
    )
    with requests.get(url, timeout = 300) as response:
        response.raise_for_status()
        da = _open_downloaded_raster(response.content, name)
    if "band" in da.dims:
        da = da.assign_coords(band = np.array(band_names, dtype = object))
    from types import SimpleNamespace
    verify_native_grid(SimpleNamespace(crs=da.rio.crs, transform=da.rio.transform(),
        height=da.sizes['y'], width=da.sizes['x']), projection)
    import json
    da.attrs['native_projection'] = json.dumps(projection, sort_keys=True)
    da.name = name
    return da


def _load_reference_ssm(
    *,
    extent: Tuple[float, float, float, float],
    dates: Sequence[pd.Timestamp],
    reference_ssm_asset: str,
    gee_project: str,
) -> xr.DataArray:
    _initialize_ee(gee_project)
    region = ee.Geometry.Rectangle(list(extent), proj = "EPSG:4326", geodesic = False)
    collection = ee.ImageCollection(reference_ssm_asset).filterBounds(region)
    all_indices = collection.aggregate_array("system:index").getInfo()

    year_stacks = []
    for year in sorted({date.year for date in dates}):
        year_indices = _matching_gssm_image_ids(all_indices, year)
        if not year_indices:
            raise ValueError(f"No gssm1km image found for year {year}.")

        year_images = [
            ee.Image(collection.filter(ee.Filter.eq("system:index", image_id)).first())
            for image_id in year_indices
        ]
        # A mosaic has no meaningful native grid until congruence is checked.
        from affine import Affine
        projections = [native_projection(image.select(0)) for image in year_images]
        origin = projections[0]
        for projection in projections[1:]:
            relative = ~Affine(*origin['transform']) * Affine(*projection['transform'])
            if (origin['crs'] != projection['crs'] or
                    not np.allclose([relative.a, relative.b, relative.d, relative.e], [1,0,0,1], atol=1e-8) or
                    max(abs(relative.c-round(relative.c)), abs(relative.f-round(relative.f))) > 1e-6):
                raise ValueError('GSSM source tiles have incompatible native grids')
        year_image = ee.ImageCollection(year_images).mosaic().setDefaultProjection(year_images[0].select(0).projection())
        selected = []
        for band_name in year_image.bandNames().getInfo():
            band_date = _parse_gssm_band_date(band_name)
            if dates[0] <= band_date <= dates[-1]:
                selected.append((band_name, band_date))

        if not selected:
            continue

        raw_year = _download_ee_multiband_image(
            year_image.select([band_name for band_name, _ in selected]),
            extent,
            f"gssm_raw_{year}",
            GSSM_EXPORT_SCALE_M,
        )
        raw_year = raw_year.rename({"band": "time"}).assign_coords(time = [band_date for _, band_date in selected])
        year_stacks.append(raw_year)

    if not year_stacks:
        raise ValueError("Requested dates do not overlap any gssm1km daily bands.")

    for stack in year_stacks[1:]:
        if stack.rio.crs != year_stacks[0].rio.crs or any(not np.array_equal(stack[k],year_stacks[0][k]) for k in ('x','y')):
            raise ValueError('GSSM annual exports do not share an identical native grid')
    raw = xr.concat(year_stacks, dim = "time").sortby("time")
    raw = raw.reindex(time=pd.DatetimeIndex(dates))
    scaled = raw / GSSM_SCALE_FACTOR
    scaled.attrs.update(raw.attrs)
    scaled.attrs['source_asset'] = reference_ssm_asset
    return _rename_reference_ssm(scaled)


def write_dataarray(da: xr.DataArray, output_path: Path):
    da = da.copy()
    da.attrs.pop("_FillValue", None)
    if da.rio.crs is not None:
        for x_dim,y_dim in (('x','y'),('lon','lat'),('longitude','latitude')):
            if x_dim in da.dims and y_dim in da.dims:
                da.rio.set_spatial_dims(x_dim=x_dim,y_dim=y_dim,inplace=True)
                break
        # In-place metadata writes retain custom lat/lon accessor dimensions.
        da.rio.write_crs(da.rio.crs,inplace=True)
        da.rio.write_transform(da.rio.transform(),inplace=True)
        da.rio.write_coordinate_system(inplace=True)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    encoding = {da.name: _standard_encoding(str(da.dtype))}
    if "grid_mapping" in da.encoding:
        encoding[da.name]["grid_mapping"] = da.encoding["grid_mapping"]
    atomic_netcdf(da.to_dataset(name=da.name), output_path, encoding=encoding)


def _write_preprocess_outputs(
    output_dir: Path,
    outputs: Dict[str, xr.DataArray],
    soil_arrays: Dict[str, xr.DataArray],
) -> Dict[str, Path]:
    written: Dict[str, Path] = {}
    for filename, da in outputs.items():
        path = output_dir / filename
        write_dataarray(da, path)
        written[filename] = path

    for name, da in soil_arrays.items():
        filename = f"soil_{name}.nc"
        path = output_dir / filename
        write_dataarray(da, path)
        written[filename] = path
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = ComponentArgumentParser(description = "Preprocess spatial datasets into aligned SWB NetCDF files.")
    parser.add_argument("--start-date", type = str, help = "Simulation start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type = str, help = "Simulation end date (YYYY-MM-DD).")
    parser.add_argument("--date-range", nargs = 2, metavar = ("START", "END"), help = "Shortcut for start/end date.")
    parser.add_argument(
        "--extent",
        nargs = 4,
        type = float,
        metavar = ("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help = "Spatial extent.",
    )
    parser.add_argument("--sm-res", type = float, help = "Legacy explicit geographic resolution; use a native grid template for new runs.")
    parser.add_argument("--grid-template", help="Raster or NetCDF whose exact grid defines preparation.")
    parser.add_argument("--grid-template-var", help="Spatial variable in a NetCDF template.")
    parser.add_argument("--template-extent", nargs=4, type=float,
        help="Exact AOI bounds used for template cropping and whole-cell admission.")
    parser.add_argument("--template-extent-crs", help="CRS of template-extent; provide both settings together.")
    parser.add_argument("--grid-mode", choices=("reference", "landsat", "legacy"), default="legacy")
    parser.add_argument("--resampling", choices=("average", "bilinear", "nearest"), default="bilinear")
    parser.add_argument("--crs", default = "EPSG:4326", help = "Target CRS.")
    parser.add_argument("--lat-dim", default = "lat", help = "Latitude dimension name.")
    parser.add_argument("--lon-dim", default = "lon", help = "Longitude dimension name.")
    parser.add_argument("--dtype", choices = ("float32", "float64"), default = "float32", help = "Storage dtype.")
    parser.add_argument("--workers", type = int, default = 1, help = "Number of worker processes for rain/ET preprocessing.")

    parser.add_argument("--rain-file", help = "Single NetCDF file containing daily precipitation.")
    parser.add_argument(
        "--rain-root",
        default = None,
        help = "Base directory for precipitation NetCDFs.",
    )
    parser.add_argument("--rain-var", default = "rain", help = "Variable name in precipitation files.")
    parser.add_argument("--effective-rainfall", choices = EFFECTIVE_RAINFALL_OPTIONS, default = "smith1992",
                        help = "Share of the precipitation that enters the soil column: Smith (1992) monthly factor, or all of it.")
    parser.add_argument("--rain-filename-pattern", help = "Filename pattern with {year} and {month} placeholders.")

    parser.add_argument("--et-file", help = "Single NetCDF file containing daily ET and transpiration inputs.")
    parser.add_argument(
        "--et-root",
        default = None,
        help = "Directory containing daily ET GeoTIFFs.",
    )
    parser.add_argument("--soil-evaporation-var", "--e-var", action=ComponentArgument, help = "Variable name for daily soil evaporation in --et-file NetCDF.")
    parser.add_argument("--et-var", default = "Evap_tavg", help = "Band or variable name for evapotranspiration.")
    parser.add_argument("--transpiration-var", "--t-var", action=ComponentArgument, default = "E_t", help = "Variable name for daily transpiration in --et-file NetCDF.")
    parser.add_argument(
        "--ndvi-var",
        default = "ndvi_interp",
        help = "Variable name for daily NDVI in --et-file NetCDF.",
    )
    parser.add_argument(
        "--transpiration-fraction-var", "--tc-var", action=ComponentArgument,
        default = "f_t",
        help = "Reserved compatibility option (unused); preprocessing does not generate a transpiration fraction.",
    )
    parser.add_argument("--et-filename-pattern", help = "ET filename pattern with {year}, {month}, {day} placeholders.")

    parser.add_argument(
        "--output-dir",
        default = "outputs/swb_inputs",
        help = "Directory for processed outputs.",
    )
    parser.add_argument(
        "--soil-source",
        default = "openlandmap",
        help = (
            "Implemented soil backends: openlandmap, mlcons, custom. SLGA is reserved."
        ),
    )
    parser.add_argument(
        "--openlandmap-missing-soc-g-per-kg",
        type = float,
        default = 5.0,
        help = "Default SOC value in g/kg for masked OpenLandMap SOC pixels where texture predictors are valid.",
    )
    parser.add_argument("--soil-file", help="Custom hydraulic properties in one NetCDF, or one soil profile as a CSV table.")
    parser.add_argument("--openlandmap-maximum-om-percent", type=float,
        help="Optional upper organic-matter mass-percent applicability bound for pedotransfer.")
    parser.add_argument("--native-cache-dir", help="Persistent native OpenLandMap cache directory.")
    parser.add_argument("--soil-input-dir", help="Custom hydraulic NetCDF or GeoTIFF directory (soil_<property>.nc or .tif).")
    parser.add_argument("--soil-mlcons-dir", help="MLConstraints texture/SOC rasters or RDS directory.")
    parser.add_argument("--soil-layer-bottoms-mm", nargs="+", type=float, help="Actual lower layer boundaries in mm.")
    parser.add_argument("--reference-file", help="Local reference SSM NetCDF; avoids GEE reference download.")
    parser.add_argument("--reference-var", default="reference_ssm", help="Local reference variable (m3 m-3).")
    parser.add_argument("--reference-source", default = "gssm1km", help = "Reference SSM source. Only 'gssm1km' is supported.")
    parser.add_argument(
        "--reference-ssm-asset",
        default = GSSM_ASSET,
        help = "Earth Engine ImageCollection asset for the reference SSM source.",
    )
    parser.add_argument("--gee-project", default = None, help = "Google Earth Engine project for preprocessing.")
    parser.add_argument("--skip-reference-ssm", action = "store_true", help = "Skip reference SSM preprocessing.")
    return parser


def _build_args(kwargs: Dict[str, object]) -> argparse.Namespace:
    kwargs = normalise_component_arguments(kwargs)
    parser = build_parser()
    defaults: Dict[str, object] = {}
    valid_names = set()
    for action in parser._actions:
        if action.dest == "help":
            continue
        valid_names.add(action.dest)
        defaults[action.dest] = None if action.default is argparse.SUPPRESS else action.default

    unknown = sorted(set(kwargs).difference(valid_names))
    if unknown:
        raise TypeError(f"Unexpected preprocess_inputs arguments: {', '.join(unknown)}")

    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def preprocess_inputs(**kwargs):
    args = _build_args(kwargs)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if (args.template_extent is None) != (args.template_extent_crs is None):
        raise ValueError('Provide template_extent and template_extent_crs together')
    if args.template_extent is not None and args.grid_mode == 'legacy':
        raise ValueError('Explicit template AOI requires a native grid mode')

    soil_api.validate_soil_source(args.soil_source)
    _validate_reference_source(args.reference_source)
    if not args.rain_file and not args.rain_root:
        raise ValueError("Provide rain_file or rain_root with complete calendar-month precipitation.")
    if not args.et_file and not args.et_root:
        raise ValueError("Provide et_file or et_root.")
    online = args.soil_source == "openlandmap" or (not args.skip_reference_ssm and not args.reference_file)
    if online and (not isinstance(args.gee_project, str) or not args.gee_project.strip()):
        raise ValueError("gee_project is required for the selected online preprocessing stages.")
    start, end = _ensure_date_inputs(args)
    dates = pd.date_range(start = start, end = end, freq = "D")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    native_reference = None
    if args.grid_mode == "reference":
        if args.skip_reference_ssm:
            raise ValueError("Reference-grid preparation requires reference SSM")
        if args.reference_file:
            with xr.open_dataset(args.reference_file, decode_coords="all") as ds:
                native_reference = ds[args.reference_var].reindex(time=dates).load()
            if str(native_reference.attrs.get("units", "")).strip() not in {"m3 m-3", "m^3/m^3", "m3/m3"}:
                raise ValueError("Local reference SSM requires volumetric units m3 m-3")
        else:
            native_reference = _load_reference_ssm(extent=tuple(args.extent), dates=dates,
                reference_ssm_asset=args.reference_ssm_asset, gee_project=args.gee_project)
        native_path = output_dir / "reference_native.nc"
        write_dataarray(native_reference.rename("reference_ssm"), native_path)
        args.grid_template, args.grid_template_var = str(native_path), "reference_ssm"
        args.resampling = "average"
    elif args.grid_mode == "landsat" and not args.grid_template:
        args.grid_template, args.grid_template_var = args.et_file, args.et_var
    grid = _build_target_grid(args)
    if args.grid_mode == "landsat":
        from pyproj import CRS
        crs = CRS.from_user_input(grid.crs)
        if not crs.utm_zone or not np.allclose(np.abs(grid.template.rio.resolution()), 30., rtol=0, atol=1e-6):
            raise ValueError("Run grid must be a native Landsat UTM template with 30 m pixels")
    args.lat_dim, args.lon_dim, args.crs = grid.lat_dim, grid.lon_dim, grid.crs

    month_start, month_end = month_bounds(start, end)
    rain_context = process_precipitation(args, grid, month_start, month_end)
    effective_context = compute_effective_precipitation(rain_context, args.dtype, args.effective_rainfall)
    rain = rain_context.sel(time=slice(start, end))
    effective_precip = effective_context.sel(time=slice(start, end))
    et_components = process_et(args, grid, dates)

    soil_outputs = soil_api.load_soil_properties(
        soil_source = args.soil_source,
        args = args,
        grid = grid,
        reproject_to_template = _reproject_to_template,
    )
    soil_arrays = {name:da.rio.write_crs(grid.crs).rio.set_spatial_dims(x_dim=grid.lon_dim,y_dim=grid.lat_dim)
                      .rio.write_transform(grid.template.rio.transform())
                   for name,da in soil_outputs.arrays.items()}
    aoi = None
    if args.template_extent is not None:
        from pysweb.io.grids import intersecting_cells
        aoi = intersecting_cells(grid.template,args.template_extent,args.template_extent_crs)
        rename = {key:value for key,value in [('y',grid.lat_dim),('x',grid.lon_dim)] if key != value}
        if rename:
            aoi = aoi.rename(rename).rio.set_spatial_dims(x_dim=grid.lon_dim,y_dim=grid.lat_dim)
        for name,array in soil_arrays.items():
            xr.align(array,aoi,join='exact')
            soil_arrays[name] = array.where(aoi)

    outputs: Dict[str, xr.DataArray] = {
        f"rain_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc": rain,
        f"effective_precip_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc": effective_precip,
        f"et_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc": et_components["et"],
    }
    if aoi is not None:
        outputs['aoi_support.nc'] = aoi.astype('uint8')
        atomic_json(output_dir/'aoi-selection.json',dict(bounds=args.template_extent,
            bounds_crs=args.template_extent_crs,grid_crs=grid.crs,
            grid_bounds=list(grid.template.rio.bounds()),grid_shape=list(grid.template.shape),
            geometric_window_cells=int(aoi.size),intersecting_cells=int(aoi.sum()),
            weighting='Original full-cell area; no partial-AOI cell weighting',
            selection='Whole cells intersecting the configured AOI; boundary touches included'))
    if "E_t" in et_components:
        outputs[f"transpiration_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = et_components["E_t"]
    if "E_s" in et_components:
        outputs[f"soil_evaporation_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = et_components["E_s"]
    if "ndvi" in et_components:
        outputs[f"ndvi_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = et_components["ndvi"]
    if native_reference is not None:
        reference_ssm = _reproject_to_template(native_reference, grid, resampling=Resampling.nearest)
        outputs[f"reference_ssm_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = _rename_reference_ssm(reference_ssm)
    elif not args.skip_reference_ssm and args.reference_file:
        with xr.open_dataset(args.reference_file, decode_coords="all") as ds:
            reference_ssm = daily_data(ds[args.reference_var], start, end, "Reference SSM").load()
        if str(reference_ssm.attrs.get("units", "")).strip() not in {"m3 m-3", "m^3/m^3", "m3/m3"}:
            raise ValueError("Local reference SSM requires volumetric units m3 m-3.")
        reference_ssm = _reproject_to_template(reference_ssm, grid, resampling=Resampling.bilinear)
        outputs[f"reference_ssm_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = _rename_reference_ssm(reference_ssm)
    elif not args.skip_reference_ssm:
        reference_ssm = _load_reference_ssm(
            extent = tuple(args.extent),
            dates = dates,
            reference_ssm_asset = args.reference_ssm_asset,
            gee_project = args.gee_project,
        )
        reference_ssm = _reproject_to_template(reference_ssm, grid, resampling = Resampling.bilinear)
        outputs[f"reference_ssm_daily_{start:%Y%m%d}_{end:%Y%m%d}.nc"] = reference_ssm

    written = _write_preprocess_outputs(output_dir, outputs, soil_arrays)
    paths = [Path(p) for p in (args.rain_file,args.et_file,args.soil_file,args.reference_file,args.grid_template) if p]
    if args.rain_file:
        companion = Path(args.rain_file).with_name(f"precipitation_daily_{month_start:%Y-%m-%d}_{month_end:%Y-%m-%d}.nc")
        if companion.exists():
            paths.append(companion)
    # The files of a folder of own soil that were read enter the manifest, under
    # the names that the reader resolved, and no other file of the folder.
    if args.soil_source == "custom" and args.soil_input_dir:
        from pysweb.soil.custom import source_files
        paths.extend(source_files(soil_input_dir=args.soil_input_dir))
    for directory, pattern in [(None if args.soil_source == "custom" else args.soil_input_dir,"*.nc"),(args.soil_mlcons_dir,"*")]:
        if directory:
            paths.extend(p for p in Path(directory).glob(pattern) if p.is_file())
    if args.rain_root and not args.rain_file:
        pattern = args.rain_filename_pattern or "ANUClimate_v2-0_rain_daily_{year}{month:02d}.nc"
        generator = _generate_month_paths if "{month" in pattern else _generate_year_paths
        paths.extend(generator(Path(args.rain_root),pattern,month_start,month_end))
    if args.et_root and not args.et_file:
        pattern = args.et_filename_pattern or "GLDAS_2.2_ET_SM_{year:04d}-{month:02d}-{day:02d}.tif"
        paths.extend(p for p in _generate_daily_paths(Path(args.et_root),pattern,dates) if p.exists())
    if args.native_cache_dir:
        caches = Path(args.native_cache_dir).glob('*.nc')
        if args.soil_source == "openlandmap":
            from pysweb.soil.openlandmap import is_current_predictor_cache
            caches = [p for p in caches if is_current_predictor_cache(p)]
        paths.extend(caches)
    manifest = input_manifest(vars(args), paths)
    manifest["monthly_context"] = [str(month_start.date()),str(month_end.date())]
    manifest["remote_sources"] = {"soil_source":args.soil_source,"reference_asset":args.reference_ssm_asset if not args.skip_reference_ssm and not args.reference_file else None}
    from pysweb.soil.openlandmap import OPENLANDMAP_DATASETS
    if args.soil_source == "openlandmap":
        manifest["remote_sources"]["openlandmap_assets"] = OPENLANDMAP_DATASETS
    manifest["outputs"] = {name:{"path":str(path), "sha256":sha256(path)} for name,path in written.items()}
    atomic_json(output_dir/f"preprocess_{start:%Y%m%d}_{end:%Y%m%d}.manifest.json",manifest)
    return written


def main(argv: Sequence[str] | None = None):
    args = build_parser().parse_args(argv)
    return preprocess_inputs(**vars(args))


class _CallablePreprocessModule(types.ModuleType):
    def __call__(self, **kwargs):
        return preprocess_inputs(**kwargs)


sys.modules[__name__].__class__ = _CallablePreprocessModule


if __name__ == "__main__":
    main()
