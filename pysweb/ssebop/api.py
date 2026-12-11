#!/usr/bin/env python3
"""
Script: api.py
Objective: Provide package-owned SSEBop input-preparation and model-run APIs.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-17
Last updated: 2026-12-11
Inputs: API parameters, optional Landsat config templates, local Landsat GeoTIFFs, meteorology NetCDFs, and DEM rasters.
Outputs: Prepared inputs plus SSEBop ET GeoTIFF and NetCDF products in the requested output directory.
Usage: import pysweb.ssebop.api
Dependencies: numpy, pandas, pyproj, PyYAML, rasterio, rioxarray, scipy, xarray; pysweb
"""
from __future__ import annotations

import glob
import multiprocessing as mp
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import repeat
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import rasterio
import rioxarray  # noqa: F401
import xarray as xr
from pyproj import CRS, Transformer

from pysweb.contracts import month_bounds
from pysweb.dem import api as dem_api
from pysweb.met.era5land import download as era5land_download
from pysweb.met.era5land import stack as era5land_stack
from pysweb.met.paths import infer_met_var_from_path, resolve_met_input_paths
from pysweb.ssebop.core import (
    LocalFanoConfig,
    build_doy_climatology,
    compute_dt_daily,
    et_fraction_xr,
    et_from_fraction,
    tcold_fano_local_xr,
    tcold_fano_simple_xr,
)
from pysweb.ssebop.grid import reproject_match, reproject_match_crop_first
from pysweb.io.grids import align_to_grid
from pysweb.ssebop.quality import (convert_landsat_reflectance, landsat_c2_qa_mask,
                                   landsat_c2_l2_bands, scene_cross_sensor, validate_cross_sensor)
from pysweb.ssebop.landcover import (
    load_worldcover_landcover,
    worldcover_masks,
)

_SCENE_WORKER_CONTEXT: Optional[Dict[str, object]] = None


def _pool_context():
    try:
        return mp.get_context("fork")
    except ValueError:
        return None


def _init_scene_worker_context(scene_context: Dict[str, object]) -> None:
    global _SCENE_WORKER_CONTEXT
    _SCENE_WORKER_CONTEXT = scene_context


def _validate_extent(extent: list[float]) -> list[float]:
    if not isinstance(extent, (list, tuple)) or len(extent) != 4:
        raise ValueError(
            "extent must be a four-value sequence: [min_lon, min_lat, max_lon, max_lat]."
        )

    try:
        min_lon, min_lat, max_lon, max_lat = [float(value) for value in extent]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "extent must contain numeric min/max longitude and latitude values."
        ) from exc

    if (not np.all(np.isfinite([min_lon, min_lat, max_lon, max_lat]))
            or not (-180 <= min_lon < max_lon <= 180)
            or not (-90 <= min_lat < max_lat <= 90)):
        raise ValueError(
            "extent must satisfy min_lon < max_lon and min_lat < max_lat."
        )

    return [min_lon, min_lat, max_lon, max_lat]


def prepare_inputs(
    *,
    date_range: str,
    extent: list[float],
    met_source: str,
    gee_project: str,
    landsat_dir: str,
    met_raw_dir: str,
    met_stack_dir: str,
    dem_dir: str,
    dem_source: str = "nasadem",
    gee_config_template: str | None = None,
    sensors: tuple[str, ...] | list[str] = ("LC08", "LC09"),
    landcover_file: str | None = None,
) -> None:
    from pysweb.ssebop import landsat

    gee_project = gee_project.strip()
    if not gee_project:
        raise ValueError("gee_project must be a non-empty string.")
    extent = _validate_extent(extent)
    dem_api.validate_dem_source(dem_source)

    start_date, end_date = landsat.parse_date_range(date_range)
    if datetime.fromisoformat(start_date) > datetime.fromisoformat(end_date):
        raise ValueError("date_range start date must be on or before the end date.")

    if met_source != "era5land":
        raise NotImplementedError(f"Unsupported met_source: {met_source}")

    landsat.prepare_landsat_inputs(
        date_range = date_range,
        extent = extent,
        out_dir = landsat_dir,
        gee_project = gee_project,
        gee_config_template = gee_config_template,
        sensors = sensors,
    )

    from pysweb.io.acquisition import acquire_worldcover, worldcover_extent
    from pysweb.ssebop.landcover import WORLDCOVER_FILENAME
    if landcover_file is None or not Path(landcover_file).exists():
        coverage = worldcover_extent(Path(landsat_dir).glob('*.tif'), extent)
        acquire_worldcover(landcover_file or str(Path(dem_dir)/WORLDCOVER_FILENAME),
                          coverage, gee_project=gee_project)

    month_start, month_end = month_bounds(start_date, end_date)
    era5land_download.download_era5land_daily(
        start_date = month_start.strftime("%Y-%m-%d"),
        end_date = month_end.strftime("%Y-%m-%d"),
        extent = extent,
        output_dir = met_raw_dir,
        gee_project = gee_project,
    )

    # Native meteorology pixels extend beyond the requested bounding box.
    # Reference ET needs elevation over those whole footprints.
    dem_extent = era5land_stack.native_download_extent(met_raw_dir, start_date, end_date)
    prepared_dem_path = dem_api.prepare_dem(
        dem_source = dem_source,
        gee_project = gee_project,
        extent = dem_extent,
        output_path = str(Path(dem_dir) / "nasadem.tif"),
    )

    era5land_stack.stack_era5land_daily_inputs(
        raw_dir = met_raw_dir,
        dem = prepared_dem_path,
        start_date = start_date,
        end_date = end_date,
        output_dir = met_stack_dir,
    )
    if (start_date, end_date) != (month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")):
        era5land_stack.stack_era5land_daily_inputs(
            raw_dir=met_raw_dir, dem=prepared_dem_path,
            start_date=month_start.strftime("%Y-%m-%d"), end_date=month_end.strftime("%Y-%m-%d"),
            output_dir=met_stack_dir,
        )


def list_landsat_files(landsat_dir: str, pattern: str) -> List[str]:
    return sorted(glob.glob(os.path.join(landsat_dir, pattern)))


def parse_date_from_filename(path: str) -> str:
    match = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{8})(?!\d)", os.path.basename(path))
    if not match:
        raise ValueError(f"Could not parse date from filename: {path}")
    value = match.group(1)
    return datetime.strptime(value, "%Y%m%d" if len(value) == 8 else "%Y-%m-%d").strftime("%Y-%m-%d")


def parse_date_range(date_range: str) -> Tuple[str, str]:
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", date_range)
    if len(dates) != 2:
        raise ValueError("date_range must include two dates in YYYY-MM-DD format.")
    return dates[0], dates[1]


def filter_landsat_files_by_date(
    landsat_files: Sequence[str],
    date_range: Optional[str],
) -> List[str]:
    if not date_range:
        return list(landsat_files)

    start_date, end_date = parse_date_range(date_range)
    start_dt = datetime.fromisoformat(start_date)
    end_dt = datetime.fromisoformat(end_date)
    kept: List[str] = []

    for path in landsat_files:
        date_str = parse_date_from_filename(path)
        dt = datetime.fromisoformat(date_str)
        if start_dt <= dt <= end_dt:
            kept.append(path)

    return kept


def read_geotiff_bands(path: str) -> Dict[str, xr.DataArray]:
    da = rioxarray.open_rasterio(path, masked=True)
    with rasterio.open(path) as src:
        descriptions = list(src.descriptions)

    if not any(descriptions):
        descriptions = [f"band{i}" for i in range(1, da.sizes["band"] + 1)]

    bands = {}
    for index, name in enumerate(descriptions, start=1):
        bands[name] = da.sel(band=index).rename(name)
        if name in {"QA_PIXEL", "QA_RADSAT"}:
            # GeoTIFF nodata=0 may apply to every band, but zero QA is valid.
            # Read the raw flags; optical/thermal nodata still excludes pixels.
            with rasterio.open(path) as src:
                bands[name] = bands[name].copy(data=src.read(index, masked=False))

    return bands


def ensure_spatial_dims(da: xr.DataArray) -> xr.DataArray:
    if {"x", "y"}.issubset(set(da.dims)):
        return da
    if {"lon", "lat"}.issubset(set(da.dims)):
        da = da.rename({"lon": "x", "lat": "y"})
    return da


def _coerce_paths(path: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(path, (list, tuple)):
        return list(path)
    return [path]


def open_meteorology_da(
    path: Union[str, Sequence[str]],
    var: Optional[str],
    default_var: Optional[str] = None,
) -> xr.DataArray:
    paths = _coerce_paths(path)
    if len(paths) == 1:
        ds = xr.open_dataset(paths[0])
    else:
        try:
            ds = xr.open_mfdataset(paths, combine="by_coords")
        except ValueError:
            datasets = []
            for one_path in paths:
                ds_part = xr.open_dataset(one_path)
                ds_part = ds_part.copy()
                ds_part.attrs = {}
                datasets.append(ds_part)
            ds = xr.combine_by_coords(datasets, combine_attrs="override")

    if var is None:
        var = infer_met_var_from_path(
            paths[0],
            default_var = default_var if len(paths) == 1 else None,
        )

    if var:
        if var not in ds:
            raise ValueError(f"Variable '{var}' not found in {path}")
        da = ds[var]
    else:
        da = ds.to_array().squeeze("variable", drop=True)

    da = ensure_spatial_dims(da)
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")
    return da


def scale_landsat_sr(band: xr.DataArray) -> xr.DataArray:
    return band * 0.0000275 - 0.2


def scale_landsat_st(band: xr.DataArray) -> xr.DataArray:
    return band * 0.00341802 + 149.0


def _slice_to_date_range(da: xr.DataArray, date_range: Optional[str]) -> xr.DataArray:
    if not date_range or "time" not in da.coords:
        return da

    start_date, end_date = parse_date_range(date_range)
    return da.sel(time=slice(start_date, end_date))


def build_lat_lon(template: xr.DataArray) -> Tuple[xr.DataArray, xr.DataArray]:
    transform = template.rio.transform()
    height, width = template.shape
    xs = transform.c + transform.a * (np.arange(width) + 0.5)
    ys = transform.f + transform.e * (np.arange(height) + 0.5)
    xv, yv = np.meshgrid(xs, ys)

    crs = template.rio.crs
    if crs is None:
        raise ValueError("Template raster has no CRS")

    if CRS.from_user_input(crs).to_epsg() == 4326:
        lon = xr.DataArray(xv, dims=("y", "x"))
        lat = xr.DataArray(yv, dims=("y", "x"))
        return lat, lon

    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon_vals, lat_vals = transformer.transform(xv, yv)
    lat = xr.DataArray(lat_vals, dims=("y", "x"))
    lon = xr.DataArray(lon_vals, dims=("y", "x"))
    return lat, lon


def assign_dim_coords_from_reference(
    data: xr.DataArray,
    reference: xr.DataArray,
    exclude_dims: Sequence[str] = (),
) -> xr.DataArray:
    excluded = set(exclude_dims)
    coords = {}

    for dim in data.dims:
        if dim in excluded or dim not in reference.dims or dim not in reference.coords:
            continue
        if data.sizes[dim] != reference.sizes[dim]:
            raise ValueError(
                f"Cannot assign coordinate '{dim}': size {data.sizes[dim]} does not match reference size {reference.sizes[dim]}"
            )
        coords[dim] = reference.coords[dim].copy()

    if not coords:
        return data

    return data.assign_coords(coords)


def load_output_stack(
    records: Sequence[Tuple[np.datetime64, str]],
    var_name: str,
    reference_grid: Optional[xr.DataArray] = None,
) -> xr.DataArray:
    arrays: List[xr.DataArray] = []
    times: List[np.datetime64] = []

    for ts, path in sorted(records, key=lambda item: item[0]):
        da = rioxarray.open_rasterio(path, masked=True).squeeze("band", drop=True).rename(var_name)
        if reference_grid is not None:
            da = align_to_grid(da, reference_grid, resampling="bilinear")
        da = da.load()
        arrays.append(da.assign_coords(time=ts).expand_dims("time"))
        times.append(ts)

    return xr.concat(arrays, dim="time").assign_coords(time=times)


def interpolate_etf_daily(
    etf_stack: xr.DataArray,
    daily_time: xr.DataArray,
    max_gap_days: int,
) -> xr.DataArray:
    daily_time_ns = pd.to_datetime(daily_time.values, errors="coerce").values.astype("datetime64[ns]")
    if pd.isna(daily_time_ns).any():
        raise ValueError("daily_time contains non-convertible values")

    daily_time_dt = xr.DataArray(
        daily_time_ns,
        coords={"time": daily_time_ns},
        dims=("time",),
    )

    etf_time_ns = pd.to_datetime(etf_stack.time.values, errors="coerce").values.astype("datetime64[ns]")
    if pd.isna(etf_time_ns).any():
        raise ValueError("etf_stack.time contains non-convertible values")
    if not len(etf_time_ns) or np.any(np.diff(etf_time_ns) <= np.timedelta64(0, "ns")):
        raise ValueError("Satellite observation times must be non-empty, unique and increasing.")
    if max_gap_days < 0:
        raise ValueError("max_gap_days must be non-negative.")
    etf_stack = etf_stack.assign_coords(time=etf_time_ns)

    if len(etf_time_ns) == 1:
        return etf_stack.reindex(time=daily_time_ns).transpose(*etf_stack.dims)
    etf_daily = etf_stack.interp(time=daily_time_dt, method="linear")

    obs = np.array(etf_time_ns, dtype="datetime64[ns]")
    daily = np.array(daily_time_ns, dtype="datetime64[ns]")
    idx = np.searchsorted(obs, daily, side="right")
    prev = np.where(idx > 0, obs[idx - 1], np.datetime64("NaT", "ns"))
    idx_next = np.clip(idx, 0, len(obs) - 1)
    next_ = np.where(idx < len(obs), obs[idx_next], np.datetime64("NaT", "ns"))
    gap = (next_ - prev).astype("timedelta64[D]").astype("int64")
    gap[np.isnat(prev) | np.isnat(next_)] = max_gap_days + 1

    mask = xr.DataArray(
        (gap <= max_gap_days) | np.isin(daily, obs),
        coords={"time": daily_time_dt.values},
        dims=("time",),
    )
    etf_daily = etf_daily.where(mask)
    # A measured date is valid independently of the neighbouring interpolation gap.
    observed = xr.DataArray(np.isin(daily, obs), dims="time", coords={"time":daily_time_ns})
    etf_daily = etf_daily.where(~observed, etf_stack.reindex(time=daily_time_ns))
    etf_daily = etf_daily.transpose(*etf_stack.dims)
    etf_daily = assign_dim_coords_from_reference(etf_daily, etf_stack, exclude_dims=("time",))
    return etf_daily


def _gapfill_flat_chunk(
    flat_chunk: np.ndarray,
    times: np.ndarray,
    window_len: int,
    polyorder: int,
    min_samples: int,
) -> np.ndarray:
    from scipy.signal import savgol_filter

    out = np.array(flat_chunk, copy=True)

    for idx in range(out.shape[1]):
        series = out[:, idx]
        valid = np.isfinite(series)
        if valid.sum() < min_samples or valid.all():
            continue

        series_interp = pd.Series(series, index=times).interpolate(method="time", limit_direction="both")
        interp_values = series_interp.to_numpy()
        if not np.isfinite(interp_values).all():
            continue

        smooth = savgol_filter(interp_values, window_length=window_len, polyorder=polyorder, mode="interp")
        fill_mask = ~valid
        if fill_mask.any():
            series_filled = series.copy()
            series_filled[fill_mask] = smooth[fill_mask]
            out[:, idx] = series_filled

    return out


def gapfill_etf_savgol(
    etf_stack: xr.DataArray,
    window_days: int,
    min_samples: int,
    workers: int = 1,
) -> xr.DataArray:
    times = pd.to_datetime(etf_stack.time.values).to_numpy(dtype="datetime64[ns]")
    data = np.array(etf_stack.values, copy=True)

    if data.shape[0] < 3:
        return etf_stack

    deltas = np.diff(times).astype("timedelta64[D]").astype("float64")
    median_dt = np.nanmedian(deltas[deltas > 0]) if np.isfinite(deltas).any() else 1.0
    if not np.isfinite(median_dt) or median_dt <= 0:
        median_dt = 1.0

    window_len = int(np.floor(window_days / median_dt))
    if window_len < min_samples:
        window_len = min_samples
    if window_len % 2 == 0:
        window_len += 1
    if window_len > data.shape[0]:
        window_len = data.shape[0] if data.shape[0] % 2 == 1 else data.shape[0] - 1
    if window_len < 3:
        return etf_stack

    polyorder = min(2, window_len - 1)

    flat = data.reshape(data.shape[0], -1)
    missing_cols = np.any(~np.isfinite(flat), axis=0)
    if not missing_cols.any():
        return etf_stack

    target_cols = np.where(missing_cols)[0]
    target = flat[:, target_cols]

    if workers > 1 and target.shape[1] > 1:
        n_workers = min(workers, target.shape[1])
        chunk_size = int(np.ceil(target.shape[1] / n_workers))
        chunks = [target[:, i : i + chunk_size] for i in range(0, target.shape[1], chunk_size)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=_pool_context()) as executor:
            filled_chunks = list(
                executor.map(
                    _gapfill_flat_chunk,
                    chunks,
                    repeat(times, len(chunks)),
                    repeat(window_len, len(chunks)),
                    repeat(polyorder, len(chunks)),
                    repeat(min_samples, len(chunks)),
                )
            )
        target_filled = np.concatenate(filled_chunks, axis=1)
    else:
        target_filled = _gapfill_flat_chunk(target, times, window_len, polyorder, min_samples)

    flat_out = np.array(flat, copy=True)
    flat_out[:, target_cols] = target_filled
    filled = flat_out.reshape(data.shape).astype(data.dtype, copy=False)
    return etf_stack.copy(data=filled)


def _process_landsat_scene_worker(tif_path: str) -> Tuple[np.datetime64, str, str]:
    if _SCENE_WORKER_CONTEXT is None:
        raise RuntimeError("Scene worker context is not initialised")

    return process_landsat_scene(
        tif_path = tif_path,
        lst_band = str(_SCENE_WORKER_CONTEXT["lst_band"]),
        ndvi_band = str(_SCENE_WORKER_CONTEXT["ndvi_band"]),
        red_band = str(_SCENE_WORKER_CONTEXT["red_band"]),
        nir_band = str(_SCENE_WORKER_CONTEXT["nir_band"]),
        apply_water_mask = bool(_SCENE_WORKER_CONTEXT["apply_water_mask"]),
        water_mask = _SCENE_WORKER_CONTEXT["water_mask"],  # type: ignore[arg-type]
        dt_clim = _SCENE_WORKER_CONTEXT["dt_clim"],  # type: ignore[arg-type]
        tcold_config = _SCENE_WORKER_CONTEXT["tcold_config"],  # type: ignore[arg-type]
        tcold_method = str(_SCENE_WORKER_CONTEXT["tcold_method"]),
        landcover = _SCENE_WORKER_CONTEXT["landcover"],
        template_crs = _SCENE_WORKER_CONTEXT["template_crs"],  # type: ignore[arg-type]
        etf_dir = str(_SCENE_WORKER_CONTEXT["etf_dir"]),
        ndvi_dir = str(_SCENE_WORKER_CONTEXT["ndvi_dir"]),
        landsat_qa = str(_SCENE_WORKER_CONTEXT["landsat_qa"]),
        cross_sensor = _SCENE_WORKER_CONTEXT["cross_sensor"],
        gapfill_product = _SCENE_WORKER_CONTEXT.get("gapfill_products", {}).get(str(Path(tif_path).resolve())),
    )


def process_landsat_scene(
    tif_path: str,
    lst_band: str,
    ndvi_band: str,
    red_band: str,
    nir_band: str,
    apply_water_mask: bool,
    water_mask: Optional[xr.DataArray],
    dt_clim: xr.DataArray,
    template_crs: Optional[CRS],
    etf_dir: str,
    ndvi_dir: str,
    tcold_config: LocalFanoConfig | None = None,
    landsat_qa: str = "required",
    gapfill_product: str | None = None,
    output_template=None,
    meteorology_context=None,
    padding_protocol=None,
    tcold_method: str = "worldcover_fano",
    landcover: xr.DataArray | str | None = None,
    cross_sensor: str = "none",
    lst_limits: tuple[float, float] | None = None,
) -> Tuple[np.datetime64, str, str]:
    from pysweb.ssebop.fano import validate_method, worldcover_fano, FANO_VERSION
    validate_method(tcold_method, landcover)
    validate_cross_sensor(cross_sensor)
    date_str = parse_date_from_filename(tif_path)
    doy = datetime.fromisoformat(date_str).timetuple().tm_yday
    bands = read_geotiff_bands(tif_path)

    if lst_band == "auto":
        thermal = [name for name in ("ST_B6", "ST_B10") if name in bands]
        if len(thermal) != 1:
            raise ValueError("Automatic Landsat bands require exactly one C2 thermal band")
        lst_band, red_band, nir_band = landsat_c2_l2_bands("LE07" if thermal[0] == "ST_B6" else "LC08")
    if lst_band not in bands:
        raise ValueError(f"LST band '{lst_band}' not found in {tif_path}")
    # The two ST_B6 missions share the same optical conversion and QA convention.
    sensor = "LE07" if lst_band == "ST_B6" else "LC08"
    if cross_sensor != "none" and lst_band not in ("ST_B6", "ST_B10"):
        # Without Collection 2 band names the sensor is unknown, and a silent pass would label unconverted values.
        raise ValueError("Landsat cross_sensor conversion requires Collection 2 band names to identify the sensor")
    # Conversion that acts on this scene: Landsat 8 and 9 are never converted and carry no method.
    scene_method = scene_cross_sensor(sensor, cross_sensor)
    has_ndvi = ndvi_band in bands
    if has_ndvi and sensor == "LE07" and cross_sensor != "none":
        raise ValueError("Landsat 5/7 cross_sensor conversion requires red and NIR bands without precomputed NDVI")
    if landsat_qa not in {"required", "pre_masked"}:
        raise ValueError("landsat_qa must be 'required' or 'pre_masked'.")
    valid = np.isfinite(bands[lst_band]) & (bands[lst_band] > 0)
    if landsat_qa == "required":
        missing = {"QA_PIXEL", "QA_RADSAT"} - set(bands)
        if missing:
            raise ValueError(
                f"Missing Landsat QA bands {sorted(missing)} in {tif_path}. "
                "Download QA-bearing inputs or explicitly use landsat_qa='pre_masked' "
                "only for independently screened inputs."
            )
        valid = valid & valid.copy(data=landsat_c2_qa_mask(bands["QA_PIXEL"], bands["QA_RADSAT"], sensor=sensor))
    lst = scale_landsat_st(bands[lst_band]).where(valid)

    gapfilled = None
    has_reflectance = red_band in bands and nir_band in bands
    if not (has_ndvi or has_reflectance):
        raise ValueError(f"NDVI or red/nir bands missing in {tif_path}")
    if gapfill_product:
        from pysweb.ssebop.preprocessing import read_verified_product
        gapfilled = read_verified_product(gapfill_product, tif_path)
        product_method = gapfilled.attrs.get("cross_sensor", "none")
        if product_method != scene_method:
            raise ValueError(f"Gap-fill product cross_sensor={product_method!r}, requested {scene_method!r}")
        xr.align(lst, gapfilled.lst_K, join="exact")
        if lst.rio.crs != gapfilled.rio.crs or not np.allclose(lst.rio.transform(), gapfilled.rio.transform(), rtol=0, atol=1e-8):
            raise ValueError('L7 preprocessed grid differs from raw source')
        lst = gapfilled.lst_K
    if lst_limits is not None:
        low, high = lst_limits
        lst = lst.where((lst >= low) & (lst <= high))
        valid = np.isfinite(lst)

    if gapfilled is not None:
        red, nir = gapfilled.red_reflectance, gapfilled.nir_reflectance
        ndvi = (nir-red)/(nir+red).where(np.abs(nir+red) > 1e-8)
        if lst_limits is not None:
            ndvi = ndvi.where(valid)
        valid = np.isfinite(lst) & np.isfinite(red) & np.isfinite(nir)
    else:
        if not has_ndvi:
            valid = valid & (bands[red_band] > 0) & (bands[nir_band] > 0)
        if has_reflectance:
            red, nir = convert_landsat_reflectance(scale_landsat_sr(bands[red_band]).where(valid),
                scale_landsat_sr(bands[nir_band]).where(valid), sensor, cross_sensor)
        if has_ndvi:
            ndvi = bands[ndvi_band].where(valid)
        else:
            ndvi = ((nir - red) / (nir + red).where(np.abs(nir + red) > 1e-8)).where(valid)
    ndvi = ndvi.where((ndvi >= -1) & (ndvi <= 1))
    lst = lst.where(np.isfinite(ndvi))

    if apply_water_mask and water_mask is not None:
        water_mask = align_to_grid(water_mask, lst, resampling="nearest")
        lst = lst.where(water_mask == 0)
        ndvi = ndvi.where(water_mask == 0)

    if meteorology_context is not None:
        from pysweb.ssebop.scene_protocol import calendar_day_dt
        with rioxarray.open_rasterio(meteorology_context['dem'], masked=True) as source:
            dem_scene = align_to_grid(source.squeeze('band', drop=True), lst, resampling='bilinear').load()
        latitude, _ = build_lat_lon(lst)
        dt = calendar_day_dt(meteorology_context['fields'], dem_scene, latitude, date_str,
            start=meteorology_context['start'], end=meteorology_context['end'],
            temperature_units=meteorology_context.get('temperature_units', 'celsius'))
    else:
        dt = reproject_match(dt_clim.sel(dayofyear=doy), lst, resampling="bilinear")
    if tcold_config is None:
        tcold_config = LocalFanoConfig()
    fano = None
    if tcold_method == 'worldcover_fano':
        if isinstance(landcover, (str, Path)):
            landcover = load_worldcover_landcover(landcover, template=lst)
        fano = worldcover_fano(lst, ndvi, dt, landcover, config=tcold_config)
        tcold = fano.tcold_K
    else:
        tcold = tcold_fano_simple_xr(lst, ndvi, dt, config=tcold_config)
    etf = et_fraction_xr(lst, tcold, dt).rename("etf")
    from pysweb.io.provenance import atomic_netcdf
    fields = {"lst_K": lst, "tcold_K": tcold, "dt_K": dt,
              "ndvi_observed": ndvi, "etf_observed": etf,
              "scene_valid": np.isfinite(etf).astype('uint8')}
    if fano is not None:
        fields.update({name: value for name, value in fano.data_vars.items() if name != 'tcold_K'})
    for name in ("QA_PIXEL", "QA_RADSAT"):
        if name in bands:
            fields[name] = bands[name]
    if gapfilled is not None:
        for name in gapfilled.data_vars:
            if name != 'lst_K':
                fields[name] = gapfilled[name]
    elif has_reflectance:
        fields["red_reflectance"] = red
        fields["nir_reflectance"] = nir
    if 'original_support' not in fields:
        fields['original_support'] = (valid & np.isfinite(etf)).astype('uint8')
    else:
        fields['original_support'] = (fields['original_support'].astype(bool) & np.isfinite(etf)).astype('uint8')
    padding_gate = None
    if padding_protocol:
        if output_template is None:
            raise ValueError('Padding screening requires the actual preparation template')
        from pysweb.ssebop.scene_protocol import screened_fraction
        accepted, diagnostics, padding_gate = screened_fraction(lst,ndvi,dt,output_template,tcold_config,padding_protocol,
            landcover=landcover, tcold_method=tcold_method)
        fields['etf_observed'] = accepted
        fields.update(diagnostics)
    if output_template is not None:
        flags = {'QA_PIXEL','QA_RADSAT','scan_gap_candidate','worldcover_class','fano_reference_eligible'}
        fields = {name:align_to_grid(field,output_template,resampling='nearest' if name in flags or name.endswith(
            ('_provenance','_method','_window','_common_count')) else 'bilinear') for name,field in fields.items()}
        etf = fields['etf_observed']
        ndvi = fields['ndvi_observed']
        lst = fields['lst_K']
        fields['scene_valid'] = np.isfinite(etf).astype('uint8')
        fields['original_support'] = ((fields['original_support'] >= 1-1e-6) & np.isfinite(etf)).astype('uint8')
    for name, field in fields.items():
        fields[name] = field.drop_vars([coord for coord in ('band','dayofyear')
                                       if coord in field.coords and coord not in field.dims])
        if fields[name].dtype.kind in 'bui':
            # Comparisons inherit raster NaN nodata metadata; integer flags do
            # not. Zero is meaningful, so do not replace NaN with a zero fill.
            fields[name].attrs.pop('_FillValue', None)
            fields[name].encoding.pop('_FillValue', None)
    auxiliary = xr.Dataset(fields)
    auxiliary.attrs.update(source_scene=str(Path(tif_path).resolve()),
                           source_crs=str(lst.rio.crs), source_transform=list(lst.rio.transform())[:6])
    if lst_limits is not None:
        auxiliary.attrs["lst_limits_K"] = list(lst_limits)
    if scene_method != "none":
        # The attribute is written only where a conversion acted, so that default products stay as before.
        auxiliary.attrs["cross_sensor"] = scene_method
    auxiliary.attrs.update(tcold_method=tcold_method,
                           tcold_algorithm=FANO_VERSION if fano is not None else 'legacy-local-fano')
    if fano is not None:
        auxiliary.attrs.update(fano.attrs)
        if padding_protocol:
            # The retained temperature uses the primary window, so a scalar
            # computed on the full download would misdescribe its fallback.
            auxiliary.attrs.pop('tcold_scene_fallback_K', None)
    if padding_gate is not None:
        import json
        auxiliary.attrs['padding_gate_json'] = json.dumps(padding_gate)
    auxiliary = auxiliary.rio.write_crs(lst.rio.crs).rio.write_transform(lst.rio.transform())
    atomic_netcdf(auxiliary, Path(etf_dir)/f"auxiliary_{date_str}.nc")
    ts = np.datetime64(date_str, "ns")
    etf = etf.assign_coords(time=ts).expand_dims("time")
    ndvi_out = ndvi.rename("ndvi").assign_coords(time=ts).expand_dims("time")

    for coord in ("dayofyear", "band"):
        if coord in etf.coords and coord not in etf.dims:
            etf = etf.drop_vars(coord)
        if coord in ndvi_out.coords and coord not in ndvi_out.dims:
            ndvi_out = ndvi_out.drop_vars(coord)

    out_etf = os.path.join(etf_dir, f"etf_{date_str}.tif")
    etf_single = etf.squeeze("time", drop=True).astype("float32").rio.write_nodata(np.nan, encoded=True)
    etf_single.attrs["long_name"] = "ET fraction"
    etf_single.attrs["landsat_qa"] = landsat_qa
    etf_single.rio.write_crs(lst.rio.crs, inplace=True)
    etf_single.rio.to_raster(out_etf)

    out_ndvi = os.path.join(ndvi_dir, f"ndvi_{date_str}.tif")
    ndvi_single = ndvi_out.squeeze("time", drop=True).astype("float32").rio.write_nodata(np.nan, encoded=True)
    ndvi_single.attrs["long_name"] = "NDVI"
    ndvi_single.attrs["landsat_qa"] = landsat_qa
    ndvi_single.rio.write_crs(lst.rio.crs, inplace=True)
    ndvi_single.rio.to_raster(out_ndvi)

    return ts, out_etf, out_ndvi


def _load_run_config(config_path: Optional[str]) -> dict:
    if not config_path:
        return {}

    import yaml

    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _cfg_value(
    cfg: dict,
    args: dict,
    key: str,
    default = None,
    aliases: Sequence[str] = (),
):
    if cfg:
        for candidate in (key, *aliases):
            if candidate in cfg:
                return cfg[candidate]
    return args.get(key, default)


def reconstruct_scene_series(stack, daily_index, max_gap_days, development_end=None,
                             gapfill=False, gapfill_window_days=None, min_samples=5, workers=1):
    """Reconstruct independent temporal partitions without cross-boundary donors."""
    groups = [daily_index]
    if development_end:
        boundary = pd.Timestamp(development_end)
        groups = [daily_index[daily_index <= boundary], daily_index[daily_index > boundary]]
    pieces = []
    for dates in groups:
        if not len(dates):
            continue
        selected = stack.sel(time=slice(dates[0], dates[-1]))
        daily_time = xr.DataArray(dates.values, coords={"time":dates.values}, dims="time")
        if not selected.sizes['time']:
            piece = xr.full_like(stack.isel(time=0,drop=True),np.nan).expand_dims(time=dates)
        else:
            if gapfill:
                window = gapfill_window_days if gapfill_window_days is not None else max_gap_days
                selected = gapfill_etf_savgol(selected,window,min_samples,workers=workers)
            piece = interpolate_etf_daily(selected,daily_time,max_gap_days)
        pieces.append(piece)
    return xr.concat(pieces,dim='time')


def run_ssebop_workflow(
    date_range: Optional[str] = None,
    landsat_dir: Optional[str] = None,
    met_dir: Optional[str] = None,
    dem: Optional[str] = None,
    output_dir: Optional[str] = None,
    **kwargs,
) -> None:
    config_path = (
        kwargs.pop("config", None)
        or kwargs.pop("config_pos", None)
        or kwargs.pop("config_path", None)
    )
    cfg = _load_run_config(config_path)
    args = {
        "date_range": date_range,
        "landsat_dir": landsat_dir,
        "met_dir": met_dir,
        "dem": dem,
        "output_dir": output_dir,
        **kwargs,
    }

    date_range = _cfg_value(cfg, args, "date_range")
    silo_dir = _cfg_value(cfg, args, "silo_dir")
    met_dir = _cfg_value(cfg, args, "met_dir")
    landsat_dir = _cfg_value(cfg, args, "landsat_dir")
    landsat_pattern = _cfg_value(cfg, args, "landsat_pattern", default="*.tif")
    lst_band = _cfg_value(cfg, args, "lst_band", default="lst")
    ndvi_band = _cfg_value(cfg, args, "ndvi_band", default="ndvi")
    red_band = _cfg_value(cfg, args, "red_band", default="red")
    nir_band = _cfg_value(cfg, args, "nir_band", default="nir")
    reference_et = _cfg_value(cfg, args, "reference_et")
    reference_et_var = _cfg_value(cfg, args, "reference_et_var")
    et_reference_type = _cfg_value(cfg, args, "et_reference_type", default="alfalfa" if reference_et else "grass")
    allow_legacy_mismatch = bool(_cfg_value(cfg, args, "allow_legacy_reference_mismatch", default=False))
    et_short_crop = _cfg_value(cfg, args, "et_short_crop")
    et_short_crop_var = _cfg_value(cfg, args, "et_short_crop_var")
    tmax_path = _cfg_value(cfg, args, "tmax")
    tmax_var = _cfg_value(cfg, args, "tmax_var")
    tmin_path = _cfg_value(cfg, args, "tmin")
    tmin_var = _cfg_value(cfg, args, "tmin_var")
    rs_path = _cfg_value(cfg, args, "rs")
    rs_var = _cfg_value(cfg, args, "rs_var")
    ea_path = _cfg_value(cfg, args, "ea")
    ea_var = _cfg_value(cfg, args, "ea_var")
    dem_path = _cfg_value(cfg, args, "dem")
    landcover_path = _cfg_value(cfg, args, "landcover")
    tcold_method = _cfg_value(cfg, args, "tcold_method", default="worldcover_fano")
    from pysweb.ssebop.fano import validate_method, FANO_VERSION
    validate_method(tcold_method, landcover_path)
    output_dir = _cfg_value(cfg, args, "output_dir")
    max_gap_days = int(_cfg_value(cfg, args, "max_gap_days", default=32))
    apply_water_mask = bool(_cfg_value(cfg, args, "apply_water_mask", default=False))
    landsat_qa = _cfg_value(cfg, args, "landsat_qa", default="required")
    cross_sensor = _cfg_value(cfg, args, "cross_sensor", default="none")
    validate_cross_sensor(cross_sensor)
    if landsat_qa not in {"required", "pre_masked"}:
        raise ValueError("landsat_qa must be 'required' or 'pre_masked'.")
    met_temp_units = _cfg_value(
        cfg,
        args,
        "met_temp_units",
        default="celsius",
        aliases=("silo_temp_units",),
    )
    gapfill_etf = bool(_cfg_value(cfg, args, "gapfill_etf", default=False))
    gapfill_window_days = _cfg_value(cfg, args, "gapfill_window_days")
    gapfill_min_samples = int(_cfg_value(cfg, args, "gapfill_min_samples", default=5))
    tcold_dt_coeff = float(_cfg_value(cfg, args, "tcold_dt_coeff", default=0.125))
    tcold_high_ndvi_threshold = float(
        _cfg_value(cfg, args, "tcold_high_ndvi_threshold", default=0.9)
    )
    tcold_anchor_ndvi_threshold = float(
        _cfg_value(cfg, args, "tcold_anchor_ndvi_threshold", default=0.4)
    )
    tcold_fine_scale_m = float(_cfg_value(cfg, args, "tcold_fine_scale_m", default=240.0))
    tcold_coarse_scale_m = float(_cfg_value(cfg, args, "tcold_coarse_scale_m", default=4800.0))
    tcold_smooth_scale_m = float(_cfg_value(cfg, args, "tcold_smooth_scale_m", default=240.0))
    workers = int(_cfg_value(cfg, args, "workers", default=1))

    tcold_config = LocalFanoConfig(
        dt_coeff=tcold_dt_coeff,
        high_ndvi_threshold=tcold_high_ndvi_threshold,
        anchor_ndvi_threshold=tcold_anchor_ndvi_threshold,
        fine_scale_m=tcold_fine_scale_m,
        coarse_scale_m=tcold_coarse_scale_m,
        smooth_scale_m=tcold_smooth_scale_m,
        smooth_resolution_m=float(_cfg_value(cfg, args, "tcold_smooth_resolution_m", default=90.0)),
        smooth_radius_pixels=int(_cfg_value(cfg, args, "tcold_smooth_radius_pixels", default=5)),
    )

    if workers < 1:
        raise ValueError("workers must be >= 1")

    missing = [
        key
        for key, value in {
            "landsat_dir": landsat_dir,
            "dem": dem_path,
            "output_dir": output_dir,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(f"Missing required inputs: {', '.join(missing)}")

    os.makedirs(output_dir, exist_ok=True)
    etf_dir = os.path.join(output_dir, "etf")
    ndvi_dir = os.path.join(output_dir, "ndvi")
    os.makedirs(etf_dir, exist_ok=True)
    os.makedirs(ndvi_dir, exist_ok=True)

    explicit_scenes = _cfg_value(cfg, args, "scene_files")
    gapfill_products = _cfg_value(cfg, args, "gapfill_products", default={})
    landsat_files = list(explicit_scenes) if explicit_scenes is not None else list_landsat_files(landsat_dir, landsat_pattern)
    landsat_files = filter_landsat_files_by_date(landsat_files, date_range)
    if not landsat_files:
        raise RuntimeError("No Landsat GeoTIFFs found.")
    # Preserve raw scenes, select one deterministic retrieval per date and keep
    # the selection in provenance. Never silently overwrite same-day products.
    all_landsat_files = list(landsat_files)
    def scene_rank(path):
        priority = next((i for i, sensor in enumerate(("LC09", "LC08", "LE07", "LT05")) if sensor in Path(path).name), 4)
        return parse_date_from_filename(path), priority, str(path)
    selected_by_date = {}
    if explicit_scenes is not None and len({parse_date_from_filename(p) for p in landsat_files}) != len(landsat_files):
        raise ValueError('Explicit scene selection must have one scene per date')
    for path in sorted(landsat_files, key=scene_rank):
        selected_by_date.setdefault(parse_date_from_filename(path), path)
    landsat_files = list(selected_by_date.values())

    sample_bands = read_geotiff_bands(landsat_files[0])
    template = next(iter(sample_bands.values()))
    buffer = 2 * float(template.rio.resolution()[0])

    if landcover_path and apply_water_mask:
        landcover = load_worldcover_landcover(landcover_path, template=template)
        landcover = reproject_match_crop_first(landcover, template, resampling="nearest", buffer=buffer)
        _, _, water_mask = worldcover_masks(landcover)
    else:
        water_mask = None

    dem_da = rioxarray.open_rasterio(dem_path, masked=True).squeeze("band", drop=True)
    dem_da = reproject_match_crop_first(dem_da, template, resampling="bilinear", buffer=buffer).load()

    if et_reference_type != "alfalfa" and not allow_legacy_mismatch:
        raise ValueError("Native SSEBop ETf requires alfalfa reference ET. Supply reference_et and et_reference_type='alfalfa'; allow_legacy_reference_mismatch=True is only for reproducing historical outputs.")
    if et_reference_type not in {"alfalfa", "grass"}:
        raise ValueError("et_reference_type must be alfalfa or grass")
    met_paths = {
        "et_short_crop": reference_et or resolve_met_input_paths("et_short_crop", et_short_crop, met_dir, silo_dir, date_range),
        "tmax": resolve_met_input_paths("tmax", tmax_path, met_dir, silo_dir, date_range),
        "tmin": resolve_met_input_paths("tmin", tmin_path, met_dir, silo_dir, date_range),
        "rs": resolve_met_input_paths("rs", rs_path, met_dir, silo_dir, date_range),
        "ea": resolve_met_input_paths("ea", ea_path, met_dir, silo_dir, date_range),
    }
    et_short_crop = met_paths["et_short_crop"]
    tmax_path = met_paths["tmax"]
    tmin_path = met_paths["tmin"]
    rs_path = met_paths["rs"]
    ea_path = met_paths["ea"]

    missing_paths = [key for key, value in met_paths.items() if not value]
    if missing_paths:
        raise ValueError(
            "Missing meteorology paths: "
            + ", ".join(missing_paths)
            + ". Provide explicit NetCDF paths, or use --met-dir with --date-range for ERA5-Land stacks, "
            + "or --silo-dir with --date-range for legacy SILO files."
        )

    tmax = reproject_match_crop_first(
        _slice_to_date_range(open_meteorology_da(tmax_path, tmax_var, default_var="tmax"), date_range),
        template,
        resampling="bilinear",
        buffer=buffer,
    ).load()
    tmin = reproject_match_crop_first(
        _slice_to_date_range(open_meteorology_da(tmin_path, tmin_var, default_var="tmin"), date_range),
        template,
        resampling="bilinear",
        buffer=buffer,
    ).load()
    rs = reproject_match_crop_first(
        _slice_to_date_range(open_meteorology_da(rs_path, rs_var, default_var="rs"), date_range),
        template,
        resampling="bilinear",
        buffer=buffer,
    ).load()
    ea = reproject_match_crop_first(
        _slice_to_date_range(open_meteorology_da(ea_path, ea_var, default_var="ea"), date_range),
        template,
        resampling="bilinear",
        buffer=buffer,
    ).load()

    if met_temp_units == "celsius":
        tmax = tmax + 273.15
        tmin = tmin + 273.15

    lat_deg, _ = build_lat_lon(template)
    dt_daily = compute_dt_daily(tmax, tmin, dem_da, lat_deg, rs_mj_m2_day=rs, ea_kpa=ea).load()
    climatology_start = _cfg_value(cfg, args, "climatology_start")
    climatology_end = _cfg_value(cfg, args, "climatology_end")
    climate = dt_daily.sel(time=slice(climatology_start, climatology_end))
    if not climate.sizes.get('time', 0):
        raise ValueError("No development meteorology is available for the dT climatology")
    dt_clim = build_doy_climatology(climate).load()
    auxiliaries = {"tmax_K": tmax, "tmin_K": tmin, "solar_radiation": rs,
                   "vapour_pressure": ea, "elevation": dem_da, "dt_climatology": dt_clim}
    if water_mask is not None:
        auxiliaries["water_mask"] = water_mask

    del dt_daily
    del tmax
    del tmin
    del rs
    del ea
    del dem_da
    del lat_deg

    eto = reproject_match_crop_first(
        _slice_to_date_range(
            open_meteorology_da(et_short_crop, reference_et_var if reference_et else et_short_crop_var, default_var="et_tall_crop" if reference_et else "et_short_crop"),
            date_range,
        ),
        template,
        resampling="bilinear",
        buffer=buffer,
    ).load()

    scene_outputs: List[Tuple[np.datetime64, str, str]] = []
    template_crs = template.rio.crs
    if workers == 1:
        for tif_path in landsat_files:
            scene_outputs.append(
                process_landsat_scene(
                    tif_path = tif_path,
                    lst_band = lst_band,
                    ndvi_band = ndvi_band,
                    red_band = red_band,
                    nir_band = nir_band,
                    apply_water_mask = apply_water_mask,
                    water_mask = water_mask,
                    dt_clim = dt_clim,
                    tcold_config = tcold_config,
                    tcold_method = tcold_method,
                    landcover = landcover_path,
                    template_crs = template_crs,
                    etf_dir = etf_dir,
                    ndvi_dir = ndvi_dir,
                    landsat_qa = landsat_qa,
                    cross_sensor = cross_sensor,
                    gapfill_product = gapfill_products.get(str(Path(tif_path).resolve())),
                )
            )
    else:
        scene_context: Dict[str, object] = {
            "lst_band": lst_band,
            "ndvi_band": ndvi_band,
            "red_band": red_band,
            "nir_band": nir_band,
            "apply_water_mask": apply_water_mask,
            "water_mask": water_mask,
            "dt_clim": dt_clim,
            "tcold_config": tcold_config,
            "tcold_method": tcold_method,
            "landcover": landcover_path,
            "template_crs": template_crs,
            "etf_dir": etf_dir,
            "ndvi_dir": ndvi_dir,
            "landsat_qa": landsat_qa,
            "cross_sensor": cross_sensor,
            "gapfill_products": gapfill_products,
        }

        global _SCENE_WORKER_CONTEXT
        try:
            scene_workers = min(workers, len(landsat_files))
            scene_chunksize = max(1, len(landsat_files) // (scene_workers * 4))
            with ProcessPoolExecutor(
                max_workers=scene_workers,
                mp_context=_pool_context(),
                initializer=_init_scene_worker_context,
                initargs=(scene_context,),
            ) as executor:
                for output in executor.map(
                    _process_landsat_scene_worker,
                    landsat_files,
                    chunksize=scene_chunksize,
                ):
                    scene_outputs.append(output)
        finally:
            _SCENE_WORKER_CONTEXT = None

    etf_stack = load_output_stack(
        [(ts, etf_path_out) for ts, etf_path_out, _ in scene_outputs],
        "etf",
        reference_grid=template,
    )
    ndvi_stack = load_output_stack(
        [(ts, ndvi_path_out) for ts, _, ndvi_path_out in scene_outputs],
        "ndvi",
        reference_grid=template,
    )
    # Split all temporal smoothing/interpolation at the development boundary.
    # Later observations cannot reconstruct earlier calibration forcing.
    development_end = _cfg_value(cfg, args, "development_end")
    if date_range:
        daily_index = pd.date_range(*parse_date_range(date_range), freq="D")
    else:
        daily_index = pd.date_range(pd.Timestamp(etf_stack.time.min().item()),
                                    pd.Timestamp(etf_stack.time.max().item()), freq="D")
    reconstruction_protocol = _cfg_value(cfg, args, 'reconstruction_protocol')
    reconstruction_flags = None
    if reconstruction_protocol:
        from pysweb.forcing import reconstruct
        original = []
        for ts, _, _ in scene_outputs:
            with xr.open_dataset(Path(etf_dir)/f"auxiliary_{pd.Timestamp(ts):%Y-%m-%d}.nc", decode_coords='all') as ds:
                # Finite interpolation support is required for original-observation provenance.
                original.append(align_to_grid(ds.original_support.astype(float), template,
                    resampling='bilinear').expand_dims(time=[ts]).load())
        scene_data = xr.Dataset(dict(etf=etf_stack, ndvi=ndvi_stack,
                                     original_support=xr.concat(original, 'time').sortby('time')))
        reconstructed = reconstruct(scene_data, daily_index, development_end=development_end,
                                    workers=workers, **reconstruction_protocol)
        etf_daily = reconstructed.etf.rename('etf_interp')
        ndvi_daily = reconstructed.ndvi.rename('ndvi_interp')
        reconstruction_flags = reconstructed.drop_vars(['etf', 'ndvi'])
    else:
        etf_daily = reconstruct_scene_series(etf_stack,daily_index,max_gap_days,development_end,
            gapfill_etf,gapfill_window_days,gapfill_min_samples,workers).rename('etf_interp')
        ndvi_daily = reconstruct_scene_series(ndvi_stack,daily_index,max_gap_days,development_end,
            gapfill_etf,gapfill_window_days,gapfill_min_samples,workers).rename('ndvi_interp')

    suffix = ""
    if date_range:
        start_date, end_date = parse_date_range(date_range)
        suffix = f"_{start_date}_{end_date}"

    from pysweb.io.provenance import atomic_netcdf, input_manifest, save_output_manifest
    source_paths = list(all_landsat_files) + [dem_path] + list(gapfill_products.values())
    if landcover_path:
        source_paths.append(landcover_path)
    for values in met_paths.values():
        source_paths.extend([values] if isinstance(values, (str, Path)) else values)
    def requested(part):
        # An explicit "none" is the same request as an absent key and gives the same fingerprint.
        if not isinstance(part, dict):
            return part
        return {key: value for key, value in part.items() if not (key == "cross_sensor" and value == "none")}
    manifest = input_manifest({"config": requested(cfg), "arguments": requested(args)}, source_paths)
    for stack, stem in ((etf_stack, "etf_stack"), (ndvi_stack, "ndvi_stack")):
        stack_path = os.path.join(output_dir, f"{stem}{suffix}.nc")
        atomic_netcdf(stack, stack_path)
        save_output_manifest(stack_path, manifest)
    del etf_stack
    del ndvi_stack

    eto = eto.sel(time=daily_index.values)
    if allow_legacy_mismatch and et_reference_type != "alfalfa":
        import warnings
        warnings.warn("Reproducing historical alfalfa ETf / grass ETo mismatch; output is a legacy sensitivity", UserWarning)
        et_daily = (etf_daily * eto).rename("ET")
    else:
        et_daily = et_from_fraction(etf_daily, eto, fraction_type="alfalfa", reference_type=et_reference_type).rename("ET")
    et_daily.attrs.update(et_fraction_type="alfalfa", et_reference_type=et_reference_type,
                          reference_type_match=int(et_reference_type == "alfalfa"))
    auxiliaries["reference_et"] = eto
    transpiration_fraction_daily = (1.26 * ndvi_daily - 0.18).clip(0.0, 1.0).rename("f_t")
    transpiration_daily = (et_daily * transpiration_fraction_daily).rename("E_t")
    soil_evaporation_daily = (et_daily - transpiration_daily).rename("E_s")

    transpiration_fraction_daily.attrs.update(
        {
            "long_name": "Transpiration fraction",
            "description": "f_t equals fractional green cover (fc) derived from NDVI",
            "formula": "f_t = clip(1.26 * NDVI - 0.18, 0, 1)",
            "units": "1",
            "source_variable": "ndvi_interp",
        }
    )
    et_daily.attrs.update({"long_name": "Actual evapotranspiration", "units": "mm/day"})
    transpiration_daily.attrs.update({"long_name": "Plant transpiration", "units": "mm/day", "formula": "E_t = f_t * ET_a"})
    soil_evaporation_daily.attrs.update({"long_name": "Soil evaporation", "units": "mm/day", "formula": "E_s = ET_a - E_t"})
    etf_daily.attrs.update({"long_name": "Interpolated SSEBop ET fraction", "units": "1"})
    ndvi_daily.attrs.update({"long_name": "Interpolated NDVI", "units": "1"})

    result = xr.Dataset(
        {
            "ET": et_daily,
            "E_s": soil_evaporation_daily,
            "E_t": transpiration_daily,
            "etf_interp": etf_daily,
            "ndvi_interp": ndvi_daily,
            "f_t": transpiration_fraction_daily,
        }
    )
    result.attrs.update(tcold_method=tcold_method,
                        tcold_algorithm=FANO_VERSION if tcold_method == 'worldcover_fano' else 'legacy-local-fano')
    if cross_sensor != "none":
        result.attrs["cross_sensor"] = cross_sensor
    if reconstruction_flags is not None:
        for name, value in reconstruction_flags.data_vars.items():
            result[name] = value
        result.attrs.update(reconstruction_flags.attrs)
    for name, value in auxiliaries.items():
        result[name] = value.sel(time=result.time) if 'time' in value.dims else value
    scene_records = []
    for ts, _, _ in scene_outputs:
        auxiliary_path = Path(etf_dir)/f"auxiliary_{pd.Timestamp(ts):%Y-%m-%d}.nc"
        if not auxiliary_path.exists():
            raise ValueError(f"Missing SSEBop scene auxiliaries: {auxiliary_path}")
        with xr.open_dataset(auxiliary_path, decode_coords='all') as source:
            fields = {name: align_to_grid(da, template, resampling='nearest' if name in {'QA_PIXEL','QA_RADSAT','scene_valid','original_support','scan_gap_candidate','worldcover_class','fano_reference_eligible'} or name.endswith(('_provenance','_method','_window','_common_count')) else 'bilinear')
                      for name, da in source.data_vars.items()}
            scene_records.append(xr.Dataset(fields).expand_dims(scene_time=[ts]))
    if scene_records:
        scenes = xr.concat(scene_records, dim='scene_time')
        for name, value in scenes.data_vars.items():
            result[name] = value
    result = result.rio.write_crs(template.rio.crs).rio.write_transform(template.rio.transform()).rio.write_coordinate_system()
    result.attrs.update(climatology_start=str(climate.time.values[0]),
                        climatology_end=str(climate.time.values[-1]),
                        selected_scenes='\n'.join(landsat_files),
                        development_end=str(development_end or ''),
                        same_day_selection='explicit configured catalogue selection' if explicit_scenes is not None else 'prefer LC09, LC08, LE07, LT05 then path; all downloads retained')
    from pysweb.components import COMPONENT_SCHEMA
    result.attrs["component_schema"] = COMPONENT_SCHEMA
    result.attrs["landsat_qa"] = landsat_qa
    for name in ("E_s", "E_t"):
        result[name].attrs["description"] = "SEB forcing component before soil-water limitation"
    result.attrs.update({"input_fingerprint": manifest["fingerprint"],
                         "software_code_sha256": manifest["software"]["code_sha256"]})
    result_path = os.path.join(output_dir, f"et_daily_ssebop{suffix}.nc")
    atomic_netcdf(result, result_path)
    save_output_manifest(result_path, manifest)
    return result_path


def run(
    *,
    date_range: Optional[str] = None,
    landsat_dir: Optional[str] = None,
    met_dir: Optional[str] = None,
    dem: Optional[str] = None,
    output_dir: Optional[str] = None,
    **kwargs,
) -> None:
    workflow_kwargs = dict(kwargs)
    if date_range is not None:
        workflow_kwargs["date_range"] = date_range
    if landsat_dir is not None:
        workflow_kwargs["landsat_dir"] = landsat_dir
    if met_dir is not None:
        workflow_kwargs["met_dir"] = met_dir
    if dem is not None:
        workflow_kwargs["dem"] = dem
    if output_dir is not None:
        workflow_kwargs["output_dir"] = output_dir

    entry_input_keys = {
        "config",
        "config_pos",
        "config_path",
        "landsat_dir",
        "met_dir",
        "silo_dir",
        "dem",
        "output_dir",
        "et_short_crop",
        "reference_et",
        "tmax",
        "tmin",
        "rs",
        "ea",
    }
    meaningful_inputs = {
        key: value
        for key, value in workflow_kwargs.items()
        if key in entry_input_keys and value not in (None, "")
    }
    if not meaningful_inputs:
        raise ValueError("Missing required inputs for SSEBop run")

    run_ssebop_workflow(**workflow_kwargs)
