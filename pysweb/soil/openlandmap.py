#!/usr/bin/env python3
"""
Script: openlandmap.py
Objective: Implement the OpenLandMap soil backend behind the package-level soil dispatcher.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-06
Inputs: Soil backend arguments, target grid metadata, and a reprojection callback.
Outputs: SoilOutputs dataclass instances with OpenLandMap-derived hydraulic property arrays.
Usage: import pysweb.soil.openlandmap
Dependencies: earthengine-api, numpy, rasterio, requests, rioxarray, xarray; pysweb; authenticated Earth Engine project
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Dict, Tuple

import ee
from pysweb.io.native_grid import native_projection, export_parameters, verify_native_grid
import numpy as np
import requests
import rioxarray
import xarray as xr
from rasterio.enums import Resampling

from pysweb.soil.api import SoilOutputs

OPENLANDMAP_LAYER_SPECS = [
    ("b0", 50.0),
    ("b10", 150.0),
    ("b30", 300.0),
    ("b60", 600.0),
    ("b100", 1000.0),
]
OPENLANDMAP_EXPORT_SCALE_M = 250.0
OPENLANDMAP_DATASETS = {
    "clay": "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02",
    "sand": "OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02",
    "soc": "OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02",
}
OPENLANDMAP_SOC_SCALE = 5.0
OPENLANDMAP_MISSING_SOC_G_PER_KG = 5.0
# Earth Engine writes integer GeoTIFFs with nodata 0 and fills masked pixels
# with 255, so a raw uint8 download loses true zeros and keeps masked cells as
# values. Predictors are therefore cast to float and unmasked to an explicit
# sentinel before download; the sentinel alone marks a missing value.
OPENLANDMAP_NODATA_SENTINEL = -9999.0
OPENLANDMAP_ENCODING = "float32-explicit-sentinel-v2"
OPENLANDMAP_VALID_RANGES = {"clay": (0.0, 100.0), "sand": (0.0, 100.0), "soc": (0.0, 254.0)}


def _build_layer_bottoms_mm() -> np.ndarray:
    return np.array([bottom_mm for _, bottom_mm in OPENLANDMAP_LAYER_SPECS], dtype=float)


def _initialize_ee(gee_project: str) -> None:
    try:
        ee.Initialize(project=gee_project)
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize Earth Engine with project '{gee_project}'.") from exc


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


def _open_downloaded_raster(raw_bytes: bytes, name: str, masked: bool = True) -> xr.DataArray:
    with tempfile.TemporaryDirectory(prefix=f"{name}_") as temp_dir:
        temp_path = Path(temp_dir) / f"{name}.tif"
        temp_path.write_bytes(raw_bytes)
        try:
            return rioxarray.open_rasterio(temp_path, masked=masked).load()
        except Exception:
            if not zipfile.is_zipfile(temp_path):
                raise
            with zipfile.ZipFile(temp_path) as archive:
                tif_members = [member for member in archive.namelist() if member.lower().endswith(".tif")]
                if not tif_members:
                    raise RuntimeError(f"Earth Engine download for '{name}' did not contain a GeoTIFF.")
                extracted_path = Path(temp_dir) / Path(tif_members[0]).name
                extracted_path.write_bytes(archive.read(tif_members[0]))
            return rioxarray.open_rasterio(extracted_path, masked=masked).load()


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
    with requests.get(url, timeout=300) as response:
        response.raise_for_status()
        # Ignore the GeoTIFF nodata tag; the explicit sentinel marks missing cells.
        da = _open_downloaded_raster(response.content, name, masked=False)
    da = _apply_nodata_sentinel(da)
    if "band" in da.dims:
        da = da.assign_coords(band=np.array(band_names, dtype=object))
    from types import SimpleNamespace
    verify_native_grid(SimpleNamespace(crs=da.rio.crs, transform=da.rio.transform(),
        height=da.sizes['y'], width=da.sizes['x']), projection)
    da.name = name
    import json
    da.attrs["native_projection"] = json.dumps(projection, sort_keys=True)
    return da


def _apply_nodata_sentinel(da: xr.DataArray) -> xr.DataArray:
    """Return float32 values with only the explicit sentinel set to missing."""
    values = np.asarray(da.values, dtype=np.float32)
    values = np.where(values == np.float32(OPENLANDMAP_NODATA_SENTINEL), np.nan, values)
    out = da.copy(data=values)
    for key in ("_FillValue", "missing_value"):
        out.attrs.pop(key, None)
        out.encoding.pop(key, None)
    out.rio.write_nodata(np.nan, encoded=False, inplace=True)
    return out


def _check_predictor_range(key: str, da: xr.DataArray) -> None:
    low, high = OPENLANDMAP_VALID_RANGES[key]
    values = np.asarray(da.values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size and (finite.min() < low or finite.max() > high):
        raise ValueError(
            f"OpenLandMap {key} values outside [{low}, {high}] "
            f"(found {finite.min()} to {finite.max()}); check the no-data encoding."
        )


def _select_openlandmap_bands(image_id: str) -> ee.Image:
    image = ee.Image(image_id).select([band_name for band_name, _ in OPENLANDMAP_LAYER_SPECS])
    # sameFootprint=False also marks pixels outside the asset footprint, so no
    # masked pixel can reach the GeoTIFF without the sentinel.
    return image.toFloat().unmask(OPENLANDMAP_NODATA_SENTINEL, False)


def is_current_predictor_cache(path: str | Path, key: str | None = None) -> bool:
    """True for a native predictor cache written with the current no-data encoding.

    Caches written before the explicit sentinel (uint8, nodata 0, masked cells
    stored as 255) lack the encoding attribute and must never be read as soil.
    """
    try:
        with xr.open_dataset(path, decode_coords="all") as dataset:
            names = [key] if key else [name for name in OPENLANDMAP_DATASETS if name in dataset]
            if len(names) != 1 or names[0] not in dataset:
                return False
            attrs = dataset[names[0]].attrs
            return (attrs.get("openlandmap_encoding") == OPENLANDMAP_ENCODING
                    and attrs.get("source_asset") == OPENLANDMAP_DATASETS[names[0]])
    except (OSError, ValueError):
        return False


def current_predictor_caches(directory: str | Path, key: str) -> list:
    """Return (native cell count, path) for each current-encoding cache of one predictor."""
    caches = []
    for path in sorted(Path(directory).glob(key + "_*.nc")):
        if not is_current_predictor_cache(path, key):
            continue
        with xr.open_dataset(path, decode_coords="all") as dataset:
            caches.append((dataset[key].sizes["y"] * dataset[key].sizes["x"], path))
    return caches


def _load_openlandmap_predictors(
    extent: Tuple[float, float, float, float],
    gee_project: str,
    cache_dir: str | Path | None = None,
) -> Dict[str, xr.DataArray]:
    import json
    import hashlib
    from pysweb.io.provenance import atomic_netcdf, input_manifest, save_output_manifest, sha256
    # The encoding is part of the key: caches written with the uint8 nodata
    # convention (before v2) are never reused.
    cache_key = hashlib.sha256(json.dumps({'extent': extent, 'assets': OPENLANDMAP_DATASETS,
        'encoding': OPENLANDMAP_ENCODING}, sort_keys=True).encode()).hexdigest()[:16]
    cache = Path(cache_dir) if cache_dir else None
    predictors = {}
    if cache:
        for key in OPENLANDMAP_DATASETS:
            path = cache / f'{key}_{cache_key}.nc'
            if path.exists():
                with xr.open_dataset(path, decode_coords='all') as dataset:
                    predictors[key] = dataset[key].load()
        # A narrower native footprint can reuse a completed larger download.
        # Match the immutable asset and verify native alignment before taking
        # an exact pixel subset; never resample a raw predictor cache.
        from pysweb.io.grids import subset_template
        from types import SimpleNamespace
        for key,image_id in OPENLANDMAP_DATASETS.items():
            if key in predictors:
                continue
            for candidate in sorted(cache.glob(f'{key}_*.nc')):
                with xr.open_dataset(candidate,decode_coords='all') as dataset:
                    if key not in dataset:
                        continue
                    field = dataset[key]
                    if (field.attrs.get('source_asset') != image_id or 'native_projection' not in field.attrs
                            or field.attrs.get('openlandmap_encoding') != OPENLANDMAP_ENCODING):
                        continue
                    projection = json.loads(field.attrs['native_projection'])
                    try:
                        verify_native_grid(SimpleNamespace(crs=field.rio.crs,transform=field.rio.transform(),
                            height=field.sizes['y'],width=field.sizes['x']),projection)
                        subset = subset_template(field,extent).load()
                    except ValueError:
                        continue
                subset.attrs.update(cache_parent=str(candidate.resolve()),cache_parent_sha256=sha256(candidate),
                    cache_operation='Exact native pixel subset of a covering asset cache')
                path = cache/f'{key}_{cache_key}.nc'
                atomic_netcdf(subset.rename(key).to_dataset(),path)
                save_output_manifest(path,input_manifest(dict(extent=extent,asset=image_id,
                    operation='exact native cache subset'),[candidate]))
                predictors[key] = subset
                break
        if len(predictors) == len(OPENLANDMAP_DATASETS):
            return predictors
    _initialize_ee(gee_project)
    for key, image_id in OPENLANDMAP_DATASETS.items():
        if key in predictors:
            continue
        image = _select_openlandmap_bands(image_id)
        predictors[key] = _download_ee_multiband_image(
            image,
            extent,
            f"openlandmap_{key}",
            OPENLANDMAP_EXPORT_SCALE_M,
        )
        _check_predictor_range(key, predictors[key])
        predictors[key].attrs['source_asset'] = image_id
        predictors[key].attrs['openlandmap_encoding'] = OPENLANDMAP_ENCODING
        predictors[key].attrs['missing_value_rule'] = (
            f'Earth Engine mask unmasked to {OPENLANDMAP_NODATA_SENTINEL} before download, stored as NaN; zeros are values')
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            path = cache/f'{key}_{cache_key}.nc'
            atomic_netcdf(predictors[key].rename(key).to_dataset(),path)
            save_output_manifest(path,input_manifest(dict(extent=extent,asset=image_id,
                native_projection=json.loads(predictors[key].attrs['native_projection'])),[]))
    return predictors


def _resolve_missing_soc_g_per_kg(args: argparse.Namespace) -> float:
    value = getattr(args, "openlandmap_missing_soc_g_per_kg", OPENLANDMAP_MISSING_SOC_G_PER_KG)
    if value is None:
        value = OPENLANDMAP_MISSING_SOC_G_PER_KG
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("openlandmap_missing_soc_g_per_kg must be a finite non-negative value.")
    return value


def process_soil_properties_from_openlandmap(
    args: argparse.Namespace,
    grid,
    soil_predictors: Dict[str, xr.DataArray],
    *,
    reproject_to_template: Callable[[xr.DataArray, object, Resampling], xr.DataArray],
) -> Dict[str, xr.DataArray]:
    required = {"clay", "sand", "soc"}
    missing = required.difference(soil_predictors)
    if missing:
        raise KeyError(f"Missing OpenLandMap predictors: {', '.join(sorted(missing))}")

    clay_da = reproject_to_template(soil_predictors["clay"], grid, resampling=Resampling.bilinear)
    sand_da = reproject_to_template(soil_predictors["sand"], grid, resampling=Resampling.bilinear)
    soc_da = reproject_to_template(soil_predictors["soc"], grid, resampling=Resampling.bilinear)
    missing_soc_g_per_kg = _resolve_missing_soc_g_per_kg(args)
    maximum_om = getattr(args, 'openlandmap_maximum_om_percent', None)
    if maximum_om is not None and (not np.isfinite(maximum_om) or maximum_om <= 0):
        raise ValueError('Organic-matter applicability limit must be finite and positive')

    porosity_layers = []
    wilting_layers = []
    awc_layers = []
    b_layers = []
    ksat_layers = []
    layer_depth_mm = []

    for idx, (_, bottom_mm) in enumerate(OPENLANDMAP_LAYER_SPECS):
        clay = np.asarray(clay_da.isel(band=idx).values, dtype=float) * 0.01
        sand = np.asarray(sand_da.isel(band=idx).values, dtype=float) * 0.01
        soc = np.asarray(soc_da.isel(band=idx).values, dtype=float)
        # Deep OpenLandMap SOC bands are sometimes masked where texture is valid. Avoid
        # invalidating texture-driven hydraulic estimates; use a low default SOC instead.
        soc_g_per_kg = np.where(
            np.isfinite(soc),
            np.maximum(soc, 0.0) * OPENLANDMAP_SOC_SCALE,
            missing_soc_g_per_kg,
        )
        # Saxton & Rawls (2006), Tables 1 and 3: texture inputs are
        # fractions, but OM is mass percent. 10 g/kg equals 1 percent.
        # Using /1000 here underestimated the OM term by a factor of 100.
        om = 1.72 * soc_g_per_kg / 10.0
        if maximum_om is not None:
            om = np.where(om <= maximum_om, om, np.nan)

        theta_33t = (
            -0.251 * sand
            + 0.195 * clay
            + 0.011 * om
            + 0.006 * sand * om
            - 0.027 * clay * om
            + 0.452 * sand * clay
            + 0.299
        )
        theta_33 = theta_33t + (1.283 * theta_33t ** 2 - 0.374 * theta_33t - 0.015)

        theta_s_33t = (
            0.278 * sand
            + 0.034 * clay
            + 0.022 * om
            - 0.018 * sand * om
            - 0.027 * clay * om
            - 0.584 * sand * clay
            + 0.078
        )
        theta_s_33 = theta_s_33t + (0.636 * theta_s_33t - 0.107)

        theta_1500t = (
            -0.024 * sand
            + 0.487 * clay
            + 0.006 * om
            + 0.005 * sand * om
            - 0.013 * clay * om
            + 0.068 * sand * clay
            + 0.031
        )
        theta_1500 = theta_1500t + (0.14 * theta_1500t - 0.02)

        theta_s = theta_33 + theta_s_33 - 0.097 * sand + 0.043
        with np.errstate(divide="ignore", invalid="ignore"):
            b_coeff = (np.log(1500.0) - np.log(33.0)) / (np.log(theta_33) - np.log(theta_1500))
            lambda_coeff = 1.0 / b_coeff
            ksat = 1930.0 * np.power(theta_s - theta_33, 3.0 - lambda_coeff)

        porosity_layers.append(theta_s)
        wilting_layers.append(theta_1500)
        awc_layers.append(np.clip(theta_33 - theta_1500, a_min=0.0, a_max=None))
        b_layers.append(b_coeff)
        ksat_layers.append(ksat * 24.0)
        layer_depth_mm.append(bottom_mm)

    layer_depth_mm_arr = np.asarray(layer_depth_mm, dtype=float)
    layer_ids = np.arange(1, layer_depth_mm_arr.size + 1, dtype=int)

    def _to_da(values: np.ndarray, name: str, attrs: Dict[str, str]) -> xr.DataArray:
        return xr.DataArray(
            np.stack(values, axis=0).astype(args.dtype, copy=False),
            dims=("layer", grid.lat_dim, grid.lon_dim),
            coords={
                "layer": layer_ids,
                "layer_depth": ("layer", layer_depth_mm_arr),
                grid.lat_dim: grid.latitudes,
                grid.lon_dim: grid.longitudes,
            },
            name=name,
            attrs={
                **attrs,
                "layer_bottoms_mm": layer_depth_mm_arr.tolist(),
                "soil_source": "OpenLandMap via Google Earth Engine",
                "openlandmap_missing_soc_g_per_kg": missing_soc_g_per_kg,
                "pedotransfer_method": "Saxton and Rawls 2006, doi:10.2136/sssaj2005.0117",
                "pedotransfer_organic_matter_units": "mass percent",
                "pedotransfer_organic_matter_conversion": "1.72 * SOC_g_per_kg / 10",
                "maximum_organic_matter_percent": maximum_om if maximum_om is not None else 'not configured',
            },
        )

    return {
        "porosity": _to_da(porosity_layers, "porosity", {"long_name": "Soil porosity", "units": "m3 m-3"}),
        "wilting_point": _to_da(
            wilting_layers,
            "wilting_point",
            {"long_name": "Wilting point volumetric water content", "units": "m3 m-3"},
        ),
        "available_water_capacity": _to_da(
            awc_layers,
            "available_water_capacity",
            {"long_name": "Available water capacity", "units": "m3 m-3"},
        ),
        "b_coefficient": _to_da(
            b_layers,
            "b_coefficient",
            {"long_name": "Campbell b coefficient", "units": "dimensionless"},
        ),
        "conductivity_sat": _to_da(
            ksat_layers,
            "conductivity_sat",
            {"long_name": "Saturated hydraulic conductivity", "units": "mm day-1"},
        ),
    }


def load_soil_properties(*, args, grid, reproject_to_template, **kwargs) -> SoilOutputs:
    from rasterio.warp import transform_bounds
    # Cover whole target cells, including coarse cells crossing the AOI edge.
    extent = transform_bounds(grid.crs, 'EPSG:4326', *grid.template.rio.bounds(), densify_pts=21)
    # Native soil pixels around this footprint support interpolation at edges.
    extent = (extent[0]-0.01, extent[1]-0.01, extent[2]+0.01, extent[3]+0.01)
    cache_dir = getattr(args, 'native_cache_dir', None)
    soil_predictors = _load_openlandmap_predictors(extent, args.gee_project, cache_dir=cache_dir)

    soil_arrays = process_soil_properties_from_openlandmap(
        args,
        grid,
        soil_predictors,
        reproject_to_template=reproject_to_template,
    )
    return SoilOutputs(arrays=soil_arrays, layer_bottoms_mm=_build_layer_bottoms_mm())
