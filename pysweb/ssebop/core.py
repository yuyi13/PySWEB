#!/usr/bin/env python3
"""
Script: core.py
Objective: Provide package-native SSEBop physics helpers for dT, ET fraction, Tcold estimation, climatology, and daily ET calculations.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-17
Last updated: 2026-12-28
Inputs: xarray temperature and geospatial arrays plus pandas ET series.
Outputs: SSEBop helper DataArray and Series results.
Usage: import pysweb.ssebop.core
Dependencies: numpy, pandas, rioxarray, xarray
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
import rioxarray  # noqa: F401
import xarray as xr

__all__ = [
    "AU_SSEBOP_SOURCE_CANDIDATES",
    "LocalFanoConfig",
    "SsebopAuConfig",
    "build_doy_climatology",
    "compute_dt_daily",
    "daily_et_from_etf",
    "et_from_fraction",
    "dt_fao56_xr",
    "et_fraction_xr",
    "tcold_fano_local_xr",
    "tcold_fano_simple_xr",
]


AU_SSEBOP_SOURCE_CANDIDATES: dict[str, dict[str, str]] = {
    # Landsat Collection 2 L2 is global and still the primary LST/NDVI source.
    "landsat_c2_l2": {
        "gee": "LANDSAT/LC08/C02/T1_L2, LANDSAT/LC09/C02/T1_L2, LANDSAT/LE07/C02/T1_L2, LANDSAT/LT05/C02/T1_L2",
        "notes": "Global coverage; use C2 L2 SR/ST for LST, NDVI, NDWI, QA_PIXEL.",
    },
    # Reference ET sources: use SILO FAO56 ETo (et_short_crop).
    "et_reference": {
        "local": "BoM SILO FAO56 ETo (et_short_crop) NetCDF",
        "silo_index": "https://s3-ap-southeast-2.amazonaws.com/silo-open-data/Official/annual/index.html",
        "notes": "Native SSEBop ETf is alfalfa-based. Supply matching tall-reference ET, or explicitly convert the fraction before using grass ETo.",
    },
    # dT climatology: computed from daily SILO met (tmax/tmin/rs/ea) + DEM.
    "dt_climatology": {
        "local": "BoM SILO daily met + DEM to build DOY dT climatology",
        "notes": "Compute dT via SSEBop FAO56-based formula; store as DOY climatology for speed.",
    },
    # Land cover masks for FANO: an ESA WorldCover GeoTIFF that the user supplies.
    "landcover": {
        "local": "ESA WorldCover v200 GeoTIFF supplied by the user",
        "notes": "Map to ag/grass/wetland and anomalous (barren/shrub/urban) masks.",
    },
    # Water mask: optional; extract from WorldCover if needed.
    "water_mask": {
        "notes": "Optional; use WorldCover class 80 (permanent water) if needed.",
    },
}


class TcoldConfig(Protocol):
    """Structural config interface for local FANO tuning."""

    dt_coeff: float
    high_ndvi_threshold: float
    anchor_ndvi_threshold: float
    fine_scale_m: float
    coarse_scale_m: float
    smooth_scale_m: float


@dataclass(frozen=True)
class LocalFanoConfig:
    """Runtime configuration for the local multiscale FANO cold-boundary builder."""

    dt_coeff: float = 0.125
    high_ndvi_threshold: float = 0.9
    anchor_ndvi_threshold: float = 0.4
    fine_scale_m: float = 240.0
    coarse_scale_m: float = 4800.0
    smooth_scale_m: float = 240.0
    # WorldCover FANO uses a separate 90 m grid and square radius-five mean.
    # smooth_scale_m is retained solely for legacy retrievals.
    smooth_resolution_m: float = 90.0
    smooth_radius_pixels: int = 5


@dataclass(init=False)
class SsebopAuConfig:
    """Configuration hints for legacy AU SSEBop processing."""

    et_reference_type: str = "alfalfa"
    et_reference_unit: str = "mm/day"
    dt_coeff: float = 0.125
    high_ndvi_threshold: float = 0.9
    anchor_ndvi_threshold: float = 0.4
    fine_scale_m: float = 240.0
    coarse_scale_m: float = 4800.0
    smooth_scale_m: float = 240.0
    etf_clamp_max: float = 1.0
    etf_mask_max: float = 2.0
    worldcover_path: str = AU_SSEBOP_SOURCE_CANDIDATES["landcover"]["local"]

    def __init__(
        self,
        et_reference_type: str = "alfalfa",
        et_reference_unit: str = "mm/day",
        dt_coeff: float = 0.125,
        high_ndvi_threshold: float = 0.9,
        anchor_ndvi_threshold: float = 0.4,
        veg_ndvi_threshold: float | None = None,
        fine_scale_m: float = 240.0,
        coarse_scale_m: float = 4800.0,
        smooth_scale_m: float = 240.0,
        etf_clamp_max: float = 1.0,
        etf_mask_max: float = 2.0,
        worldcover_path: str = AU_SSEBOP_SOURCE_CANDIDATES["landcover"]["local"],
    ) -> None:
        if veg_ndvi_threshold is not None:
            anchor_ndvi_threshold = float(veg_ndvi_threshold)

        self.et_reference_type = et_reference_type
        self.et_reference_unit = et_reference_unit
        self.dt_coeff = dt_coeff
        self.high_ndvi_threshold = high_ndvi_threshold
        self.anchor_ndvi_threshold = anchor_ndvi_threshold
        self.fine_scale_m = fine_scale_m
        self.coarse_scale_m = coarse_scale_m
        self.smooth_scale_m = smooth_scale_m
        self.etf_clamp_max = etf_clamp_max
        self.etf_mask_max = etf_mask_max
        self.worldcover_path = worldcover_path

    @property
    def veg_ndvi_threshold(self) -> float:
        return self.anchor_ndvi_threshold


def _config_value(config: TcoldConfig | None, name: str, default: float) -> float:
    if config is None:
        return default
    return float(getattr(config, name, default))


def _validate_local_fano_raster(data: xr.DataArray, name: str) -> None:
    if data.ndim != 2 or set(data.dims) != {"y", "x"}:
        raise ValueError(f"{name} must be a 2D spatial y/x raster")


def _window_from_scale(data: xr.DataArray, scale_m: float) -> tuple[int, int]:
    if scale_m <= 0:
        raise ValueError("scale_m must be > 0")
    if data.rio.crs is None:
        raise ValueError("Input raster must have a CRS for local FANO window sizing")
    if not data.rio.crs.is_projected:
        raise ValueError("Input raster must use a projected CRS for local FANO window sizing")

    x_res, y_res = data.rio.resolution()
    x_window = max(1, int(round(scale_m / abs(float(x_res)))))
    y_window = max(1, int(round(scale_m / abs(float(y_res)))))
    return y_window, x_window


def _rolling_mean_2d(data: xr.DataArray, y_window: int, x_window: int) -> xr.DataArray:
    return data.rolling(y=y_window, x=x_window, center=True, min_periods=1).mean()


def _coarsen_mean_2d(data: xr.DataArray, y_window: int, x_window: int) -> xr.DataArray:
    # Floating FANO rasters skip NaNs by default, including padded edge cells.
    # Omit the redundant keyword: xarray 2026.9.0 misroutes coarsen kwargs.
    return data.coarsen(y=y_window, x=x_window, boundary="pad").mean()


def _interp_like_2d(source: xr.DataArray, match: xr.DataArray) -> xr.DataArray:
    source_xy = source.sortby("y").sortby("x")
    match_xy = match.sortby("y").sortby("x")
    source_y = np.asarray(source_xy["y"].values, dtype=float)
    source_x = np.asarray(source_xy["x"].values, dtype=float)
    target_y = np.asarray(match_xy["y"].values, dtype=float)
    target_x = np.asarray(match_xy["x"].values, dtype=float)
    source_values = np.asarray(source_xy.values, dtype=float)

    interp_y = np.empty((target_y.size, source_x.size), dtype=float)
    for x_idx in range(source_x.size):
        interp_y[:, x_idx] = np.interp(
            target_y,
            source_y,
            source_values[:, x_idx],
            left=source_values[0, x_idx],
            right=source_values[-1, x_idx],
        )

    interp_xy = np.empty((target_y.size, target_x.size), dtype=float)
    for y_idx in range(target_y.size):
        interp_xy[y_idx, :] = np.interp(
            target_x,
            source_x,
            interp_y[y_idx, :],
            left=interp_y[y_idx, 0],
            right=interp_y[y_idx, -1],
        )

    interp = match_xy.copy(data=interp_xy)
    interp.name = source.name
    interp = interp.reindex(y=match["y"].values, x=match["x"].values)
    return interp.transpose(*match.dims)


def dt_fao56_xr(
    tmax_k: xr.DataArray,
    tmin_k: xr.DataArray,
    elev_m: xr.DataArray,
    doy: xr.DataArray | int,
    lat_deg: xr.DataArray,
    rs_mj_m2_day: xr.DataArray | None = None,
    ea_kpa: xr.DataArray | None = None,
) -> xr.DataArray:
    """Compute dT using the SSEBop FAO56-based formulation (xarray)."""
    if doy is None:
        raise ValueError("doy is required for dT calculation")

    phi = np.deg2rad(lat_deg)
    if isinstance(doy, xr.DataArray):
        doy_arr = doy
    else:
        doy_arr = xr.zeros_like(tmax_k) + float(doy)

    delta = np.sin((2 * np.pi / 365) * doy_arr - 1.39) * 0.409
    ws = np.arccos(-np.tan(phi) * np.tan(delta))
    dr = np.cos((2 * np.pi / 365) * doy_arr) * 0.033 + 1.0
    ra = (
        (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
        * dr
        * ((1367.0 / np.pi) * 0.0820)
    )
    rso = (0.75 + 2e-5 * elev_m) * ra

    if rs_mj_m2_day is None:
        rs = rso
        fcd = 1.0
    else:
        rs = rs_mj_m2_day
        fcd = np.clip(rs / rso, 0.3, 1.0) * 1.35 - 0.35

    rns = rs * (1 - 0.23)

    if ea_kpa is None:
        ea = np.exp((17.27 * (tmin_k - 273.15)) / ((tmin_k - 273.15) + 237.3)) * 0.6108
    else:
        ea = ea_kpa

    rnl = (
        (tmax_k**4 + tmin_k**4)
        * (np.sqrt(ea) * -0.14 + 0.34)
        * (4.901e-9 * 0.5)
        * fcd
    )
    rn = rns - rnl

    pair = 101.3 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
    den = (pair * (3.486 / 1.01)) / ((tmax_k + tmin_k) * 0.5)

    return rn / den * (110.0 / ((1.013 / 1000) * 86400))


def et_fraction_xr(
    lst_k: xr.DataArray,
    tcold_k: xr.DataArray,
    dt_k: xr.DataArray,
    clamp_max: float = 1.0,
    mask_max: float = 2.0,
) -> xr.DataArray:
    """Compute the alfalfa-based SSEBop ET fraction from LST, Tcold and dT."""
    etf = (tcold_k + dt_k - lst_k) / dt_k
    etf = etf.where(etf <= mask_max)
    result = etf.clip(0.0, clamp_max)
    result.attrs["et_fraction_type"] = "alfalfa"
    return result


def _tcold_fano_same_pixel_xr(
    lst_k: xr.DataArray,
    ndvi: xr.DataArray,
    dt_k: xr.DataArray,
    config: TcoldConfig | None = None,
) -> xr.DataArray:
    dt_coeff = _config_value(config, "dt_coeff", 0.125)
    high_ndvi_threshold = _config_value(config, "high_ndvi_threshold", 0.9)
    return lst_k - (dt_coeff * dt_k * (high_ndvi_threshold - ndvi) * 10.0)


def _supports_local_fano(*rasters: xr.DataArray) -> bool:
    for raster in rasters:
        if raster.ndim != 2 or set(raster.dims) != {"y", "x"}:
            return False
        if raster.rio.crs is None or not raster.rio.crs.is_projected:
            return False
    return True


def tcold_fano_simple_xr(
    lst_k: xr.DataArray,
    ndvi: xr.DataArray,
    dt_k: xr.DataArray,
    config: TcoldConfig | None = None,
) -> xr.DataArray:
    """Compatibility wrapper over the multiscale local FANO cold-boundary builder."""
    if not _supports_local_fano(lst_k, ndvi, dt_k):
        return _tcold_fano_same_pixel_xr(lst_k, ndvi, dt_k, config=config)
    return tcold_fano_local_xr(lst_k, ndvi, dt_k, config=config)


def tcold_fano_local_xr(
    lst_k: xr.DataArray,
    ndvi: xr.DataArray,
    dt_k: xr.DataArray,
    config: TcoldConfig | None = None,
) -> xr.DataArray:
    """Build a local multiscale FANO-style cold boundary for full-scene ETf."""
    _validate_local_fano_raster(lst_k, "lst_k")
    _validate_local_fano_raster(ndvi, "ndvi")
    _validate_local_fano_raster(dt_k, "dt_k")

    anchor_ndvi_threshold = _config_value(
        config,
        "anchor_ndvi_threshold",
        _config_value(config, "veg_ndvi_threshold", 0.4),
    )
    fine_scale_m = _config_value(config, "fine_scale_m", 240.0)
    coarse_scale_m = _config_value(config, "coarse_scale_m", 4800.0)
    smooth_scale_m = _config_value(config, "smooth_scale_m", fine_scale_m)

    valid = np.isfinite(lst_k) & np.isfinite(ndvi) & np.isfinite(dt_k)
    tc_fine = _tcold_fano_same_pixel_xr(lst_k, ndvi, dt_k, config=config)

    fine_y, fine_x = _window_from_scale(lst_k, fine_scale_m)
    coarse_y, coarse_x = _window_from_scale(lst_k, coarse_scale_m)
    smooth_y, smooth_x = _window_from_scale(lst_k, smooth_scale_m)

    ndvi_support = _rolling_mean_2d(ndvi.where(valid), fine_y, fine_x)
    anchor_tc = tc_fine.where(valid & (ndvi_support >= anchor_ndvi_threshold))
    tc_coarse = _coarsen_mean_2d(anchor_tc, coarse_y, coarse_x)

    tc_scene = tc_fine.where(valid).mean()
    tc_coarse = tc_coarse.fillna(tc_scene)

    tcold = _interp_like_2d(tc_coarse, lst_k)
    tcold = _rolling_mean_2d(tcold, smooth_y, smooth_x)
    return tcold.where(valid).rename("tcold")


def build_doy_climatology(data: xr.DataArray) -> xr.DataArray:
    """Build a day-of-year climatology from a daily DataArray."""
    if "time" not in data.dims:
        raise ValueError("Input data must have a time dimension")
    return data.groupby("time.dayofyear").mean("time", skipna=True)


def compute_dt_daily(
    tmax_k: xr.DataArray,
    tmin_k: xr.DataArray,
    elev_m: xr.DataArray,
    lat_deg: xr.DataArray,
    rs_mj_m2_day: xr.DataArray | None = None,
    ea_kpa: xr.DataArray | None = None,
) -> xr.DataArray:
    """Compute daily dT for a time series using the time coordinate DOY."""
    if "time" not in tmax_k.dims:
        raise ValueError("tmax_k must have a time dimension")
    doy = tmax_k["time"].dt.dayofyear
    doy = xr.DataArray(doy, coords={"time": tmax_k["time"]}, dims=("time",))
    return dt_fao56_xr(
        tmax_k=tmax_k,
        tmin_k=tmin_k,
        elev_m=elev_m,
        doy=doy,
        lat_deg=lat_deg,
        rs_mj_m2_day=rs_mj_m2_day,
        ea_kpa=ea_kpa,
    )


def et_from_fraction(etf, reference_et, *, fraction_type, reference_type):
    """Multiply only matching reference types; conversion must be explicit.

    Native SSEBop fraction (clamped at 1) is alfalfa based. A grass reference
    requires a separately converted grass fraction, which can exceed one.
    This function preserves missing values and does not rescale or clamp data.
    """
    allowed = {"alfalfa", "grass"}
    if fraction_type not in allowed or reference_type not in allowed:
        raise ValueError("Reference types must be alfalfa or grass")
    if fraction_type != reference_type:
        raise ValueError("ET fraction and reference ET types differ; convert explicitly before multiplication")
    return etf * reference_et


def daily_et_from_etf(
    etf_series: pd.Series,
    et_reference_series: pd.Series,
    max_gap_days: int = 32,
) -> pd.Series:
    """Interpolate ETf to daily and compute ETa (ETf * reference ET)."""
    if etf_series.empty or et_reference_series.empty:
        raise ValueError("etf_series and et_reference_series must be non-empty")

    etf = etf_series.sort_index()
    target_index = et_reference_series.sort_index().index
    etf = etf.reindex(target_index.union(etf.index))
    etf_interp = etf.interpolate(method="time")

    prev_obs = etf_interp.index.to_series().where(etf.notna()).ffill()
    next_obs = etf_interp.index.to_series().where(etf.notna()).bfill()
    gap_days = (next_obs - prev_obs).dt.days
    etf_interp = etf_interp.where(gap_days <= max_gap_days)

    etf_daily = etf_interp.reindex(target_index)
    eta = etf_daily * et_reference_series
    return eta.rename("et_ssebop")
