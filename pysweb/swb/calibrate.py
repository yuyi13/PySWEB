#!/usr/bin/env python3
"""
Script: calibrate.py
Objective: Calibrate domain SWB parameters against reference surface soil moisture.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2027-01-01
Inputs: Forcing and soil NetCDFs, reference SSM, calibration dates, bounds and random seed.
Outputs: A CSV of converged parameters and fit diagnostics, with a provenance manifest.
Usage: pysweb swb-calibrate --help
Dependencies: numpy, pandas, scipy, xarray; pysweb
"""
from __future__ import annotations

import argparse
import csv
import inspect
import sys
import types
from pathlib import Path
import os
import tempfile
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from pysweb.components import (
    ComponentArgumentParser, ComponentArgument, normalise_component_arguments,
    component_variable, resolve_prepared_component_path,
)

from pysweb.swb.solver import soil_water_balance_1d
from pysweb.swb.formulation import (DEFAULT_DIFF_FACTOR, DEFAULT_ROOT_BETA, PARAMETER_NAMES, TAU_DAYS, settings_identity,
    reference_properties, load_calibration, reject_legacy, supply_timescale, supply_timescale_option)
from pysweb.swb.core import ensure_matching_grid, infer_layer_bottoms
from pysweb.contracts import geographic_weights, layer_bottoms
from pysweb.io.provenance import input_manifest, atomic_json, save_output_manifest

SOIL_FILE_STEMS = {
    "porosity": "soil_porosity.nc",
    "wilting_point": "soil_wilting_point.nc",
    "available_water_capacity": "soil_available_water_capacity.nc",
    "b_coefficient": "soil_b_coefficient.nc",
    "conductivity_sat": "soil_conductivity_sat.nc",
}

DEFAULT_LAYER_BOTTOMS_MM: Sequence[float] = (50.0, 150.0, 300.0, 600.0, 1000.0)


def _load_single_variable(path: Path, var: Optional[str] = None, *, component: Optional[str] = None) -> xr.DataArray:
    with xr.open_dataset(path, decode_coords="all") as ds:
        if component is not None:
            var = component_variable(ds, component, var)
        if var is not None:
            if var not in ds:
                raise KeyError(f"Variable '{var}' not found in {path}")
            da = ds[var]
        else:
            data_vars = [name for name in ds.data_vars if name != "spatial_ref"]
            if not data_vars:
                raise ValueError(f"No data variables found in {path}")
            da = ds[data_vars[0]]
        return da.load()


def _resolve_soil_paths(soil_dir: Path) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    for key, filename in SOIL_FILE_STEMS.items():
        candidate = soil_dir / filename
        if not candidate.exists():
            raise FileNotFoundError(f"Soil input not found for '{key}': {candidate}")
        paths[key] = candidate
    return paths


def _load_soil_arrays(soil_dir: Path) -> Dict[str, xr.DataArray]:
    paths = _resolve_soil_paths(soil_dir)
    arrays: Dict[str, xr.DataArray] = {}
    for key, path in paths.items():
        arrays[key] = _load_single_variable(path)
    return arrays


def _build_layer_thickness(layer_bottoms_mm: Sequence[float]) -> np.ndarray:
    layer_bottoms = np.asarray(layer_bottoms_mm, dtype=float)
    thickness = np.empty_like(layer_bottoms)
    thickness[0] = layer_bottoms[0]
    if layer_bottoms.size > 1:
        thickness[1:] = np.diff(layer_bottoms)
    return thickness


def _surface_layer_index(layer_depths: Sequence[float], surface_depth: float) -> int:
    for idx, depth in enumerate(layer_depths):
        if depth >= surface_depth:
            return idx
    return len(layer_depths) - 1


def _soil_valid_mask(soil_arrays: Dict[str, xr.DataArray]) -> np.ndarray:
    mask = None
    for da in soil_arrays.values():
        valid = np.isfinite(da.values).all(axis=0)
        mask = valid if mask is None else (mask & valid)
    if mask is None:
        raise ValueError("No soil arrays available for validation.")
    return mask


def _extract_props_from_arrays(
    soil_arrays: Dict[str, np.ndarray],
    layer_bottoms_mm: Sequence[float],
    lat_idx: int,
    lon_idx: int,
    root_beta: float,
    ndvi_value: float,
    drainage_slope: float,
    drainage_upper_limit: float,
    drainage_lower_limit: float,
    use_ndvi_root_depth: bool,
) -> Dict[str, np.ndarray]:
    layer_bottoms = np.asarray(layer_bottoms_mm, dtype=float)
    thickness = _build_layer_thickness(layer_bottoms)
    props = {
        "layer_depth": layer_bottoms,
        "layer_thickness": thickness,
        "porosity": soil_arrays["porosity"][:, lat_idx, lon_idx].astype(float, copy=False),
        "wilting_point": soil_arrays["wilting_point"][:, lat_idx, lon_idx].astype(float, copy=False),
        "available_water_capacity": soil_arrays["available_water_capacity"][:, lat_idx, lon_idx].astype(float, copy=False),
        "b_coefficient": soil_arrays["b_coefficient"][:, lat_idx, lon_idx].astype(float, copy=False),
        "conductivity_sat": soil_arrays["conductivity_sat"][:, lat_idx, lon_idx].astype(float, copy=False),
        "root_beta": float(root_beta),
        "drainage_slope": float(drainage_slope),
        "drainage_upper_limit": float(drainage_upper_limit),
        "drainage_lower_limit": float(drainage_lower_limit),
        "use_ndvi_root_depth": bool(use_ndvi_root_depth),
    }
    if bool(use_ndvi_root_depth) and np.isfinite(ndvi_value):
        props["ndvi"] = float(ndvi_value)
    return props


def _parse_dates(args: argparse.Namespace) -> Tuple[pd.Timestamp, pd.Timestamp]:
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


def _missing_date_preview(missing_dates: pd.DatetimeIndex) -> str:
    preview = ", ".join(timestamp.strftime("%Y-%m-%d") for timestamp in missing_dates[:10])
    if len(missing_dates) > 10:
        preview = f"{preview}, ..."
    return preview


def _select_daily_timesteps(
    da: xr.DataArray,
    expected_dates: Sequence[pd.Timestamp],
    label: str,
    *,
    empty_message: Optional[str] = None,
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
    if not selected_days:
        if empty_message is not None:
            raise ValueError(empty_message)
        raise ValueError(f"{label} data missing requested calibration days: {_missing_date_preview(expected_index)}")

    missing_dates = expected_index.difference(pd.DatetimeIndex(selected_days))
    if not missing_dates.empty:
        raise ValueError(f"{label} data missing requested calibration days: {_missing_date_preview(missing_dates)}")

    selected_index = pd.DatetimeIndex(selected_days)
    positions = [positions_by_day[day] for day in selected_index]
    selected = da.isel(time = positions)
    return selected.assign_coords(time = selected_index)


def _prepare_observation_context(effective_precip_vals, et_vals, transpiration_vals,
                                 reference_vals, soil_valid, cell_weights=None, spinup_days=0,
                                 solver_backend="reference", objective="domain_mean"):
    """Cache parameter-independent observation support once for shared workers."""
    complete_forcing = np.all(np.isfinite(effective_precip_vals) & np.isfinite(et_vals) & np.isfinite(transpiration_vals), axis=0)
    obs_mask = np.isfinite(reference_vals) & soil_valid[None, :, :] & complete_forcing[None, :, :]
    obs_mask[:spinup_days] = False
    weights = np.ones(soil_valid.shape) if cell_weights is None else np.array(cell_weights, dtype=float, copy=True)
    if weights.shape != soil_valid.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Cell weights must be finite, non-negative and match the calibration grid.")
    obs_mask &= weights[None, :, :] > 0
    obs_sum = np.where(obs_mask, reference_vals * weights[None, :, :], 0.0).sum(axis=(1, 2))
    obs_count = np.where(obs_mask, weights[None, :, :], 0.0).sum(axis=(1, 2))
    obs_mean = np.full_like(obs_sum, np.nan, dtype=float)
    valid_obs = obs_count > 0
    obs_mean[valid_obs] = obs_sum[valid_obs] / obs_count[valid_obs]

    if solver_backend not in {"reference", "numba"}:
        raise ValueError("solver_backend must be reference or numba")
    for array in (obs_mask, weights, obs_sum, obs_count, obs_mean):
        array.setflags(write=False)
    if objective not in {"cell", "domain_mean"}:
        raise ValueError("objective must be cell or domain_mean")
    return dict(obs_mask=obs_mask, weights=weights, obs_sum=obs_sum,
                obs_count=obs_count, obs_mean=obs_mean, solver_backend=solver_backend,
                objective=objective)


def _compute_rmse(
    params: Sequence[float],
    effective_precip_vals: np.ndarray,
    et_vals: np.ndarray,
    transpiration_vals: np.ndarray,
    reference_vals: np.ndarray,
    time_index: pd.DatetimeIndex,
    soil_values: Dict[str, np.ndarray],
    soil_valid: np.ndarray,
    ndvi_mean_vals: Optional[np.ndarray],
    layer_bottoms_mm: Sequence[float],
    surface_layer_idx: int,
    drainage_slope: float,
    drainage_upper_limit: float,
    drainage_lower_limit: float,
    use_ndvi_root_depth: bool,
    cell_weights=None,
    state_timing="start",
    spinup_days=0,
    observation_context=None,
) -> Tuple[float, int]:
    if len(params) != 2:
        raise ValueError("Revised SWB requires exactly two fitted parameters")
    diff_factor, root_beta = params
    model_col = f"layer_{surface_layer_idx + 1}"

    if observation_context is None:
        observation_context = _prepare_observation_context(
            effective_precip_vals, et_vals, transpiration_vals, reference_vals,
            soil_valid, cell_weights, spinup_days)
    obs_mask = observation_context["obs_mask"]
    weights = observation_context["weights"]
    obs_sum = observation_context["obs_sum"]
    obs_count = observation_context["obs_count"]
    obs_mean = observation_context["obs_mean"]
    solver = soil_water_balance_1d
    if observation_context["solver_backend"] == "numba":
        from pysweb.swb.accelerated import soil_water_balance_1d as solver

    sim_sum = np.zeros_like(obs_sum, dtype=float)
    sim_count = np.zeros_like(obs_count, dtype=float)
    weighted_squared_error = 0.0
    total_weight = 0.0

    n_lat, n_lon = soil_valid.shape
    for lat_idx in range(n_lat):
        for lon_idx in range(n_lon):
            if not soil_valid[lat_idx, lon_idx]:
                continue

            if not np.any(obs_mask[:, lat_idx, lon_idx]):
                continue

            ndvi_value = np.nan
            if ndvi_mean_vals is not None:
                ndvi_value = float(ndvi_mean_vals[lat_idx, lon_idx])

            soil_props = _extract_props_from_arrays(
                soil_values,
                layer_bottoms_mm,
                lat_idx,
                lon_idx,
                root_beta,
                ndvi_value,
                drainage_slope,
                drainage_upper_limit,
                drainage_lower_limit,
                use_ndvi_root_depth,
            )

            soil_props.update(observation_context.get("fixed_properties", {}))
            try:
                simulated = solver(
                    effective_precip_vals[:, lat_idx, lon_idx],
                    et_vals[:, lat_idx, lon_idx],
                    soil_props,
                    time_index,
                    time_step=1.0,
                    initial_soil_moisture=None,
                    diff_factor=diff_factor,
                    transpiration_data=transpiration_vals[:, lat_idx, lon_idx],
                    state_timing=state_timing,
                    **({"spinup": observation_context["spinup"]}
                       if "spinup" in observation_context else {}),
                )
            except (ValueError, FloatingPointError, ArithmeticError):
                # Penalise this candidate instead of changing its calibration population.
                return float("inf"), 0

            if model_col not in simulated.columns:
                return float("inf"), 0

            sim_vals = simulated[model_col].values
            valid_time = obs_mask[:, lat_idx, lon_idx]
            if not np.all(np.isfinite(sim_vals[valid_time])):
                return float("inf"), 0
            sim_sum[valid_time] += sim_vals[valid_time] * weights[lat_idx, lon_idx]
            sim_count[valid_time] += weights[lat_idx, lon_idx]
            if observation_context.get("objective", "domain_mean") == "cell":
                residual = sim_vals[valid_time] - reference_vals[valid_time, lat_idx, lon_idx]
                weight = weights[lat_idx, lon_idx]
                weighted_squared_error += float(np.dot(residual, residual))*weight
                total_weight += int(valid_time.sum())*weight

    if observation_context.get("objective", "domain_mean") == "cell":
        if total_weight <= 0:
            return float("inf"), 0
        return float(np.sqrt(weighted_squared_error/total_weight)), int(obs_mask.sum())

    valid_time = (obs_count > 0) & (sim_count > 0)
    if not np.any(valid_time):
        return float("inf"), 0

    sim_mean = np.full_like(sim_sum, np.nan, dtype=float)
    sim_mean[valid_time] = sim_sum[valid_time] / sim_count[valid_time]

    diff = sim_mean[valid_time] - obs_mean[valid_time]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return rmse, int(obs_mask[valid_time].sum())


def _objective_function(
    params: Sequence[float],
    effective_precip_vals: np.ndarray,
    et_vals: np.ndarray,
    transpiration_vals: np.ndarray,
    reference_vals: np.ndarray,
    time_index: pd.DatetimeIndex,
    soil_values: Dict[str, np.ndarray],
    soil_valid: np.ndarray,
    ndvi_mean_vals: Optional[np.ndarray],
    layer_bottoms_mm: Sequence[float],
    surface_layer_idx: int,
    drainage_slope: float,
    drainage_upper_limit: float,
    drainage_lower_limit: float,
    use_ndvi_root_depth: bool,
    cell_weights=None,
    state_timing="start",
    spinup_days=0,
    observation_context=None,
) -> float:
    rmse, _ = _compute_rmse(
        params,
        effective_precip_vals,
        et_vals,
        transpiration_vals,
        reference_vals,
        time_index,
        soil_values,
        soil_valid,
        ndvi_mean_vals,
        layer_bottoms_mm,
        surface_layer_idx,
        drainage_slope,
        drainage_upper_limit,
        drainage_lower_limit,
        use_ndvi_root_depth,
        cell_weights,
        state_timing,
        spinup_days,
        observation_context,
    )
    return rmse


def build_parser() -> argparse.ArgumentParser:
    parser = ComponentArgumentParser(description="Domain-wide calibration using reference SSM.")
    parser.add_argument("--effective-precip", required=True, help="NetCDF file with effective precipitation (mm day-1).")
    parser.add_argument(
        "--effective-precip-var",
        default="effective_precipitation",
        help="Variable name for effective precipitation.",
    )
    parser.add_argument("--et", required=True, help="NetCDF file with evapotranspiration (mm day-1).")
    parser.add_argument("--et-var", default="et", help="Variable name for evapotranspiration.")
    parser.add_argument("--transpiration", "--t", action=ComponentArgument, required=True, help="NetCDF file with transpiration (mm day-1).")
    parser.add_argument("--transpiration-var", "--t-var", action=ComponentArgument, default="E_t", help="Variable name for transpiration.")
    parser.add_argument("--ndvi", help="Optional NetCDF file with NDVI on model grid.")
    parser.add_argument("--ndvi-reference-end", help="Last day used for the optional fixed NDVI root-depth cap.")
    parser.add_argument("--ndvi-var", default="ndvi", help="Variable name for NDVI.")
    parser.add_argument(
        "--use-ndvi-root-depth",
        action="store_true",
        help=(
            "Enable NDVI-constrained root depth capping. Disabled by default, so "
            "Jackson beta uptake spans all layers unless max_root_depth is set."
        ),
    )
    parser.add_argument("--soil-dir", required=True, help="Directory containing soil NetCDFs.")
    parser.add_argument("--reference-ssm", required=True, help="NetCDF file with reference SSM on model grid.")
    parser.add_argument("--reference-var", default="reference_ssm", help="Variable name for reference SSM.")
    parser.add_argument("--start-date", type=str, help="Calibration start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, help="Calibration end date (YYYY-MM-DD).")
    parser.add_argument("--date-range", nargs=2, metavar=("START", "END"), help="Shortcut for start/end date.")
    parser.add_argument("--lat-dim", default="lat", help="Latitude dimension name.")
    parser.add_argument("--lon-dim", default="lon", help="Longitude dimension name.")
    parser.add_argument(
        "--sm-res",
        type=float,
        default=None,
        help="Optional coarser resolution in degrees; defaults to the input grid.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible differential evolution.")
    parser.add_argument("--objective", choices=("cell", "domain_mean"), default="cell",
                        help="Area-weighted cell-day RMSE (default), or legacy RMSE of daily domain means.")
    parser.add_argument("--state-timing", choices=("start", "end"), default="start", help="Model state convention matched to reference observations.")
    parser.add_argument("--spinup-days", type=int, default=0, help="Initial simulated days excluded from the objective.")
    parser.add_argument("--spinup-source-years", nargs="+", type=int, help="Complete initial years repeated before scoring.")
    parser.add_argument("--spinup-repeats", type=int, default=1, help="Total passes including the retained source block.")
    parser.add_argument("--allow-unconverged", action="store_true", help="Explicitly retain a non-converged candidate with its status recorded.")
    parser.add_argument("--max-iter", type=int, default=30, help="Maximum iterations for optimization.")
    parser.add_argument("--surface-depth", type=float, default=50.0, help="Depth of surface observation (mm).")
    parser.add_argument("--reference-file", help="Reference record (JSON) with the dry factor: a frozen versioned GSSM reference, or the record of the aridity rule that `pysweb dry-bound` writes; shared by default and calibrated runs.")
    parser.add_argument("--max-root-depth", type=float, default=1000., help="Fixed maximum root depth in mm.")
    parser.add_argument("--root-beta", type=float, default=DEFAULT_ROOT_BETA, help="Initial root_beta value for optimizer seeding.")
    parser.add_argument("--drainage-slope", type=float, default=0.5, help="Drainage slope parameter.")
    parser.add_argument("--supply-tau-days", type=supply_timescale_option, default=int(TAU_DAYS),
                        help="Time scale of the supply limits on evaporation and root uptake, in whole days (1 or more); held fixed in the fit.")
    parser.add_argument("--drainage-upper-limit", type=float, default=25.0, help="Upper limit for drainage (mm day-1).")
    parser.add_argument("--drainage-lower-limit", type=float, default=0.0, help="Lower limit for drainage (mm day-1).")
    parser.add_argument("--solver-backend", choices=["reference", "numba"], default="reference")
    parser.add_argument("--shared-workers", action="store_true", help="Share immutable objective inputs using local fork workers.")
    parser.add_argument("--no-polish", action="store_true", help="Save converged DE result for separately allocated serial polishing.")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes for differential evolution objective evaluation.")
    parser.add_argument(
        "--diff-bounds",
        nargs=2,
        type=float,
        default=(10, 1e4),
        help="Bounds for diff_factor (mm).",
    )
    parser.add_argument(
        "--beta-bounds",
        nargs=2,
        type=float,
        default=(0.90, 0.995),
        help="Bounds for root_beta.",
    )
    parser.add_argument(
        "--layer-bottoms-mm",
        nargs="+",
        type=float,
        help="Layer bottoms in mm (defaults to 50 150 300 600 1000).",
    )
    parser.add_argument("--output", required=True, help="CSV output path for calibrated parameters.")
    return parser


def _coarsen_to_target(
    da: xr.DataArray,
    lat_dim: str,
    lon_dim: str,
    target_res: float,
) -> xr.DataArray:
    lat_vals = da.coords[lat_dim].values
    lon_vals = da.coords[lon_dim].values
    if lat_vals.size < 2 or lon_vals.size < 2:
        return da

    lat_res = float(np.nanmean(np.abs(np.diff(lat_vals))))
    lon_res = float(np.nanmean(np.abs(np.diff(lon_vals))))
    if lat_res == 0 or lon_res == 0:
        return da

    lat_factor = max(1, int(round(target_res / lat_res)))
    lon_factor = max(1, int(round(target_res / lon_res)))
    if not np.isclose(lat_res * lat_factor, target_res, rtol=1e-3, atol=1e-6):
        raise ValueError(
            f"Target resolution {target_res} does not align with latitude spacing {lat_res}."
        )
    if not np.isclose(lon_res * lon_factor, target_res, rtol=1e-3, atol=1e-6):
        raise ValueError(
            f"Target resolution {target_res} does not align with longitude spacing {lon_res}."
        )

    if lat_factor == 1 and lon_factor == 1:
        return da

    if da.sizes[lat_dim] % lat_factor or da.sizes[lon_dim] % lon_factor:
        raise ValueError("Coarsening would discard edge cells; use the native grid or an exactly divisible grid.")
    return da.coarsen({lat_dim: lat_factor, lon_dim: lon_factor}, boundary="exact").mean(skipna=False)


def _namespace_from_kwargs(kwargs: Dict[str, object]) -> argparse.Namespace:
    kwargs = normalise_component_arguments(kwargs)
    parser = build_parser()
    namespace = argparse.Namespace()
    valid_names = set()

    required_args = []
    for action in parser._actions:
        if action.dest == "help":
            continue
        valid_names.add(action.dest)
        if action.default is not argparse.SUPPRESS:
            setattr(namespace, action.dest, action.default)
        if action.required:
            required_args.append(action.dest)

    unknown = sorted(set(kwargs).difference(valid_names))
    if unknown:
        raise TypeError(f"Unexpected calibrate_domain arguments: {', '.join(unknown)}")

    for key, value in kwargs.items():
        setattr(namespace, key, value)

    missing = [
        key for key in required_args
        if not hasattr(namespace, key) or getattr(namespace, key) in (None, "")
    ]
    if missing:
        raise ValueError(f"Missing required calibration inputs: {', '.join(sorted(missing))}")

    return namespace


def _get_differential_evolution():
    try:
        from scipy.optimize import differential_evolution
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scipy is required for SWB calibration. Install scipy to run pysweb.swb.calibrate."
        ) from exc
    return differential_evolution


def calibrate_domain(*, benchmark_output=None, polish_file=None, **kwargs):
    """Fit, benchmark, or serially polish the same validated calibration inputs.

    ``benchmark_output`` writes measured throughput without saving fitted
    parameters. ``polish_file`` requires a converged DE file with identical
    input/software identity; failed polishing retains that accepted DE vector.
    """
    reject_legacy(kwargs)
    args = _namespace_from_kwargs(kwargs)
    args.supply_tau_days = supply_timescale(args.supply_tau_days)
    fixed_settings = {k: getattr(args, k) for k in ("max_root_depth", "drainage_slope", "drainage_upper_limit", "drainage_lower_limit",
                                                    "supply_tau_days")}
    formulation = settings_identity(args.reference_file, **fixed_settings)
    for key, value in formulation.items():
        setattr(args, key, value)
    if args.workers < 1:
        raise ValueError("workers must be >= 1")

    differential_evolution = _get_differential_evolution()
    if args.shared_workers:
        from pysweb.swb.calibration_runtime import shared_differential_evolution
        differential_evolution = shared_differential_evolution
    start, end = _parse_dates(args)

    print("Loading forcing data...", flush=True)
    effective_precip = _load_single_variable(Path(args.effective_precip), args.effective_precip_var)
    et = _load_single_variable(Path(args.et), args.et_var)
    args.transpiration = resolve_prepared_component_path(args.transpiration)
    transpiration = _load_single_variable(Path(args.transpiration), args.transpiration_var, component="E_t")
    args.transpiration_var = transpiration.name or args.transpiration_var
    reference_ssm = _load_single_variable(Path(args.reference_ssm), args.reference_var)
    ndvi = None
    if args.use_ndvi_root_depth and args.ndvi:
        ndvi = _load_single_variable(Path(args.ndvi), args.ndvi_var)

    if "time" not in effective_precip.coords:
        raise ValueError("Effective precipitation data must include a 'time' coordinate.")
    if "time" not in et.coords:
        raise ValueError("ET data must include a 'time' coordinate.")
    if "time" not in transpiration.coords:
        raise ValueError("Transpiration data must include a 'time' coordinate.")
    if "time" not in reference_ssm.coords:
        raise ValueError("Reference SSM data must include a 'time' coordinate.")
    if ndvi is not None and "time" not in ndvi.coords:
        raise ValueError("NDVI data must include a 'time' coordinate.")

    expected_dates = pd.date_range(start = start, end = end, freq = "D")
    if args.spinup_days < 0 or args.spinup_days >= len(expected_dates):
        raise ValueError("spinup_days must leave at least one calibration day.")
    effective_precip = _select_daily_timesteps(
        effective_precip,
        expected_dates,
        "Effective precipitation",
        empty_message = "No effective precipitation timesteps overlap requested calibration date range.",
    )
    et = _select_daily_timesteps(et, expected_dates, "ET")
    transpiration = _select_daily_timesteps(transpiration, expected_dates, "Transpiration")
    reference_ssm = _select_daily_timesteps(reference_ssm, expected_dates, "Reference SSM")
    if ndvi is not None:
        ndvi = _select_daily_timesteps(ndvi, expected_dates, "NDVI")

    lat_dim = args.lat_dim
    lon_dim = args.lon_dim
    time_index = pd.to_datetime(effective_precip.coords["time"].values).normalize()

    if time_index.size != effective_precip.sizes["time"]:
        raise ValueError("Time coordinate length mismatch in effective precipitation data.")
    if effective_precip.sizes.get("time") != et.sizes.get("time"):
        raise ValueError("Effective precipitation and ET time dimensions do not align.")
    if effective_precip.sizes.get("time") != transpiration.sizes.get("time"):
        raise ValueError("Effective precipitation and transpiration time dimensions do not align.")
    if effective_precip.sizes.get("time") != reference_ssm.sizes.get("time"):
        raise ValueError("Reference SSM and forcing time dimensions do not align.")

    effective_precip = effective_precip.transpose("time", lat_dim, lon_dim)
    et = et.transpose("time", lat_dim, lon_dim)
    transpiration = transpiration.transpose("time", lat_dim, lon_dim)
    reference_ssm = reference_ssm.transpose("time", lat_dim, lon_dim)
    if ndvi is not None:
        ndvi = ndvi.transpose("time", lat_dim, lon_dim)

    if args.sm_res:
        effective_precip = _coarsen_to_target(effective_precip, lat_dim, lon_dim, args.sm_res)
        et = _coarsen_to_target(et, lat_dim, lon_dim, args.sm_res)
        transpiration = _coarsen_to_target(transpiration, lat_dim, lon_dim, args.sm_res)
        reference_ssm = _coarsen_to_target(reference_ssm, lat_dim, lon_dim, args.sm_res)
        if ndvi is not None:
            ndvi = _coarsen_to_target(ndvi, lat_dim, lon_dim, args.sm_res)
            effective_precip, et, transpiration, reference_ssm, ndvi = xr.align(
                effective_precip,
                et,
                transpiration,
                reference_ssm,
                ndvi,
                join="exact",
            )
        else:
            effective_precip, et, transpiration, reference_ssm = xr.align(
                effective_precip,
                et,
                transpiration,
                reference_ssm,
                join="exact",
            )

    soil_dir = Path(args.soil_dir).expanduser().resolve()
    print("Loading soil inputs...", flush=True)
    soil_arrays = _load_soil_arrays(soil_dir)
    if args.sm_res:
        soil_arrays = {
            key: _coarsen_to_target(da.transpose("layer", lat_dim, lon_dim), lat_dim, lon_dim, args.sm_res)
            for key, da in soil_arrays.items()
        }

    forcing = {"et":et,"transpiration":transpiration,"reference_ssm":reference_ssm}
    if ndvi is not None:
        forcing["ndvi"] = ndvi
    ensure_matching_grid(effective_precip, forcing, lat_dim, lon_dim)
    ensure_matching_grid(effective_precip, soil_arrays, lat_dim, lon_dim)
    soil_arrays = {key:da.transpose("layer",lat_dim,lon_dim) for key,da in soil_arrays.items()}
    layer_bottoms_mm = layer_bottoms(infer_layer_bottoms(soil_arrays, args.layer_bottoms_mm)).tolist()
    if any(da.sizes["layer"] != len(layer_bottoms_mm) for da in soil_arrays.values()):
        raise ValueError("Soil layer counts and depth metadata disagree.")
    cell_weights = geographic_weights(effective_precip, lat_dim, lon_dim).values
    surface_layer_idx = _surface_layer_index(layer_bottoms_mm, args.surface_depth)

    soil_values = {key: da.values for key, da in soil_arrays.items()}
    soil_valid = _soil_valid_mask(soil_arrays)
    effective_precip_vals = effective_precip.values.astype(float, copy=False)
    et_vals = et.values.astype(float, copy=False)
    transpiration_vals = transpiration.values.astype(float, copy=False)
    reference_vals = reference_ssm.values.astype(float, copy=False)
    ndvi_mean_vals: Optional[np.ndarray] = None
    if ndvi is not None:
        root_ndvi = ndvi.sel(time=slice(None,args.ndvi_reference_end)) if args.ndvi_reference_end else ndvi
        if not root_ndvi.sizes['time']:
            raise ValueError('NDVI root-depth reference period has no observations')
        ndvi_vals = root_ndvi.values.astype(float, copy=False)
        valid_counts = np.sum(np.isfinite(ndvi_vals), axis=0)
        ndvi_sums = np.nansum(ndvi_vals, axis=0)
        ndvi_mean_vals = np.full(valid_counts.shape, np.nan, dtype=float)
        np.divide(ndvi_sums, valid_counts, out=ndvi_mean_vals, where=valid_counts > 0)

    n_time, n_lat, n_lon = effective_precip_vals.shape
    print("Calibration setup:", flush=True)
    print(
        f"  effective_precip: {Path(args.effective_precip).expanduser().resolve()} "
        f"(var={args.effective_precip_var})",
        flush=True,
    )
    print(f"  et: {Path(args.et).expanduser().resolve()} (var={args.et_var})", flush=True)
    print(f"  transpiration: {Path(args.transpiration).expanduser().resolve()} (var={args.transpiration_var})", flush=True)
    if args.use_ndvi_root_depth and args.ndvi:
        print(
            f"  ndvi: {Path(args.ndvi).expanduser().resolve()} (var={args.ndvi_var}; "
            "used for root-depth capping)",
            flush=True,
        )
    elif args.use_ndvi_root_depth:
        print(
            "  ndvi: not provided (NDVI root-depth capping requested but unavailable; "
            "running without NDVI cap)",
            flush=True,
        )
    elif args.ndvi:
        print(
            f"  ndvi: {Path(args.ndvi).expanduser().resolve()} (var={args.ndvi_var}; "
            "ignored because --use-ndvi-root-depth is not set)",
            flush=True,
        )
    else:
        print("  ndvi root-depth capping: disabled (default)", flush=True)
    print(
        f"  reference_ssm: {Path(args.reference_ssm).expanduser().resolve()} "
        f"(var={args.reference_var})",
        flush=True,
    )
    print(f"  soil_dir: {soil_dir}", flush=True)
    print(
        f"  time range: {start.strftime('%Y-%m-%d')} -> {end.strftime('%Y-%m-%d')} "
        f"({n_time} steps)",
        flush=True,
    )
    print(f"  dims: time={n_time}, {lat_dim}={n_lat}, {lon_dim}={n_lon}", flush=True)
    if args.sm_res:
        print(f"  target resolution: {args.sm_res} deg", flush=True)
    print(f"  layer bottoms (mm): {list(layer_bottoms_mm)}", flush=True)
    print(
        f"  surface depth (mm): {args.surface_depth} -> surface layer index={surface_layer_idx}",
        flush=True,
    )
    print(
        "  bounds: "
        f"diff_factor={tuple(args.diff_bounds)}, "
        f"root_beta={tuple(args.beta_bounds)}",
        flush=True,
    )
    print(
        "  optimizer: scipy.optimize.differential_evolution "
        f"(maxiter={args.max_iter}, popsize=10, tol=1e-3, strategy=best1bin)",
        flush=True,
    )

    bounds = [
        tuple(args.diff_bounds),
        tuple(args.beta_bounds),
    ]
    de_x0 = np.array([DEFAULT_DIFF_FACTOR, float(args.root_beta)], dtype=float)
    for idx, (low, high) in enumerate(bounds):
        x0_i = float(np.clip(de_x0[idx], low, high))
        if np.isfinite(low) and np.isfinite(high) and high > low:
            if x0_i <= low:
                x0_i = float(np.nextafter(low, high))
            elif x0_i >= high:
                x0_i = float(np.nextafter(high, low))
        de_x0[idx] = x0_i

    de_popsize = 10
    de_population_size = de_popsize * len(bounds)
    de_workers = max(1, min(args.workers, de_population_size))
    print(
        f"  optimizer workers (processes): requested={args.workers}, "
        f"effective={de_workers}, population={de_population_size}",
        flush=True,
    )
    print(f"  objective: area-weighted {args.objective} RMSE", flush=True)
    print(
        f"  optimizer seed x0: diff_factor={de_x0[0]:.17g}, "
        f"root_beta={de_x0[1]:.17g}",
        flush=True,
    )

    de_extra = {}
    if "x0" in inspect.signature(differential_evolution).parameters:
        de_extra["x0"] = de_x0

    observation_context = _prepare_observation_context(
        effective_precip_vals, et_vals, transpiration_vals, reference_vals,
        soil_valid, cell_weights, args.spinup_days, args.solver_backend, args.objective)
    # The supply timescale is held fixed while the two coefficients are fitted.
    observation_context["fixed_properties"] = {**reference_properties(args.reference_file), "max_root_depth": args.max_root_depth,
                                               "supply_tau_days": float(args.supply_tau_days)}
    if args.spinup_source_years is not None:
        from pysweb.swb.spinup import source_block
        spinup = dict(enabled=True, source_years=args.spinup_source_years, repeats=args.spinup_repeats)
        count, _ = source_block(time_index, spinup)
        if args.spinup_days < count:
            raise ValueError("Calibration must exclude the entire retained spin-up source block")
        observation_context["spinup"] = spinup
    elif args.spinup_repeats != 1:
        raise ValueError("spinup_repeats requires spinup_source_years")
    if args.reference_file:
        from pysweb.swb.references import check_frozen_support
        from pysweb.swb.formulation import load_reference
        # A record derived from GSSM1km fixes the cells of the fit; a record of the aridity rule fixes none.
        check_frozen_support(load_reference(args.reference_file), effective_precip.isel(time=0, drop=True),
                             observation_context["obs_mask"].any(axis=0))
    objective_arguments = (
            effective_precip_vals,
            et_vals,
            transpiration_vals,
            reference_vals,
            time_index,
            soil_values,
            soil_valid,
            ndvi_mean_vals,
            layer_bottoms_mm,
            surface_layer_idx,
            args.drainage_slope,
            args.drainage_upper_limit,
            args.drainage_lower_limit,
            args.use_ndvi_root_depth,
            cell_weights,
            args.state_timing,
            args.spinup_days,
            observation_context,
        )
    paths = [args.effective_precip,args.et,args.transpiration,args.reference_ssm]
    paths += [str(soil_dir / name) for name in SOIL_FILE_STEMS.values()]
    if args.reference_file:
        paths.append(args.reference_file)
    if args.ndvi:
        paths.append(args.ndvi)
    manifest = input_manifest(vars(args), paths) if benchmark_output is not None or polish_file is not None else None
    if benchmark_output is not None:
        if polish_file is not None:
            raise ValueError('Choose benchmark or polish, not both')
        from pysweb.swb.benchmark import benchmark_objective
        measured = benchmark_objective(objective_arguments[:-1], observation_context,
            bounds, workers=de_workers, parameters=de_x0,
            max_generations=args.max_iter, seed=args.seed or 0)
        atomic_json(benchmark_output, measured)
        save_output_manifest(benchmark_output, manifest)
        return measured
    polish_record = None
    if polish_file is not None:
        import json
        import time
        from scipy.optimize import minimize
        from types import SimpleNamespace
        from pysweb.io.provenance import sha256
        original = json.loads(Path(str(polish_file)+'.manifest.json').read_text())
        if not original['calibration']['converged']:
            raise ValueError('Serial polishing requires converged DE')
        if original['fingerprint'] != manifest['fingerprint'] or original['output']['sha256'] != sha256(polish_file):
            raise ValueError('Serial polishing inputs, settings, software or DE output changed')
        row = pd.read_csv(polish_file, float_precision="round_trip").iloc[0]
        initial = np.array(list(load_calibration(polish_file, args.reference_file, **fixed_settings).values()))
        started = time.perf_counter()
        polished = minimize(_objective_function, initial, args=objective_arguments,
                            method='L-BFGS-B', bounds=bounds)
        accepted = bool(polished.success and np.isfinite(polished.fun) and polished.fun <= row.rmse
            and all(low <= value <= high for value,(low,high) in zip(polished.x,bounds)))
        polish_record = dict(source=str(polish_file), source_sha256=sha256(polish_file),
            success=bool(polished.success), accepted=accepted, message=str(polished.message),
            nfev=int(polished.nfev), seconds=time.perf_counter()-started)
        result = SimpleNamespace(x=polished.x if accepted else initial, success=True,
            message='Converged DE; serial polishing accepted' if accepted else 'Converged DE retained after unsuccessful polishing',
            nit=original['calibration']['nit'], nfev=original['calibration']['nfev'])
    else:
        result = differential_evolution(
            _objective_function,
            bounds,
            args=objective_arguments,
            seed=args.seed,
            maxiter=args.max_iter,
            popsize=de_popsize,
            mutation=(0.5, 1.0),
            recombination=0.7,
            strategy="best1bin",
            tol=1e-3,
            disp=False,
            workers=de_workers,
            updating="deferred" if de_workers > 1 else "immediate",
            polish=not args.no_polish,
            **de_extra,
        )
    converged = bool(getattr(result, "success", False))
    if not converged and not args.allow_unconverged:
        raise ValueError("Calibration did not converge: " + str(getattr(result, "message", "unknown status"))
                         + "; increase max_iter or explicitly set allow_unconverged=True.")
    best_params = result.x
    final_rmse, n_obs = _compute_rmse(
        best_params,
        effective_precip_vals,
        et_vals,
        transpiration_vals,
        reference_vals,
        time_index,
        soil_values,
        soil_valid,
        ndvi_mean_vals,
        layer_bottoms_mm,
        surface_layer_idx,
        args.drainage_slope,
        args.drainage_upper_limit,
        args.drainage_lower_limit,
        args.use_ndvi_root_depth,
        cell_weights,
        args.state_timing,
        args.spinup_days,
        observation_context,
    )
    if n_obs == 0 or not np.isfinite(final_rmse):
        raise ValueError("Calibration produced no valid observations for RMSE computation.")
    if manifest is None:
        manifest = input_manifest(vars(args), paths)

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(dir=output_path.parent, prefix=".calibration-", suffix=".csv")
    with os.fdopen(fd, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*PARAMETER_NAMES, "rmse", "n_obs", *formulation])
        writer.writerow(
            [
                f"{best_params[0]:.17g}",
                f"{best_params[1]:.17g}",
                f"{final_rmse:.17g}",
                str(int(n_obs)),
                *formulation.values(),
            ]
        )

    manifest["formulation"] = formulation
    manifest["calibration"] = {"converged":converged, "message":str(getattr(result,"message","")),
                               "n_observations":n_obs,"rmse":final_rmse,"objective":args.objective,
                               "parameters":dict(zip(PARAMETER_NAMES,best_params.tolist())),
                               "spatial_weighting":"regular geographic cell area", "seed":args.seed,
                               "bounds":dict(zip(PARAMETER_NAMES,bounds)),
                               "bound_hits":{key:bool(np.isclose(value,low,rtol=0,atol=1e-8*(high-low)) or np.isclose(value,high,rtol=0,atol=1e-8*(high-low)))
                                   for key,value,(low,high) in zip(PARAMETER_NAMES,best_params,bounds)},
                               "nit":int(getattr(result,"nit",0)),"nfev":int(getattr(result,"nfev",0))}
    if polish_record is not None:
        manifest['calibration']['serial_polish'] = polish_record
    Path(temporary_name).replace(output_path)
    save_output_manifest(output_path, manifest)
    print(f"Wrote domain calibration CSV: {output_path} (converged={converged})", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    calibrate_domain(**vars(args))


class _CallableCalibrateModule(types.ModuleType):
    def __call__(self, **kwargs):
        return calibrate_domain(**kwargs)


sys.modules[__name__].__class__ = _CallableCalibrateModule


if __name__ == "__main__":
    main()
