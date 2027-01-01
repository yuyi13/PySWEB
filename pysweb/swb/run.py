#!/usr/bin/env python3
"""
Script: run.py
Objective: Run serial or parallel gridded SWB simulations using the shared soil-water solver.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-17
Last updated: 2027-01-01
Inputs: Forcing and soil NetCDFs, simulation dates, model settings and optional calibration or parameter files.
Outputs: A NetCDF of soil moisture, final states, water budgets and quality flags, plus a provenance manifest.
Usage: pysweb swb-run --help
Dependencies: numpy, pandas, xarray; pysweb
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import xarray as xr

from pysweb.components import (
    ComponentArgumentParser, ComponentArgument, normalise_component_arguments,
    resolve_prepared_component_path,
)

from pysweb.swb.core import (
    ensure_matching_grid,
    extract_soil_properties_for_cell,
    has_invalid_soil_values,
    infer_layer_bottoms,
    load_forcing,
    load_soil_arrays,
    prepare_soil_property_grids,
)
from pysweb.swb.solver import soil_water_balance_1d
from pysweb.swb.formulation import (DEFAULT_DIFF_FACTOR, DEFAULT_ROOT_BETA, DIFFUSIVITY_SCALE_OPTIONS, EXTRACTION_THRESHOLD_OPTIONS,
    SITE_PARAMETERS, TAU_DAYS, budget_names, settings_identity, reference_properties, load_calibration, load_site_calibration,
    reject_legacy, retention_length, six_values, supply_timescale, supply_timescale_option, validate_column_options)
from pysweb.contracts import daily_data
from pysweb.io.provenance import input_manifest, atomic_netcdf, save_output_manifest, validate_existing_output


_PROCESS_RUN_STATE: Dict[str, object] = {}
# Settings of a run beside its two coefficients; they enter the identity of the run and of a calibration file.
FIXED_SETTINGS = ("max_root_depth", "drainage_slope", "drainage_upper_limit", "drainage_lower_limit", "supply_tau_days")


def build_parser() -> argparse.ArgumentParser:
    parser = ComponentArgumentParser(description="Spatial soil water balance driver.")
    parser.add_argument("--precip", required=True, help="NetCDF file with raw precipitation (mm day-1).")
    parser.add_argument("--precip-var", default="precipitation", help="Variable name for precipitation.")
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
            "Jackson beta uptake spans all layers unless max_root_depth is provided."
        ),
    )
    parser.add_argument("--lat-dim", default="lat", help="Latitude dimension name.")
    parser.add_argument("--lon-dim", default="lon", help="Longitude dimension name.")
    parser.add_argument("--start-date", type=str, help="Optional simulation start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, help="Optional simulation end date (YYYY-MM-DD).")
    parser.add_argument(
        "--date-range",
        nargs=2,
        metavar=("START", "END"),
        help="Shortcut for supplying start and end date.",
    )
    parser.add_argument("--calibration-file", help="CSV of calibrated parameters; its checksum enters run provenance.")
    parser.add_argument("--state-timing", choices=("start", "end"), default="start", help="State timestamp convention; final state is always retained.")
    parser.add_argument("--time-step", type=float, default=1.0, help="Model time step in days.")
    parser.add_argument("--diff-factor", type=float, default=DEFAULT_DIFF_FACTOR, help="Diffusivity scaling factor (mm).")
    parser.add_argument(
        "--param-grid",
        help="NetCDF with spatially varying model parameters (currently diff_factor).",
    )
    parser.add_argument("--param-diff-var", default="diff_factor", help="Variable name for diff_factor grid.")
    parser.add_argument("--output-dir", required=True, help="Directory for consolidated RZSM NetCDF output.")
    parser.add_argument(
        "--output-file",
        help="Optional filename/path for consolidated RZSM NetCDF. Default: SWEB_RZSM_<start>_<end>.nc in output-dir.",
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32", help="Storage dtype for outputs.")
    parser.add_argument("--nan-to-zero", action="store_true", help="Replace NaNs in forcing data with zeros.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip run if output NetCDF already exists.")
    parser.add_argument(
        "--sm-res",
        type=float,
        help="Optional output resolution for RZSM/products (square grid, degrees). Defaults to forcing grid.",
    )

    parser.add_argument("--soil-dir", default=None, help="Directory containing preprocessed soil NetCDFs.")
    parser.add_argument("--soil-porosity", help="Override path to soil_porosity.nc.")
    parser.add_argument("--soil-wilting-point", help="Override path to soil_wilting_point.nc.")
    parser.add_argument("--soil-available-water-capacity", help="Override path to soil_available_water_capacity.nc.")
    parser.add_argument("--soil-b-coefficient", help="Override path to soil_b_coefficient.nc.")
    parser.add_argument("--soil-conductivity-sat", help="Override path to soil_conductivity_sat.nc.")
    parser.add_argument(
        "--layer-bottoms-mm",
        nargs="+",
        type=float,
        help="Depth to layer bottoms in mm (overrides defaults/inferred metadata).",
    )

    parser.add_argument("--reference-file", help="Reference record (JSON) with the dry factor of the run: a frozen GSSM reference, or the record of the aridity rule that `pysweb dry-bound` writes; required to reuse the coefficients calibrated under it.")
    parser.add_argument("--extraction-threshold", choices=EXTRACTION_THRESHOLD_OPTIONS, default="reference",
                        help="Base of the extraction threshold: the dry factor of the reference artifact in the upper layers, or the hydraulic wilting point of every layer.")
    parser.add_argument("--porosity-factor", type=float, default=1., help="Site factor on the porosity of every layer.")
    parser.add_argument("--extraction-threshold-factor", type=float, default=1., help="Site factor on the extraction threshold of every layer.")
    parser.add_argument("--diffusivity-scale", choices=DIFFUSIVITY_SCALE_OPTIONS, default="fixed",
                        help="Diffusivity scale: the scalar diff_factor, or the retention-curve length of each column.")
    parser.add_argument("--site-calibration-file", help="JSON record of a site calibration (storage bounds and diffusivity rule); it sets the three options above and the base of the extraction threshold (the wilting point for a version-1 record). A six-value record (version 3) also sets the root coefficient, the supply timescale, the diffusivity length and the drainage slope, and a call that states another value for what the record sets is refused, also where it states the default.")
    parser.add_argument("--max-root-depth", type=float, default=1000., help="Fixed maximum root depth in mm.")
    parser.add_argument("--root-beta", type=float, default=DEFAULT_ROOT_BETA, help="Root distribution beta parameter.")
    parser.add_argument("--drainage-slope", type=float, default=0.5, help="Drainage slope parameter.")
    parser.add_argument("--supply-tau-days", type=supply_timescale_option, default=int(TAU_DAYS),
                        help="Time scale of the supply limits on evaporation and root uptake, in whole days (1 or more).")
    parser.add_argument("--drainage-upper-limit", type=float, default=25.0, help="Upper limit for drainage (mm day-1).")
    parser.add_argument("--drainage-lower-limit", type=float, default=0.0, help="Lower limit for drainage (mm day-1).")
    parser.add_argument("--solver-backend", choices=["reference", "numba"], default="reference", help="Optional verified accelerator for the standard solver equations.")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes for spatial SWEB simulation.")
    parser.add_argument("--spinup-source-years", nargs="+", type=int, help="Complete initial years repeated before scoring.")
    parser.add_argument("--spinup-repeats", type=int, default=1, help="Total passes including the retained source block.")
    return parser


def _parser_defaults() -> Dict[str, object]:
    parser = build_parser()
    defaults: Dict[str, object] = {}
    for action in parser._actions:
        if action.dest == "help":
            continue
        if action.default is argparse.SUPPRESS:
            continue
        defaults[action.dest] = action.default
    return defaults


def _build_run_args(workflow_kwargs: Dict[str, object]) -> argparse.Namespace:
    workflow_kwargs = normalise_component_arguments(workflow_kwargs)
    defaults = _parser_defaults()
    unknown_args = sorted(set(workflow_kwargs) - set(defaults))
    if unknown_args:
        unknown_text = ", ".join(unknown_args)
        raise TypeError(f"Unexpected SWB run arguments: {unknown_text}")

    values = dict(defaults)
    values.update(workflow_kwargs)
    args = argparse.Namespace(**values)

    if args.date_range:
        if args.start_date or args.end_date:
            raise ValueError("--date-range cannot be combined with --start-date or --end-date.")
        if isinstance(args.date_range, (str, bytes)) or len(args.date_range) != 2:
            raise ValueError("--date-range must contain START and END values.")
        args.start_date, args.end_date = args.date_range

    required_fields = ("precip", "effective_precip", "et", "transpiration", "output_dir")
    missing = [name for name in required_fields if getattr(args, name) in (None, "")]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing required SWB run inputs: {missing_text}")

    soil_input_fields = (
        "soil_dir",
        "soil_porosity",
        "soil_wilting_point",
        "soil_available_water_capacity",
        "soil_b_coefficient",
        "soil_conductivity_sat",
    )
    if all(getattr(args, name) in (None, "") for name in soil_input_fields):
        raise ValueError(
            "Missing required SWB soil inputs: provide soil_dir or explicit per-property soil files."
        )

    return args


def _infer_resolution(coords: np.ndarray) -> Optional[float]:
    coords = np.asarray(coords, dtype=float)
    if coords.size < 2:
        return None
    diffs = np.diff(coords)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return None
    return float(np.median(np.abs(diffs)))


def _build_target_coords(coords: np.ndarray, res: float) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    if coords.size < 2:
        return coords
    step = np.sign(coords[1] - coords[0]) * abs(res)
    if step == 0:
        return coords
    stop = coords[-1] + step * 0.1
    return np.arange(coords[0], stop, step, dtype=float)


def _maybe_resample(
    da: xr.DataArray,
    lat_dim: str,
    lon_dim: str,
    target_lat: Optional[np.ndarray],
    target_lon: Optional[np.ndarray],
) -> xr.DataArray:
    if target_lat is None and target_lon is None:
        return da
    coords = {}
    if target_lat is not None:
        coords[lat_dim] = target_lat
    if target_lon is not None:
        coords[lon_dim] = target_lon
    return da.interp(coords, method="linear")


def _compute_row_soil_moisture(
    lat_idx: int,
    n_lon: int,
    effective_precip_values: np.ndarray,
    et_values: np.ndarray,
    transpiration_values: np.ndarray,
    ndvi_mean_values: Optional[np.ndarray],
    soil_grids: Dict[str, np.ndarray],
    param_values: Optional[Dict[str, np.ndarray]],
    time_index: pd.DatetimeIndex,
    time_step: float,
    default_diff_factor: float,
    use_ndvi_root_depth: bool,
    emit_warnings: bool = True,
    state_timing: str = "start",
    solver_backend: str = "reference",
    spinup=None,
    column_options: Optional[Dict[str, object]] = None,
) -> np.ndarray:
    solver = soil_water_balance_1d
    if solver_backend == "numba":
        from pysweb.swb.accelerated import soil_water_balance_1d as solver
    elif solver_backend != "reference":
        raise ValueError("solver_backend must be reference or numba")
    n_time = effective_precip_values.shape[0]
    n_layers = int(np.asarray(soil_grids["layer_depth"]).size)
    BUDGET_NAMES = budget_names(n_layers)
    row_soil_moisture = np.full((n_time, n_layers, n_lon), np.nan, dtype=float)
    final_state = np.full((n_layers, n_lon), np.nan)
    budgets = np.full((n_time, len(BUDGET_NAMES), n_lon), np.nan)
    valid = np.zeros((n_time, n_lon), dtype=np.uint8)

    for lon_idx in range(n_lon):
        effective_precip_series = effective_precip_values[:, lat_idx, lon_idx]
        et_series = et_values[:, lat_idx, lon_idx]
        transpiration_series = transpiration_values[:, lat_idx, lon_idx]

        if (
            np.all(np.isnan(effective_precip_series))
            and np.all(np.isnan(et_series))
            and np.all(np.isnan(transpiration_series))
        ):
            continue

        soil_props = extract_soil_properties_for_cell(soil_grids, lat_idx, lon_idx)
        if has_invalid_soil_values(soil_props):
            continue

        soil_props["use_ndvi_root_depth"] = bool(use_ndvi_root_depth)
        if column_options:
            # Site adjustments of the run (storage bound factors, diffusivity rule) apply to every column.
            soil_props.update(column_options)
        if use_ndvi_root_depth and ndvi_mean_values is not None:
            ndvi_value = float(ndvi_mean_values[lat_idx, lon_idx])
            if np.isfinite(ndvi_value):
                soil_props["ndvi"] = ndvi_value

        if param_values is not None:
            diff_factor = float(param_values["diff_factor"][lat_idx, lon_idx])
            if not np.isfinite(diff_factor):
                continue
        else:
            diff_factor = default_diff_factor

        try:
            result = solver(
                effective_precip_series,
                et_series,
                soil_props,
                time_index,
                time_step = time_step,
                initial_soil_moisture = None,
                diff_factor = diff_factor,
                transpiration_data = transpiration_series,
                state_timing = state_timing,
                **({"spinup": spinup} if spinup is not None else {}),
            )
        except Exception as exc:  # pragma: no cover - diagnostic output
            if emit_warnings:
                print(
                    f"Warning: failed to solve soil moisture at cell ({lat_idx}, {lon_idx}): {exc}",
                    file = sys.stderr,
                )
            continue

        row_soil_moisture[:, :, lon_idx] = result.to_numpy(dtype=float, copy=False)
        final_state[:, lon_idx] = result.attrs["final_state"]
        valid[:, lon_idx] = result.attrs["forcing_valid"]
        for idx, name in enumerate(BUDGET_NAMES):
            budgets[:, idx, lon_idx] = result.attrs["water_balance"][name]

    return row_soil_moisture, final_state, budgets, valid


def _init_process_run_worker(
    effective_precip_values: np.ndarray,
    et_values: np.ndarray,
    transpiration_values: np.ndarray,
    ndvi_mean_values: Optional[np.ndarray],
    soil_grids: Dict[str, np.ndarray],
    param_values: Optional[Dict[str, np.ndarray]],
    time_index: pd.DatetimeIndex,
    time_step: float,
    default_diff_factor: float,
    use_ndvi_root_depth: bool,
    state_timing: str,
    solver_backend: str = "reference",
    spinup=None,
    column_options: Optional[Dict[str, object]] = None,
) -> None:
    global _PROCESS_RUN_STATE
    _PROCESS_RUN_STATE = {
        "effective_precip_values": effective_precip_values,
        "et_values": et_values,
        "transpiration_values": transpiration_values,
        "ndvi_mean_values": ndvi_mean_values,
        "soil_grids": soil_grids,
        "param_values": param_values,
        "time_index": time_index,
        "time_step": time_step,
        "default_diff_factor": default_diff_factor,
        "use_ndvi_root_depth": bool(use_ndvi_root_depth),
        "state_timing": state_timing,
        "solver_backend": solver_backend,
        "spinup": spinup,
        "column_options": column_options,
    }


def _run_model_for_lat_process(lat_idx: int) -> tuple[int, np.ndarray]:
    state = _PROCESS_RUN_STATE
    effective_precip_values = state["effective_precip_values"]
    et_values = state["et_values"]
    transpiration_values = state["transpiration_values"]
    ndvi_mean_values = state["ndvi_mean_values"]
    soil_grids = state["soil_grids"]
    param_values = state["param_values"]
    time_index = state["time_index"]
    time_step = float(state["time_step"])
    default_diff_factor = float(state["default_diff_factor"])
    use_ndvi_root_depth = bool(state["use_ndvi_root_depth"])
    n_lon = int(np.asarray(effective_precip_values).shape[2])

    row_soil_moisture = _compute_row_soil_moisture(
        lat_idx = lat_idx,
        n_lon = n_lon,
        effective_precip_values = effective_precip_values,
        et_values = et_values,
        transpiration_values = transpiration_values,
        ndvi_mean_values = ndvi_mean_values,
        soil_grids = soil_grids,
        param_values = param_values,
        time_index = time_index,
        time_step = time_step,
        default_diff_factor = default_diff_factor,
        use_ndvi_root_depth = use_ndvi_root_depth,
        emit_warnings = True,
        state_timing = state["state_timing"],
        solver_backend = state["solver_backend"],
        spinup = state["spinup"],
        column_options = state["column_options"],
    )
    return lat_idx, row_soil_moisture


def run_swb_workflow(**workflow_kwargs) -> Path | None:
    reject_legacy(workflow_kwargs)
    # The options that the call states itself: every argument of a call from Python, and on a command line the
    # options that it names (stated_options). A six-value site calibration record is compared with these.
    named = workflow_kwargs.pop("stated_options", None)
    args = _build_run_args(dict(workflow_kwargs))
    stated = {key: getattr(args, key) for key in (workflow_kwargs if named is None else named) if hasattr(args, key)}
    args.supply_tau_days = supply_timescale(args.supply_tau_days)
    fixed_settings = {k: getattr(args, k) for k in FIXED_SETTINGS}
    formulation = settings_identity(args.reference_file, **fixed_settings)
    for key, value in formulation.items():
        setattr(args, key, value)
    if args.calibration_file and (args.porosity_factor != 1. or args.extraction_threshold_factor != 1.
                                  or args.diffusivity_scale != "fixed" or args.extraction_threshold != "reference"):
        # The two fitted coefficients belong to the reference thresholds, the mapped bounds and the fixed scale.
        raise ValueError("A calibration file cannot be combined with site adjustments or the wilting-point threshold")
    if args.calibration_file:
        for key, value in load_calibration(args.calibration_file, args.reference_file, **fixed_settings).items():
            setattr(args, key, value)
    site_calibration = None
    if args.site_calibration_file:
        if args.calibration_file or args.param_grid:
            raise ValueError("A site calibration cannot be combined with a calibration file or a parameter grid")
        site_calibration = load_site_calibration(args.site_calibration_file)
        if six_values(site_calibration):
            # A six-value record sets every parameter that it names. An option that the call states with another
            # value contradicts the record and stops the run, also where the call states the default of the option.
            fitted = {key: site_calibration[key] for key in ("porosity_factor", "extraction_threshold_factor",
                                                             "diffusivity_scale", *SITE_PARAMETERS)}
            fitted["extraction_threshold"] = site_calibration["extraction_threshold_base"]
            contradicted = [key for key, value in fitted.items() if key in stated and stated[key] != value]
            if contradicted:
                raise ValueError(f"The site calibration record sets {', '.join(contradicted)}, and the call states "
                                 "other values: leave these options out or give the values of the record")
            for key, value in fitted.items():
                setattr(args, key, value)
            # The identity of the run follows the drainage slope and the supply timescale of the record.
            fixed_settings = {k: getattr(args, k) for k in FIXED_SETTINGS}
            formulation = settings_identity(args.reference_file, **fixed_settings)
            for key, value in formulation.items():
                setattr(args, key, value)
        else:
            # The record sets the bound factors, the diffusivity rule and the base of its thresholds, whatever the
            # options of the call: a version-1 record starts from the wilting point, a version-2 record names its base.
            for key in ("porosity_factor", "extraction_threshold_factor", "diffusivity_scale"):
                setattr(args, key, site_calibration[key])
            args.extraction_threshold = site_calibration["extraction_threshold_base"]
    validate_column_options(args.porosity_factor, args.extraction_threshold_factor, args.diffusivity_scale)
    if args.extraction_threshold not in EXTRACTION_THRESHOLD_OPTIONS:
        raise ValueError(f"extraction_threshold must be one of {EXTRACTION_THRESHOLD_OPTIONS}")
    if args.diffusivity_scale != "fixed" and args.param_grid:
        raise ValueError("A parameter grid of diff_factor needs the fixed diffusivity scale")
    column_options = {}
    if args.porosity_factor != 1.:
        column_options["porosity_factor"] = float(args.porosity_factor)
    if args.extraction_threshold_factor != 1.:
        column_options["extraction_threshold_factor"] = float(args.extraction_threshold_factor)
    if args.diffusivity_scale != "fixed":
        column_options["diffusivity_scale"] = args.diffusivity_scale
    # Without the reference base, the dry and wet factors of the artifact are not applied.
    threshold_factors = (reference_properties(args.reference_file) if args.extraction_threshold == "reference"
                         else dict(dry_reference_factor=1., wet_reference_factor=1.))
    if args.time_step != 1.0:
        raise ValueError("Daily SWB forcing requires time_step=1 day.")
    if args.workers < 1:
        raise ValueError("workers must be >= 1")
    spinup = None
    if args.spinup_source_years is not None:
        spinup = dict(enabled=True, source_years=args.spinup_source_years, repeats=args.spinup_repeats)
    elif args.spinup_repeats != 1:
        raise ValueError("spinup_repeats requires spinup_source_years")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading forcing data…", flush=True)
    precip = load_forcing(args.precip, args.precip_var, args.start_date, args.end_date)
    effective_precip = load_forcing(
        args.effective_precip,
        args.effective_precip_var,
        args.start_date,
        args.end_date,
    )
    et = load_forcing(args.et, args.et_var, args.start_date, args.end_date)
    args.transpiration = resolve_prepared_component_path(args.transpiration)
    transpiration = load_forcing(args.transpiration, args.transpiration_var, args.start_date, args.end_date, component="E_t")
    args.transpiration_var = transpiration.name or args.transpiration_var
    ndvi = None
    if args.use_ndvi_root_depth and args.ndvi:
        ndvi = load_forcing(args.ndvi, args.ndvi_var, args.start_date, args.end_date)
    elif args.use_ndvi_root_depth:
        print(
            "NDVI root-depth capping enabled but no NDVI file was provided; "
            "running without NDVI cap.",
            flush=True,
        )
    elif args.ndvi:
        print(
            "NDVI file provided but --use-ndvi-root-depth is not set; "
            "NDVI will be ignored for rooting depth.",
            flush=True,
        )

    inputs = [precip, effective_precip, et, transpiration] + ([ndvi] if ndvi is not None else [])
    first = args.start_date or str(pd.Timestamp(effective_precip.time.values[0]).date())
    last = args.end_date or str(pd.Timestamp(effective_precip.time.values[-1]).date())
    validated = [daily_data(da, first, last, label) for da, label in zip(
        inputs, ["Precipitation", "Effective precipitation", "ET", "Transpiration", "NDVI"])]
    try:
        aligned = xr.align(*validated, join="exact")
    except ValueError as exc:
        raise ValueError("Forcing grids must match exactly; preprocess onto one grid first.") from exc
    precip, effective_precip, et, transpiration = aligned[:4]
    if spinup is not None:
        from pysweb.swb.spinup import source_block
        source_block(effective_precip.time.values, spinup)
    ndvi = aligned[4] if ndvi is not None else None

    precip = precip.transpose("time", args.lat_dim, args.lon_dim)
    effective_precip = effective_precip.transpose("time", args.lat_dim, args.lon_dim)
    et = et.transpose("time", args.lat_dim, args.lon_dim)
    transpiration = transpiration.transpose("time", args.lat_dim, args.lon_dim)
    if ndvi is not None:
        ndvi = ndvi.transpose("time", args.lat_dim, args.lon_dim)

    soil_arrays, soil_paths = load_soil_arrays(
        soil_dir = args.soil_dir,
        soil_porosity = args.soil_porosity,
        soil_wilting_point = args.soil_wilting_point,
        soil_available_water_capacity = args.soil_available_water_capacity,
        soil_b_coefficient = args.soil_b_coefficient,
        soil_conductivity_sat = args.soil_conductivity_sat,
    )
    ensure_matching_grid(effective_precip, soil_arrays, args.lat_dim, args.lon_dim)

    param_grids = None
    param_path = None
    if args.param_grid:
        param_path = Path(args.param_grid).expanduser().resolve()
        if not param_path.exists():
            raise FileNotFoundError(f"Parameter grid not found: {param_path}")
        with xr.open_dataset(param_path) as ds:
            param_grids = {
                "diff_factor": ds[args.param_diff_var].load(),
            }
        ensure_matching_grid(param_grids["diff_factor"], soil_arrays, args.lat_dim, args.lon_dim)

    layer_bottoms = infer_layer_bottoms(soil_arrays, args.layer_bottoms_mm)
    soil_grids = prepare_soil_property_grids(
        soil_arrays,
        layer_bottoms,
        lat_dim = args.lat_dim,
        lon_dim = args.lon_dim,
        root_beta = args.root_beta,
        drainage_slope = args.drainage_slope,
        drainage_upper_limit = args.drainage_upper_limit,
        drainage_lower_limit = args.drainage_lower_limit,
        supply_tau_days = args.supply_tau_days,
        **threshold_factors,
        max_root_depth=args.max_root_depth,
    )
    param_values = None
    if param_grids is not None:
        param_values = {
            "diff_factor": np.asarray(param_grids["diff_factor"].values, dtype=float),
        }

    time_index = pd.to_datetime(effective_precip.coords["time"].values)
    latitudes = effective_precip.coords[args.lat_dim].values
    longitudes = effective_precip.coords[args.lon_dim].values

    effective_precip_values = effective_precip.values.astype(float, copy=False)
    et_values = et.values.astype(float, copy=False)
    transpiration_values = transpiration.values.astype(float, copy=False)
    ndvi_mean_values: Optional[np.ndarray] = None
    if ndvi is not None:
        root_ndvi = ndvi.sel(time=slice(None,args.ndvi_reference_end)) if args.ndvi_reference_end else ndvi
        if not root_ndvi.sizes['time']:
            raise ValueError('NDVI root-depth reference period has no observations')
        ndvi_values = root_ndvi.values.astype(float, copy=False)
        valid_counts = np.sum(np.isfinite(ndvi_values), axis=0)
        ndvi_sums = np.nansum(ndvi_values, axis=0)
        ndvi_mean_values = np.full(valid_counts.shape, np.nan, dtype=float)
        np.divide(ndvi_sums, valid_counts, out=ndvi_mean_values, where=valid_counts > 0)

    if args.nan_to_zero:
        effective_precip_values = np.nan_to_num(effective_precip_values, nan=0.0)
        et_values = np.nan_to_num(et_values, nan=0.0)
        transpiration_values = np.nan_to_num(transpiration_values, nan=0.0)

    n_time, n_lat, n_lon = effective_precip_values.shape
    n_layers = soil_grids["layer_depth"].size
    BUDGET_NAMES = budget_names(n_layers)

    total_cells = n_lat * n_lon
    print(
        f"Running model across {total_cells} grid cells with {n_layers} layers "
        f"(workers={args.workers})...",
        flush=True,
    )
    if args.output_file:
        output_path = Path(args.output_file).expanduser()
        if not output_path.is_absolute():
            output_path = out_dir / output_path
    else:
        output_path = out_dir / f"SWEB_RZSM_{time_index[0]:%Y-%m-%d}_{time_index[-1]:%Y-%m-%d}.nc"
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source_paths = [args.precip, args.effective_precip, args.et, args.transpiration, *soil_paths.values()]
    source_paths += [p for p in [args.ndvi, args.param_grid, args.calibration_file, args.reference_file,
                                 args.site_calibration_file] if p]
    manifest = input_manifest(vars(args), source_paths)
    if args.skip_existing and output_path.exists():
        validate_existing_output(output_path, manifest)
        print(f"Skipping existing output: {output_path}", flush=True)
        return output_path

    final_soil_moisture = np.full((n_layers, n_lat, n_lon), np.nan)
    budget_values = np.full((n_time, len(BUDGET_NAMES), n_lat, n_lon), np.nan, dtype=args.dtype)
    forcing_valid = np.zeros((n_time, n_lat, n_lon), dtype=np.uint8)
    soil_moisture = np.full((n_time, n_layers, n_lat, n_lon), np.nan, dtype=float)
    progress_interval = max(1, total_cells // 20)
    processed_cells = 0
    reported_cells = 0

    if args.workers == 1:
        for lat_idx in range(n_lat):
            row_soil_moisture = _compute_row_soil_moisture(
                lat_idx = lat_idx,
                n_lon = n_lon,
                effective_precip_values = effective_precip_values,
                et_values = et_values,
                transpiration_values = transpiration_values,
                ndvi_mean_values = ndvi_mean_values,
                soil_grids = soil_grids,
                param_values = param_values,
                time_index = time_index,
                time_step = args.time_step,
                default_diff_factor = args.diff_factor,
                use_ndvi_root_depth = args.use_ndvi_root_depth,
                state_timing = args.state_timing,
                solver_backend = args.solver_backend,
                spinup = spinup,
                column_options = column_options,
            )
            soil_moisture[:, :, lat_idx, :], final_soil_moisture[:, lat_idx, :], budget_values[:, :, lat_idx, :], forcing_valid[:, lat_idx, :] = row_soil_moisture
            processed_cells += n_lon
            if (processed_cells - reported_cells) >= progress_interval or processed_cells == total_cells:
                print(f"Processed {processed_cells}/{total_cells} cells", flush=True)
                reported_cells = processed_cells
    else:
        effective_workers = max(1, min(args.workers, n_lat))
        print(
            f"Using process workers: requested={args.workers}, effective={effective_workers}, rows={n_lat}",
            flush=True,
        )
        try:
            mp_context = mp.get_context("fork")
        except ValueError:
            mp_context = None

        with ProcessPoolExecutor(
            max_workers = effective_workers,
            mp_context = mp_context,
            initializer = _init_process_run_worker,
            initargs = (
                effective_precip_values,
                et_values,
                transpiration_values,
                ndvi_mean_values,
                soil_grids,
                param_values,
                time_index,
                args.time_step,
                args.diff_factor,
                args.use_ndvi_root_depth,
                args.state_timing,
                args.solver_backend,
                spinup,
                column_options,
            ),
        ) as executor:
            futures = {executor.submit(_run_model_for_lat_process, lat_idx) for lat_idx in range(n_lat)}
            for future in as_completed(futures):
                futures.remove(future)
                lat_idx, row_soil_moisture = future.result()
                soil_moisture[:, :, lat_idx, :], final_soil_moisture[:, lat_idx, :], budget_values[:, :, lat_idx, :], forcing_valid[:, lat_idx, :] = row_soil_moisture
                processed_cells += n_lon
                if (processed_cells - reported_cells) >= progress_interval or processed_cells == total_cells:
                    print(f"Processed {processed_cells}/{total_cells} cells", flush=True)
                    reported_cells = processed_cells

    if not np.any(forcing_valid):
        raise ValueError("No cells had valid forcing and a successful model solution.")
    layer_ids = np.arange(1, n_layers + 1, dtype=int)
    storage_dtype = np.float32 if args.dtype == "float32" else np.float64
    fill_value = storage_dtype(np.nan)
    layer_thickness = soil_grids["layer_thickness"].astype(float, copy=False)

    if args.soil_dir:
        soil_source_dir = Path(args.soil_dir).expanduser().resolve()
    else:
        soil_source_dir = Path(next(iter(soil_paths.values()))).parent

    sm_target_lat = None
    sm_target_lon = None
    if args.sm_res:
        sm_res = float(args.sm_res)
        lon_res = _infer_resolution(longitudes)
        lat_res = _infer_resolution(latitudes)
        if lon_res is None or not np.isclose(lon_res, abs(sm_res)):
            sm_target_lon = _build_target_coords(longitudes, sm_res)
        if lat_res is None or not np.isclose(lat_res, abs(sm_res)):
            sm_target_lat = _build_target_coords(latitudes, sm_res)

    print("Writing consolidated RZSM NetCDF…", flush=True)
    rzsm_all_da = xr.DataArray(
        soil_moisture.astype(storage_dtype, copy=False),
        dims = ("time", "layer", args.lat_dim, args.lon_dim),
        coords = {
            "time": time_index,
            "layer": layer_ids,
            args.lat_dim: latitudes,
            args.lon_dim: longitudes,
        },
        name = "rzsm",
        attrs = {
            "long_name": "Root zone soil moisture by layer",
            "units": "m3 m-3",
        },
    )
    profile_values = np.sum(
        soil_moisture.astype(storage_dtype, copy=False) * layer_thickness[None, :, None, None],
        axis = 1,
    )
    profile_da = xr.DataArray(
        profile_values.astype(storage_dtype, copy=False),
        dims = ("time", args.lat_dim, args.lon_dim),
        coords = {
            "time": time_index,
            args.lat_dim: latitudes,
            args.lon_dim: longitudes,
        },
        name = "profile_sm",
        attrs = {
            "long_name": "Profile soil moisture",
            "units": "mm",
            "comment": "Sum of all rzsm_layer_* variables multiplied by layer thickness.",
        },
    )
    precip_da = xr.DataArray(
        precip.values.astype(storage_dtype, copy=False),
        dims = ("time", args.lat_dim, args.lon_dim),
        coords = {
            "time": time_index,
            args.lat_dim: latitudes,
            args.lon_dim: longitudes,
        },
        name = "precipitation",
        attrs = {
            "long_name": "Daily precipitation",
            "units": "mm day-1",
        },
    )
    effective_precip_da = xr.DataArray(
        effective_precip.values.astype(storage_dtype, copy=False),
        dims = ("time", args.lat_dim, args.lon_dim),
        coords = {
            "time": time_index,
            args.lat_dim: latitudes,
            args.lon_dim: longitudes,
        },
        name = "effective_precipitation",
        attrs = {
            "long_name": "Daily effective precipitation",
            "units": "mm day-1",
            "method": effective_precip.attrs.get(
                "method", "Smith (1992) CROPWAT monthly effective rainfall scaled by daily precipitation share"),
        },
    )

    rzsm_all_da = _maybe_resample(rzsm_all_da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    profile_da = _maybe_resample(profile_da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    precip_da = _maybe_resample(precip_da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    effective_precip_da = _maybe_resample(
        effective_precip_da,
        args.lat_dim,
        args.lon_dim,
        sm_target_lat,
        sm_target_lon,
    )

    ds_rzsm = xr.Dataset()
    for layer_idx in range(n_layers):
        var_name = f"rzsm_layer_{layer_idx + 1}"
        layer_da = rzsm_all_da.isel(layer=layer_idx, drop=True).rename(var_name)
        layer_da.attrs.update(
            {
                "long_name": f"Root zone soil moisture layer {layer_idx + 1}",
                "units": "m3 m-3",
                "depth_bottom_mm": float(soil_grids["layer_depth"][layer_idx]),
                "layer_thickness_mm": float(layer_thickness[layer_idx]),
            }
        )
        ds_rzsm[var_name] = layer_da
    ds_rzsm["profile_sm"] = profile_da
    ds_rzsm["precipitation"] = precip_da
    ds_rzsm["effective_precipitation"] = effective_precip_da

    native_coords = {"time":time_index, args.lat_dim:latitudes, args.lon_dim:longitudes}
    for idx, name in enumerate(BUDGET_NAMES):
        da = xr.DataArray(budget_values[:, idx], dims=("time",args.lat_dim,args.lon_dim), coords=native_coords,
                          attrs={"units":("day" if "_days_layer_" in name else "1" if name == "substeps" else "mm"), "long_name":name.replace("_", " "),
                                 "time_support":"interval starting at time, duration 1 day"})
        ds_rzsm[name] = _maybe_resample(da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    valid_da = xr.DataArray(forcing_valid.astype(float), dims=("time",args.lat_dim,args.lon_dim), coords=native_coords)
    ds_rzsm["valid_forcing_fraction"] = _maybe_resample(valid_da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    ds_rzsm["valid_forcing_fraction"].attrs.update(units="1", long_name="Valid forcing and successful solver fraction", comment="0 indicates a held or invalid state; fractions can occur after output resampling.")
    for idx in range(n_layers):
        da = xr.DataArray(final_soil_moisture[idx], dims=(args.lat_dim,args.lon_dim),
                          coords={args.lat_dim:latitudes,args.lon_dim:longitudes},
                          attrs={"units":"m3 m-3", "state_time":str(time_index[-1]+pd.Timedelta(days=1))})
        ds_rzsm[f"final_sm_layer_{idx+1}"] = _maybe_resample(da,args.lat_dim,args.lon_dim,sm_target_lat,sm_target_lon)

    attrs = {
        "title": "Soil Water Balance Model Output (Consolidated RZSM)",
        "state_timing": args.state_timing,
        "state_timing_description": "Start-of-day states preserve historical convention; end states include that day forcing. Final state is saved separately.",
        "run_fingerprint": manifest["fingerprint"],
        "code_sha256": manifest["software"]["code_sha256"],
        "missing_forcing_policy": "hold state; flag valid_forcing_fraction=0 and leave fluxes missing",
        "valid_cell_days": int(np.sum(forcing_valid)),
        "total_cell_days": int(forcing_valid.size),
        "source": f"pysweb.swb.{('accelerated' if args.solver_backend == 'numba' else 'solver')} soil_water_balance_1d",
        "solver_backend": args.solver_backend,
        "soil_property_source": str(soil_source_dir),
        "layer_bottoms_mm": np.asarray(soil_grids["layer_depth"], dtype=float).tolist(),
        "layer_thickness_mm": np.asarray(layer_thickness, dtype=float).tolist(),
        "effective_rainfall_method": (
            "Precomputed from preprocessing using Smith (1992) CROPWAT monthly method"
            if "method" not in effective_precip.attrs or effective_precip.attrs["method"].startswith("Smith (1992)")
            else f"Precomputed from preprocessing: {effective_precip.attrs['method']}"
        ),
        "precipitation_source": str(Path(args.precip).expanduser().resolve()),
        "effective_precipitation_source": str(Path(args.effective_precip).expanduser().resolve()),
    }
    attrs["root_beta"] = float(args.root_beta)
    attrs["use_ndvi_root_depth"] = int(bool(args.use_ndvi_root_depth))
    if ndvi is not None:
        attrs["ndvi_source"] = str(Path(args.ndvi).expanduser().resolve())
    if param_path is not None:
        attrs["parameter_grid"] = str(param_path)
    elif args.diffusivity_scale == "fixed":
        attrs["diffusivity_factor"] = args.diff_factor
    attrs.update(formulation)
    attrs.update(threshold_factors)
    if args.extraction_threshold != "reference" or site_calibration is not None:
        # A run on the reference base without a site record keeps its former attributes.
        attrs["extraction_threshold"] = args.extraction_threshold
    if args.porosity_factor != 1.:
        attrs["physical_upper_bound"] = "hydraulic_porosity_times_site_factor"
    if column_options or site_calibration is not None:
        # Recorded only where a site adjustment or a site record acts, so an unadjusted run keeps its former attributes.
        attrs["porosity_factor"] = float(args.porosity_factor)
        attrs["extraction_threshold_factor"] = float(args.extraction_threshold_factor)
        attrs["diffusivity_scale"] = args.diffusivity_scale
    if site_calibration is not None:
        attrs["site_calibration_id"] = site_calibration["artifact_id"]
        attrs["site_calibration_site"] = site_calibration["site"]
        attrs["site_calibration_source"] = str(Path(args.site_calibration_file).expanduser().resolve())
        if six_values(site_calibration):
            # The run took its six parameters from the record.
            attrs["site_calibration_version"] = site_calibration["schema_version"]
    if args.diffusivity_scale == "retention-curve":
        # The length that each column used, from its mapped soil properties.
        capacity = soil_grids["wilting_point"] + soil_grids["available_water_capacity"]
        with np.errstate(invalid="ignore", divide="ignore"):
            length = retention_length(soil_grids["porosity"], capacity, soil_grids["b_coefficient"], layer_thickness)
        length = np.where(np.any(forcing_valid, axis=0), length, np.nan)
        da = xr.DataArray(length, dims=(args.lat_dim, args.lon_dim), coords={args.lat_dim: latitudes, args.lon_dim: longitudes},
                          attrs={"units": "mm", "long_name": "Diffusivity length scale from the retention curve",
                                 "comment": "b psi_e / theta_s of the Campbell curve through field capacity at 33 kPa; thickness-weighted mean over the layers"})
        ds_rzsm["diffusivity_length"] = _maybe_resample(da, args.lat_dim, args.lon_dim, sm_target_lat, sm_target_lon)
    attrs["max_root_depth_mm"] = args.max_root_depth
    attrs["storage_adjustment_comment"] = "Always zero; no water restoration to WP or reference bounds"
    ds_rzsm.attrs.update(attrs)
    if effective_precip.rio.crs is not None:
        ds_rzsm = ds_rzsm.rio.set_spatial_dims(x_dim=args.lon_dim, y_dim=args.lat_dim)
        ds_rzsm = ds_rzsm.rio.write_crs(effective_precip.rio.crs).rio.write_transform(effective_precip.rio.transform())
        ds_rzsm = ds_rzsm.rio.write_coordinate_system()
        ds_rzsm.attrs['Conventions'] = 'CF-1.8'

    encoding: Dict[str, Dict[str, object]] = {}
    for var_name in ds_rzsm.data_vars:
        encoding[var_name] = {
            "dtype": storage_dtype,
            "_FillValue": fill_value,
            "zlib": True,
            "complevel": 4,
        }
        if 'grid_mapping' in ds_rzsm[var_name].encoding:
            encoding[var_name]['grid_mapping'] = ds_rzsm[var_name].encoding['grid_mapping']
        # Bound the compressed read unit for daily/monthly validation and
        # maps. Automatic time chunks can span years on long records and
        # repeatedly decompress the same data during short-window reads.
        if ds_rzsm[var_name].dims == ("time", args.lat_dim, args.lon_dim):
            encoding[var_name]["chunksizes"] = tuple(
                min(limit, ds_rzsm[var_name].sizes[dimension])
                for dimension, limit in [("time", 32), (args.lat_dim, 64), (args.lon_dim, 64)]
            )
    atomic_netcdf(ds_rzsm, output_path, encoding=encoding)
    save_output_manifest(output_path, manifest)
    print(f"Wrote {output_path}", flush=True)
    return output_path


def stated_options(argv=None):
    """Names of the options that a command line names, as distinct from those that the parser fills with a default."""
    parser = build_parser()
    for action in parser._actions:
        action.default = argparse.SUPPRESS
    with warnings.catch_warnings():
        # The first reading of the command line has already warned of a deprecated spelling.
        warnings.simplefilter("ignore")
        return sorted(vars(parser.parse_args(argv)))


def main(argv=None):
    run_swb_workflow(**vars(build_parser().parse_args(argv)), stated_options=stated_options(argv))


class _CallableRunModule(types.ModuleType):
    def __call__(self, **kwargs):
        # Import machinery assigns this module to its parent's run attribute
        # after executing it. Making the module callable survives that step
        # and preserves both submodule aliases and the public API validation.
        return import_module("pysweb.swb.api").run(**kwargs)


sys.modules[__name__].__class__ = _CallableRunModule


if __name__ == "__main__":
    main()
