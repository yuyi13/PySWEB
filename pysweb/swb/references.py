"""
Script: references.py
Objective: Freeze native-cell GSSM quantiles against area means of native hydraulic fields on identical support, and write the reference record of the aridity rule, which holds the dry factor of a place from its aridity index.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-18
Last updated: 2026-12-28
Inputs: Geographic GSSM, frozen complete-cell mask and native layer-1 soil hydraulic rasters; for the aridity rule, the aridity index of a place and its source.
Outputs: Versioned reference artifact with per-cell statistics and exact spherical area integration; for the aridity rule, a reference record with the dry factor that follows from the index.
Usage: from pysweb.swb.references import derive_reference, aridity_reference
Dependencies: numpy, pandas, xarray, rioxarray; pysweb
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pysweb.io.grids import spatial
from pysweb.swb.formulation import (
    ARIDITY_DRY_END, ARIDITY_REFERENCE_VERSION, ARIDITY_WET_START, AVAILABLE_REFERENCE_VERSION, DEFAULT_DRY_FACTOR,
    FORMULATION_VERSION, REFERENCE_VERSION, aridity_dry_factor, canonical_id)


# Days of GSSM1km behind a reference. The station workflow takes 2011 to 2020, the years of the records of the
# station collections. The product itself runs from 5 March 2000 to the end of 2020.
STATION_CLIMATOLOGY = ("2011-01-01", "2020-12-31")
FULL_CLIMATOLOGY = ("2000-03-05", "2020-12-31")

def _rectangles(template):
    template = spatial(template)
    if str(template.rio.crs) != "EPSG:4326":
        raise ValueError("Exact spherical reference integration requires geographic native grids")
    rx, ry = template.rio.resolution()
    x, y = np.meshgrid(template.x.values, template.y.values)
    return x-abs(rx)/2, y-abs(ry)/2, x+abs(rx)/2, y+abs(ry)/2


def _area(left, bottom, right, top):
    return 6371008.8**2 * np.deg2rad(np.maximum(right-left, 0.)) * np.maximum(
        np.sin(np.deg2rad(top))-np.sin(np.deg2rad(bottom)), 0.)


def _cell_weights(bounds, row, col, native_bounds, area):
    """Spherical intersection areas of one GSSM cell with every native soil pixel."""
    left, bottom, right, top = (a[row, col] for a in bounds)
    nleft, nbottom, nright, ntop = native_bounds
    weights = _area(np.maximum(nleft, left), np.maximum(nbottom, bottom),
                    np.minimum(nright, right), np.minimum(ntop, top))
    if not np.isclose(weights.sum(), area, rtol=1e-10, atol=1e-5):
        raise ValueError("Native hydraulic fields do not cover a complete GSSM cell")
    return weights


def derive_reference(gssm, mask, hydraulics, *, site, sources, hydraulic_provenance,
                     coverage_policy=None, climatology=STATION_CLIMATOLOGY):
    """Temporal linear p01/p99 in each cell, then spatial area means.

    ``climatology`` names the first and the last day of GSSM1km that enter: 2011 to
    2020 in the station workflow, whose records are those of the station collections,
    and the whole record of the product (FULL_CLIMATOLOGY) where a run asks for it.

    Hydraulic raster values must already have been derived on the native soil
    grid, before any aggregation. Intersections integrate partial native soil
    pixels analytically on a sphere over the union of complete GSSM cells.
    An explicit coverage policy can exclude deficient cells, subject to a
    minimum retained spherical area. With ``exclude_cells_without_hydraulics``
    it also excludes cells that contain a native soil pixel without hydraulic
    estimates (no soil data, or outside the pedotransfer applicability
    domain). With ``partial_hydraulic_area_tolerance`` a second step applies
    only when that rule retains less than the minimum area: a cell is then
    also retained when at least the tolerated share of its area has hydraulic
    estimates, and the hydraulic means integrate over the area with estimates.
    The default preserves strict support.
    """
    gssm = spatial(gssm).transpose("time", "y", "x")
    mask = spatial(mask).astype(bool)
    gssm, mask = xr.align(gssm, mask, join="exact")
    times = pd.DatetimeIndex(gssm.time.values)
    if times.has_duplicates or times.hasnans or not times.is_monotonic_increasing:
        raise ValueError("Invalid GSSM time coordinate")
    first_day, last_day = (pd.Timestamp(day) for day in climatology)
    if not pd.Timestamp(FULL_CLIMATOLOGY[0]) <= first_day < last_day <= pd.Timestamp(FULL_CLIMATOLOGY[1]):
        raise ValueError(f"The reference climatology lies within the record of GSSM1km, "
                         f"{FULL_CLIMATOLOGY[0]} to {FULL_CLIMATOLOGY[1]}")
    expected = pd.date_range(first_day, last_day)
    if not times.isin(expected).all():
        raise ValueError(f"GSSM values lie outside the reference climatology {first_day.date()} to {last_day.date()}")
    if gssm.attrs.get("units") not in ("m3 m-3", "m3/m3", "m^3 m^-3"):
        raise ValueError("GSSM must be scaled once to volumetric m3 m-3 before derivation")
    values = np.asarray(gssm.values[:, mask.values], dtype=float)
    invalid = np.isfinite(values) & ((values < 0) | (values > 1))
    if invalid.any():
        raise ValueError("Out-of-range GSSM values on frozen reference support")
    counts = np.isfinite(values).sum(axis=0)
    selection = None
    if coverage_policy is None:
        if not len(counts) or np.any(counts < .99*len(expected)):
            raise ValueError("Every frozen GSSM cell requires at least 99% climatology coverage")
    else:
        required = {"minimum_valid_fraction", "minimum_area_fraction"}
        optional = {"exclude_cells_without_hydraulics", "partial_hydraulic_area_tolerance"}
        if (not isinstance(coverage_policy, dict) or not required <= set(coverage_policy)
                or set(coverage_policy) - required - optional):
            raise ValueError("Coverage policy requires minimum_valid_fraction and minimum_area_fraction")
        soil_rule = coverage_policy.get("exclude_cells_without_hydraulics", False)
        if not isinstance(soil_rule, bool):
            raise ValueError("exclude_cells_without_hydraulics must be true or false")
        tolerance = coverage_policy.get("partial_hydraulic_area_tolerance")
        if "partial_hydraulic_area_tolerance" in coverage_policy:
            if (isinstance(tolerance, (bool, str)) or not np.isscalar(tolerance)
                    or not np.isfinite(tolerance) or not 0 < tolerance < 1):
                raise ValueError("partial_hydraulic_area_tolerance must be a number above 0 and below 1")
            if not soil_rule:
                raise ValueError("partial_hydraulic_area_tolerance requires exclude_cells_without_hydraulics")
        partial = False
        temporal, spatial_fraction = (coverage_policy[k] for k in
                                      ("minimum_valid_fraction", "minimum_area_fraction"))
        if any(isinstance(v, (bool, str)) or not np.isscalar(v) for v in (temporal, spatial_fraction)):
            raise ValueError("Coverage fractions must be finite numbers")
        if not (np.isfinite(temporal) and 0 < temporal <= 1 and
                np.isfinite(spatial_fraction) and 0 <= spatial_fraction <= 1):
            raise ValueError("Invalid temporal or spatial coverage fraction")
        original_areas = _area(*_rectangles(mask))[mask.values]
        keep = counts >= temporal * len(expected)
        if not len(counts) or not keep.any():
            raise ValueError("No GSSM cells meet the temporal coverage requirement")
        reasons = np.where(keep, "retained", "insufficient_temporal_coverage").astype(object)
        if soil_rule:
            # A cell is retained only when every native soil pixel it touches
            # has finite hydraulic estimates; nothing is filled or capped.
            fields = [spatial(v).transpose("y", "x") for v in hydraulics.values()]
            xr.align(*fields, join="exact")
            finite = np.all([np.isfinite(v.values) for v in fields], axis=0)
            native_bounds, cell_bounds = _rectangles(fields[0]), _rectangles(mask)
            complete = np.zeros(len(counts), dtype=bool)
            share = np.zeros(len(counts))
            for i, (row, col) in enumerate(zip(*np.where(mask.values))):
                weights = _cell_weights(cell_bounds, row, col, native_bounds, original_areas[i])
                complete[i] = finite[weights > 0].all()
                share[i] = weights[finite].sum()/original_areas[i]
            strict_fraction = float(original_areas[keep & complete].sum()/original_areas.sum())
            if tolerance is not None and strict_fraction + 1e-12 < spatial_fraction:
                # Second step, used only where the strict rule retains too little:
                # a cell is also retained when the tolerated share of its area has
                # estimates. The estimates themselves are never filled or capped.
                partial = True
                tolerated = ~complete & (share + 1e-12 >= tolerance)
                reasons[keep & tolerated] = "retained_partial_native_hydraulics"
                complete = complete | tolerated
            reasons[keep & ~complete] = "missing_native_hydraulics"
            keep = keep & complete
            if not keep.any():
                raise ValueError("No GSSM cells have complete native hydraulic estimates")
        retained_fraction = float(original_areas[keep].sum()/original_areas.sum())
        if retained_fraction + 1e-12 < spatial_fraction:
            raise ValueError(f"Retained GSSM area fraction {retained_fraction:.8f} is below "
                             f"minimum {spatial_fraction:.8f}")
        candidates = []
        for i, (row, col) in enumerate(zip(*np.where(mask.values))):
            candidates.append(dict(longitude=float(mask.x[col]), latitude=float(mask.y[row]),
                area_m2=float(original_areas[i]), valid_days=int(counts[i]), retained=bool(keep[i]),
                reason=str(reasons[i])))
            if partial:
                candidates[-1]["hydraulic_area_fraction"] = float(share[i])
        selection = dict(policy_version="available-native-cells-v1",
            minimum_valid_fraction=float(temporal), minimum_area_fraction=float(spatial_fraction),
            candidate_cells=candidates, candidate_cell_count=len(counts),
            retained_cell_count=int(keep.sum()), candidate_area_m2=float(original_areas.sum()),
            retained_area_m2=float(original_areas[keep].sum()), retained_area_fraction=retained_fraction,
            missing_values_filled=False, selection_basis="GSSM availability only; no in-situ or fit objective")
        if soil_rule:
            selection.update(policy_version="available-native-cells-v2", exclude_cells_without_hydraulics=True,
                cells_without_hydraulics=int((reasons == "missing_native_hydraulics").sum()),
                selection_basis="GSSM availability and native hydraulic availability; no in-situ or fit objective")
        if partial:
            selection.update(policy_version="available-native-cells-v3",
                partial_hydraulic_area_tolerance=float(tolerance),
                strict_retained_area_fraction=strict_fraction,
                cells_with_partial_hydraulics=int((reasons == "retained_partial_native_hydraulics").sum()))
        selected_mask = mask.values.copy()
        selected_mask[mask.values] = keep
        mask = mask.copy(data=selected_mask)
        values, counts = values[:, keep], counts[keep]
    quantiles = np.nanquantile(values, [.01, .99], axis=0, method="linear")
    bounds = _rectangles(mask)
    areas = _area(*bounds)[mask.values]
    cells = []
    native = {k: spatial(v).transpose("y", "x") for k, v in hydraulics.items()}
    xr.align(*native.values(), join="exact")
    template = next(iter(native.values()))
    native_bounds = _rectangles(template)
    native_weights = np.zeros(template.shape)
    for i, (row, col) in enumerate(zip(*np.where(mask.values))):
        native_weights += _cell_weights(bounds, row, col, native_bounds, areas[i])
        cells.append(dict(longitude=float(mask.x[col]), latitude=float(mask.y[row]),
            area_m2=float(areas[i]), valid_days=int(counts[i]),
            p01=float(quantiles[0, i]), p99=float(quantiles[1, i])))
    admitted = native_weights > 0
    footprint_area = float(native_weights.sum())
    tolerant = bool(selection and selection.get("partial_hydraulic_area_tolerance"))
    if tolerant:
        # Cells retained by the tolerance step hold pixels without estimates;
        # the hydraulic means integrate over the area that has them.
        admitted &= np.all([np.isfinite(data.values) for data in native.values()], axis=0)
    for key, data in native.items():
        if not np.isfinite(data.values[admitted]).all():
            raise ValueError(f"Missing native hydraulic {key} within frozen footprint")
    wp, por, fc = (native[k].values for k in ("wilting_point", "porosity", "field_capacity"))
    valid = (wp >= 0) & (wp <= fc) & (fc <= por) & (por <= 1) & (por > 0)
    valid &= (native["b_coefficient"].values > 0) & (native["conductivity_sat"].values >= 0)
    if not valid[admitted].all():
        raise ValueError("Invalid hydraulic fields within frozen footprint")
    estimated_area = float(native_weights[admitted].sum()) if tolerant else float(areas.sum())
    means = {key: float(np.sum(data.values[admitted]*native_weights[admitted])/estimated_area)
             for key, data in native.items()}
    gd, gw = np.sum(quantiles*areas, axis=1)/areas.sum()
    if means["wilting_point"] <= 0:
        raise ValueError("Positive area-mean WP is required for the dry-reference ratio")
    all_dates = gssm.reindex(time=expected).values[:, mask.values]
    missing_by_cell = [[str(date.date()) for date in expected[~np.isfinite(all_dates[:, i])]]
                       for i in range(len(cells))]
    record = dict(schema_version=REFERENCE_VERSION, formulation_version=FORMULATION_VERSION,
        site=site, dry_reference_factor=float(min(1., gd/means["wilting_point"])),
        wet_reference_factor=float(max(1., gw/means["porosity"])),
        area_mean_gssm_p01=float(gd), area_mean_gssm_p99=float(gw),
        climatology=dict(start=str(first_day.date()), end=str(last_day.date()), expected_days=len(expected),
            quantiles=[.01, .99], quantile_method="linear", order="temporal quantiles per native cell, then area mean",
            missing_dates_by_cell=missing_by_cell, qc="finite volumetric values in [0,1]; no filling; >=99% days per cell",
            in_situ_used=False),
        spatial_support=dict(crs="EPSG:4326", cells=cells, area_m2=float(areas.sum()),
            weights="complete native-cell spherical areas; partial soil pixels integrated on the same sphere"),
        hydraulic_support=dict(layer_bottom_mm=50., means=means,
            native_pixels_intersecting=int(admitted.sum()),
            area_m2=float(native_weights[admitted].sum()) if tolerant else footprint_area,
            provenance=hydraulic_provenance, operation="hydraulics on native predictors before any averaging"),
        shallow_layers_mm=[50., 150.], wet_role="diagnostic only; physical saturation capacity unchanged",
        sources=sources)
    if selection is not None:
        record["schema_version"] = AVAILABLE_REFERENCE_VERSION
        record["support_selection"] = selection
        record["climatology"]["qc"] = (
            f"finite volumetric values in [0,1]; no filling; "
            f">={100*selection['minimum_valid_fraction']:g}% days per retained cell; "
            f">={100*selection['minimum_area_fraction']:g}% candidate area retained")
        if selection.get("exclude_cells_without_hydraulics"):
            record["climatology"]["qc"] += "; cells with a native soil pixel lacking hydraulic estimates excluded"
        if tolerant:
            record["climatology"]["qc"] += (
                f", except cells with estimates on >={100*selection['partial_hydraulic_area_tolerance']:g}% of their area"
                f" (second step, strict rule below the minimum area)")
            record["hydraulic_support"].update(
                area_without_estimates_m2=footprint_area-record["hydraulic_support"]["area_m2"],
                area_fraction_without_estimates=float(1-record["hydraulic_support"]["area_m2"]/footprint_area),
                operation="hydraulics on native predictors before any averaging; means over the area with estimates")
    record["artifact_id"] = canonical_id(record)
    return record


def aridity_reference(aridity_index, *, site, source):
    """Reference record of the aridity rule: the dry factor of a place, from its aridity index.

    The factor follows from the climate alone (pysweb.swb.formulation.aridity_dry_factor). The record therefore
    holds no soil and names no cells of GSSM1km: it serves a run with any soil source and fixes no cells of a
    calibration. `source` says where the index comes from.
    """
    if not source:
        raise ValueError("A record of the aridity rule names the source of its aridity index")
    factor = aridity_dry_factor(aridity_index)
    record = dict(schema_version=ARIDITY_REFERENCE_VERSION, formulation_version=FORMULATION_VERSION, site=str(site),
                  dry_reference_factor=factor, wet_reference_factor=1.,
                  aridity=dict(index=float(aridity_index), dry_end=ARIDITY_DRY_END, wet_start=ARIDITY_WET_START,
                               dry_factor=DEFAULT_DRY_FACTOR),
                  sources=[dict(source)])
    record["artifact_id"] = canonical_id(record)
    return record


def aridity_record(path):
    """The record that a file holds, if it is a record of the aridity rule; None for any other file.

    A record of the rule that was changed after it was written is refused, with the reason.
    """
    from pysweb.swb.formulation import load_reference
    try:
        named = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(named, dict) or named.get("schema_version") != ARIDITY_REFERENCE_VERSION:
        return None
    return load_reference(path)


def fixes_cells(reference):
    """Whether a reference record fixes the cells of a calibration.

    A record derived from GSSM1km does, on the squares that gave its factor. A record of the aridity rule holds
    one factor for a place and fixes none.
    """
    return bool(reference.get("spatial_support"))


def check_frozen_support(reference, template, observed):
    """Refuse a calibration whose cells differ from those that a record of GSSM1km fixes."""
    if not fixes_cells(reference):
        return
    if not np.array_equal(np.asarray(observed, dtype=bool), frozen_mask(template, reference).values):
        raise ValueError("Calibration support differs from the frozen GSSM reference artifact")


def frozen_mask(template, reference):
    """Locate exactly the recorded complete GSSM cells, rejecting missing coverage."""
    template = spatial(template)
    result = xr.zeros_like(template, dtype=bool)
    for cell in reference["spatial_support"]["cells"]:
        x = np.flatnonzero(np.isclose(template.x.values, cell["longitude"], rtol=0, atol=1e-10))
        y = np.flatnonzero(np.isclose(template.y.values, cell["latitude"], rtol=0, atol=1e-10))
        if len(x) != 1 or len(y) != 1:
            raise ValueError("Prepared grid does not contain the frozen reference cells")
        result.values[y[0], x[0]] = True
    return result


def freeze_prepared_support(directory, reference_file):
    """Keep the agreed reference population; fail if any member loses valid forcing."""
    from pathlib import Path
    from pysweb.swb.formulation import load_reference
    from pysweb.io.provenance import atomic_netcdf, input_manifest, save_output_manifest
    path = Path(directory)/"development_support.nc"
    reference = load_reference(reference_file)
    if not fixes_cells(reference):
        # A record of the aridity rule names no cells: the prepared support stands as it is.
        return path
    with xr.open_dataset(path, decode_coords="all") as ds:
        existing = ds.development_support.load()
    selected = frozen_mask(existing, reference)
    if np.any(selected.values & ~existing.values.astype(bool)):
        raise ValueError("A frozen GSSM reference cell has incomplete development forcing or invalid soil")
    result = existing.copy(data=selected.values.astype("uint8"))
    result.attrs.update(reference_artifact_id=reference["artifact_id"],
        selection="Frozen complete GSSM cells; no candidate-dependent population change")
    atomic_netcdf(result, path)
    save_output_manifest(path, input_manifest(dict(reference_artifact_id=reference["artifact_id"]), [reference_file]))
    return path
