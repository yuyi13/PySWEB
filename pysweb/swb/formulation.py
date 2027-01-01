"""
Script: formulation.py
Objective: Define the versioned two-parameter SWB contract and reject incompatible calibrations.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-18
Last updated: 2027-01-01
Inputs: Fixed reference artifacts, model settings, calibration CSV files and site calibration records.
Outputs: Validated fixed settings, artifact identities, fitted coefficients and site adjustments.
Usage: import pysweb.swb.formulation
Dependencies: numpy, pandas; pysweb
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FORMULATION_VERSION = "swb-implicit-upstream-diffusivity-2p-v5"
TIME_INTEGRATION = "backward-euler-newton"
EXTRACTION_PROFILE = "gssm-wp-depth-blend-0-150-300mm-v1"
# These observation-derived scalars are independent of the integration scheme.
REFERENCE_COMPATIBLE_FORMULATIONS = {
    "swb-conservative-2p-v1", "swb-daily-conservative-2p-v2",
    "swb-daily-depth-extraction-2p-v3", "swb-implicit-depth-extraction-2p-v4", FORMULATION_VERSION}
REFERENCE_VERSION = "gssm-native-p01-p99-v1"
AVAILABLE_REFERENCE_VERSION = "gssm-native-p01-p99-support-v2"
PARAMETER_NAMES = ("diff_factor", "root_beta")
DEFAULT_ROOT_BETA = 0.96
# Diffusivity scale (mm) of a run without a calibration: 1,000 mm up to v4. Under the upstream law the
# calibration of values shared by all sites against station series (9 December 2026) selects 1,500 mm.
DEFAULT_DIFF_FACTOR = 1500.0
# Time scale of the supply limits on evaporation and root uptake (3 days up to v4). It is the default of the
# setting supply_tau_days of a run, which takes whole days (supply_timescale).
TAU_DAYS = 5.0
# Diffusivity at a layer interface: "upstream" takes it from the layer the diffusive
# flux leaves; "upper-layer" is the law of formulations up to v4, kept for comparison.
INTERFACE_DIFFUSIVITY = "upstream"
INTERFACE_DIFFUSIVITY_OPTIONS = ("upstream", "upper-layer")
# Column options beside the two-parameter contract. Absent or at their defaults, a run is formulation v5 unchanged.
# Extraction threshold of a run: "reference" scales the wilting point of the upper layers with a dry factor, that
# of the reference artifact or, without one, DEFAULT_DRY_FACTOR; "wilting-point" uses the hydraulic wilting point
# of every layer.
EXTRACTION_THRESHOLD_OPTIONS = ("reference", "wilting-point")
# Dry factor of a run without a reference artifact: the upper soil dries to half its wilting point. FAO-56 (Allen
# et al., 1998, Eq. 73) and AquaCrop take half the wilting point as the water content of the air-dry evaporating
# surface layer of 0.10 to 0.15 m. extraction_thresholds applies the factor in full down to 150 mm, by half from
# 150 to 300 mm and not below, which gives 0.5, 0.5, 0.75, 1 and 1 times the wilting point in the layers that end
# at 50, 150, 300, 600 and 1000 mm (Yi Yu, 28 December 2026). Until that day a run without an artifact took the
# wilting point (factor 1, identity "physical-unadjusted").
DEFAULT_DRY_FACTOR = 0.5
DEFAULT_REFERENCE_ID = "half-wilting-point-v1"
# Dry factor from the aridity of a place, the default dry bound of the workflows (Yi Yu, 28 December 2026). The
# aridity index is the mean annual precipitation over the reference evapotranspiration. Up to an index of
# ARIDITY_DRY_END the upper soil dries to half its wilting point (DEFAULT_DRY_FACTOR); from ARIDITY_WET_START the
# wilting point stands (factor 1); between the two the factor rises in a straight line. Both indices were read
# from the factors that GSSM1km gives at 322 stations: median 0.45 below an index of 0.4 and 1.00 from 0.5. The
# rule sets the one dry factor of a run; extraction_thresholds applies it by depth as it applies any factor.
ARIDITY_DRY_END = 0.4
ARIDITY_WET_START = 0.5
ARIDITY_REFERENCE_VERSION = "aridity-rule-v1"
# The factor of the rule is rounded to this many decimals, and a record may differ from it by the tolerance: the
# last digits of a product and a sum depend on the processor, and a record has to pass from one machine to another.
ARIDITY_FACTOR_DECIMALS = 10
ARIDITY_FACTOR_TOLERANCE = 1e-9
# Diffusivity scale: "fixed" is the scalar diff_factor; "retention-curve" takes the length of each column from
# its own retention curve (retention_length).
DIFFUSIVITY_SCALE_OPTIONS = ("fixed", "retention-curve")
# A site calibration holds two storage bounds fitted for one site against its own observations. A version-1
# record scales the hydraulic wilting point of every layer. A version-2 record names the base of its extraction
# threshold in extraction_threshold_base, one of EXTRACTION_THRESHOLD_OPTIONS; "reference" scales the threshold
# of the reference run (the wilting point times the dry factor of the reference artifact in the upper layers).
SITE_CALIBRATION_VERSION = "site-storage-bounds-v2"
SITE_CALIBRATION_VERSIONS = ("site-storage-bounds-v1", SITE_CALIBRATION_VERSION)
# A six-value site calibration (version 3) holds, for one site, the two storage bounds of a version-2 record and
# four further values: the root distribution coefficient, the supply timescale in whole days, the diffusivity
# length scale as a value in mm, which goes with the fixed scale, and the drainage slope. The gridded run and the
# rerun of a collection apply it. Records of versions 1 and 2 are read as before.
SITE_PARAMETERS_VERSION = "site-parameters-v3"
SITE_PARAMETERS = ("root_beta", "supply_tau_days", "diff_factor", "drainage_slope")
# The root distribution of the solver takes a coefficient in this range. A drainage slope lies between no gravity
# drainage (0) and the conductivity of the lowest layer (1).
ROOT_BETA_BOUNDS = (0.9, 0.995)
DRAINAGE_SLOPE_BOUNDS = (0.0, 1.0)
POROSITY_FACTOR_BOUNDS = (0.5, 2.0)
EXTRACTION_FACTOR_BOUNDS = (0.0, 1.5)
# An adjusted porosity stays this far above field capacity and below this ceiling.
POROSITY_MARGIN = 0.01
POROSITY_CEILING = 0.95
# Field capacity is the water content at 33 kPa; 1 kPa is 101.97 mm of water.
RETENTION_PRESSURE_MM = 33. * 101.97
LEGACY_KEYS = {"sm_max_factor", "sm_min_factor", "sm_max_bounds", "sm_min_bounds",
               "sm_min_bound", "sm_max_bound", "sm_min_relax_tau_days",
               "sm_min_relax_trigger_factor", "sm_min_factor_max_depth_mm",
               "rhs_diffusion_enabled", "rhs_diffusion_limiter_enabled",
               "rhs_diffusion_abs_cap_mm_day", "max_substep_days", "hydraulic_cfl"}


def reject_legacy(settings):
    keys = LEGACY_KEYS.intersection(settings)
    if keys:
        raise ValueError(f"Incompatible legacy SWB settings {sorted(keys)}; remove them, "
                         "freeze a GSSM reference artifact and recalibrate diff_factor/root_beta.")


def canonical_id(record):
    payload = {k: v for k, v in record.items() if k != "artifact_id"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def aridity_dry_factor(aridity_index):
    """Dry factor of the upper soil from the aridity index of a place.

    Half the wilting point (0.5) up to an index of 0.4, a straight line to the wilting point (1) at an index of
    0.5, and the wilting point above.
    """
    if isinstance(aridity_index, bool) or not isinstance(aridity_index, (int, float, np.integer, np.floating)):
        raise ValueError("The aridity index is a number of 0 or more")
    index = float(aridity_index)
    if not np.isfinite(index) or index < 0:
        raise ValueError("The aridity index is a number of 0 or more")
    # Two plain steps and a rounding give the same factor on every machine.
    slope = (1. - DEFAULT_DRY_FACTOR) / (ARIDITY_WET_START - ARIDITY_DRY_END)
    factor = round(DEFAULT_DRY_FACTOR + slope * (index - ARIDITY_DRY_END), ARIDITY_FACTOR_DECIMALS)
    return float(min(1., max(DEFAULT_DRY_FACTOR, factor)))


def _checked_aridity_reference(record):
    """A record of the aridity rule: unchanged since it was written, and of the rule that this package holds."""
    if record.get("artifact_id") != canonical_id(record):
        raise ValueError("Incompatible or modified reference record of the aridity rule")
    if record.get("formulation_version") not in REFERENCE_COMPATIBLE_FORMULATIONS:
        raise ValueError("Reference formulation version differs; derive a new reference")
    aridity = record.get("aridity") or {}
    rule = (aridity.get("dry_end"), aridity.get("wet_start"), aridity.get("dry_factor"))
    if rule != (ARIDITY_DRY_END, ARIDITY_WET_START, DEFAULT_DRY_FACTOR):
        raise ValueError("The record follows another aridity rule than this package holds; write a new record")
    stored = record.get("dry_reference_factor")
    if (isinstance(stored, bool) or not isinstance(stored, (int, float))
            or abs(stored - aridity_dry_factor(aridity.get("index"))) > ARIDITY_FACTOR_TOLERANCE
            or record.get("wet_reference_factor") != 1.):
        raise ValueError("The factors of the record do not follow from its aridity index")
    if not record.get("sources"):
        raise ValueError("Reference artifact missing sources")
    return record


def load_reference(path):
    """Load an immutable reference; source support and derivation are part of its hash."""
    if path is None:
        # No artifact: the default dry factor, under an identity of its own.
        return dict(artifact_id=DEFAULT_REFERENCE_ID, dry_reference_factor=DEFAULT_DRY_FACTOR, wet_reference_factor=1.)
    record = json.loads(Path(path).read_text())
    if record.get("schema_version") == ARIDITY_REFERENCE_VERSION:
        return _checked_aridity_reference(record)
    if (record.get("schema_version") not in {REFERENCE_VERSION, AVAILABLE_REFERENCE_VERSION}
            or record.get("artifact_id") != canonical_id(record)):
        raise ValueError("Incompatible or modified GSSM reference artifact")
    if record.get("formulation_version") not in REFERENCE_COMPATIBLE_FORMULATIONS:
        raise ValueError("Reference formulation version differs; derive a new reference")
    dry, wet = record["dry_reference_factor"], record["wet_reference_factor"]
    if not (np.isfinite(dry) and 0 <= dry <= 1 and np.isfinite(wet) and wet >= 1):
        raise ValueError("Invalid fixed GSSM reference scalars")
    for key in ("climatology", "spatial_support", "hydraulic_support", "sources"):
        if not record.get(key):
            raise ValueError(f"Reference artifact missing {key}")
    if record["schema_version"] == AVAILABLE_REFERENCE_VERSION:
        selection = record.get("support_selection", {})
        if (selection.get("policy_version") not in ("available-native-cells-v1", "available-native-cells-v2",
                                                   "available-native-cells-v3")
                or not selection.get("candidate_cells")
                or not selection.get("retained_cell_count")):
            raise ValueError("Reference artifact missing available-cell support selection")
    return record


def settings_identity(reference_file=None, *, max_root_depth=1000., drainage_slope=.5,
                      drainage_upper_limit=25., drainage_lower_limit=0., supply_tau_days=TAU_DAYS):
    reference = load_reference(reference_file)
    # The supply timescale of the run, in whole days; with the default the identity is the one it was.
    return dict(formulation_version=FORMULATION_VERSION, tau_days=float(supply_timescale(supply_tau_days)),
                interface_diffusivity=INTERFACE_DIFFUSIVITY,
                extraction_threshold_profile=EXTRACTION_PROFILE,
                physical_upper_bound="hydraulic_porosity",
                time_integration=TIME_INTEGRATION, time_step_days=1.,
                reference_artifact_id=reference["artifact_id"],
                max_root_depth_mm=float(max_root_depth), drainage_slope=float(drainage_slope),
                drainage_upper_limit=float(drainage_upper_limit), drainage_lower_limit=float(drainage_lower_limit))


def reference_properties(reference_file=None):
    record = load_reference(reference_file)
    return {k: float(record[k]) for k in ("dry_reference_factor", "wet_reference_factor")}


def extraction_thresholds(wilting_point, bottoms_mm, dry_factor):
    """Transfer the surface dry ratio by depth, without changing hydraulic WP.

    Full adjustment applies through 150 mm, half adjustment from 150 to 300 mm,
    and none below 300 mm. Layers crossing these boundaries use thickness-
    weighted adjustment, preserving the same depth rule on other layer grids.
    """
    wp = np.asarray(wilting_point, dtype=float)
    bottoms = np.asarray(bottoms_mm, dtype=float)
    if (wp.ndim != 1 or not len(wp) or wp.shape != bottoms.shape
            or not np.isfinite(wp).all() or np.any(wp < 0)
            or not np.isfinite(bottoms).all() or np.any(np.diff(np.r_[0., bottoms]) <= 0)
            or not np.isfinite(dry_factor) or not 0 <= dry_factor <= 1):
        raise ValueError("Invalid depth-dependent extraction threshold inputs")
    tops = np.r_[0., bottoms[:-1]]
    full = np.maximum(0., np.minimum(bottoms, 150.) - tops)
    half = np.maximum(0., np.minimum(bottoms, 300.) - np.maximum(tops, 150.))
    weight = (full + .5 * half) / (bottoms - tops)
    return wp * (1. - (1. - dry_factor) * weight)


def retention_length(porosity, field_capacity, b_coefficient, thickness):
    """Diffusivity length scale of a column from its retention curve (mm).

    With the Campbell curve psi = psi_e S^-b through field capacity at 33 kPa, D = K dpsi/dtheta equals
    (b psi_e / theta_s) Ksat S^(b+2), so b psi_e / theta_s takes the place of the scalar diff_factor.
    The column value is the thickness-weighted mean over the layers (first axis).
    """
    porosity, field_capacity = np.asarray(porosity, dtype=float), np.asarray(field_capacity, dtype=float)
    b = np.asarray(b_coefficient, dtype=float)
    entry = RETENTION_PRESSURE_MM * np.power(field_capacity / porosity, b)
    return np.average(b * entry / porosity, axis=0, weights=np.asarray(thickness, dtype=float))


def adjusted_porosity(porosity, field_capacity, factor):
    """Porosity of every layer times a site factor, kept above field capacity and below the ceiling.

    A mapped porosity that already lies outside these limits keeps its mapped value at that limit, so a
    factor never makes a valid column invalid. Conductivity parameters stay as mapped.
    """
    porosity, field_capacity = np.asarray(porosity, dtype=float), np.asarray(field_capacity, dtype=float)
    lower = np.minimum(field_capacity + POROSITY_MARGIN, porosity)
    upper = np.maximum(POROSITY_CEILING, porosity)
    return np.clip(porosity * factor, lower, upper)


def adjusted_threshold(threshold, porosity, factor):
    """Extraction threshold of every layer times a site factor, kept below the porosity in use."""
    return np.minimum(np.asarray(threshold, dtype=float) * factor, .999 * np.asarray(porosity, dtype=float))


def validate_column_options(porosity_factor=1., extraction_threshold_factor=1., diffusivity_scale="fixed"):
    """Reject site adjustments outside the supported ranges."""
    low, high = POROSITY_FACTOR_BOUNDS
    if not (np.isfinite(porosity_factor) and low <= porosity_factor <= high):
        raise ValueError(f"porosity_factor must lie between {low} and {high}")
    low, high = EXTRACTION_FACTOR_BOUNDS
    if not (np.isfinite(extraction_threshold_factor) and low <= extraction_threshold_factor <= high):
        raise ValueError(f"extraction_threshold_factor must lie between {low} and {high}")
    if diffusivity_scale not in DIFFUSIVITY_SCALE_OPTIONS:
        raise ValueError(f"diffusivity_scale must be one of {DIFFUSIVITY_SCALE_OPTIONS}")


def supply_timescale(value):
    """The supply timescale as a whole number of days of 1 or more; anything else is refused.

    The setting counts days, so it may be written as 5 or as 5.0. A fraction, zero, a negative number, a value
    that is no finite number, a truth value and a text are refused, and so is a number above 2**53, beyond which a
    number with a decimal point cannot state every whole day.
    """
    whole = isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and bool(np.isfinite(value)) and float(value).is_integer())
    if isinstance(value, (bool, np.bool_)) or not whole or not 1 <= value <= 2 ** 53:
        raise ValueError("supply_tau_days must be a whole number of days of 1 or more")
    return int(value)


def supply_timescale_option(text):
    """The supply timescale as the value of an option on a command line: digits, with or without `.0` behind them."""
    try:
        if not re.fullmatch(r"[0-9]+(\.0*)?", text):
            raise ValueError(text)
        return supply_timescale(int(text.split(".")[0]))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is no whole number of days of 1 or more") from None


def _real(value):
    """A number as a float. A truth value, a text, nothing and a whole number beyond the range of a float give NaN."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return float("nan")
    try:
        return float(value)
    except OverflowError:
        return float("nan")


def validate_site_parameters(root_beta, supply_tau_days, diff_factor, drainage_slope):
    """Check the four further values of a six-value site calibration and return them.

    The root coefficient lies in the range that the root distribution of the solver takes, the supply timescale is
    a whole number of days of 1 or more, the diffusivity length lies above 0 mm, and the drainage slope lies between
    0 (no gravity drainage) and 1.
    """
    beta, length, slope = (_real(value) for value in (root_beta, diff_factor, drainage_slope))
    low, high = ROOT_BETA_BOUNDS
    if not (np.isfinite(beta) and low <= beta <= high):
        raise ValueError(f"root_beta must lie between {low} and {high}")
    days = supply_timescale(supply_tau_days)
    if not (np.isfinite(length) and length > 0):
        raise ValueError("diff_factor must be a length above 0 mm")
    low, high = DRAINAGE_SLOPE_BOUNDS
    if not (np.isfinite(slope) and low <= slope <= high):
        raise ValueError(f"drainage_slope must lie between {low:g} and {high:g}")
    # A slope written as -0.0 is the slope 0: one value and one identity of the run.
    return dict(root_beta=beta, supply_tau_days=days, diff_factor=length, drainage_slope=slope + 0.)


def six_values(record):
    """Whether a site calibration record, as load_site_calibration returns it, holds six values (version 3)."""
    return record.get("schema_version") == SITE_PARAMETERS_VERSION


def states_six_values(path):
    """Whether a file states the version of a six-value site calibration record. A file that cannot be read states none."""
    try:
        content = json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return False
    return isinstance(content, dict) and content.get("schema_version") == SITE_PARAMETERS_VERSION


def six_values_elsewhere(where):
    """The words with which a place that writes a default and a calibrated scenario side by side stops a six-value record.

    Such a product states the settings of each scenario by a list of attributes without the drainage slope, and its
    checks compare the two bounds of a record. The gridded run and the rerun of a collection apply six values.
    """
    return (f"{where} takes site calibration records of versions 1 and 2. A six-value record ({SITE_PARAMETERS_VERSION}) "
            "is applied by `pysweb swb-run` and `pysweb collection-rerun`")


def load_site_calibration(path):
    """Read a site calibration record: two storage bounds of one site, the base of its extraction threshold
    and the rule of its diffusivity scale.

    The record is a JSON object with schema_version, formulation_version, site, porosity_factor,
    extraction_threshold_factor and diffusivity_scale, and it names its own content in artifact_id. The
    factors apply to every layer of every column of the site. A version-2 record names the base of the
    extraction threshold in extraction_threshold_base: "reference" multiplies the threshold of the reference
    run, which carries the dry factor of the reference artifact in the upper layers, and "wilting-point" the
    hydraulic wilting point of every layer. A version-1 record states no base and has the wilting-point base.
    Further keys (the fitting period, the observations, the objective) are kept as provenance. An optional key
    precipitation (product, effective_rainfall) names the rain input of the fit, because a fitted bound belongs
    to the site under one rain input.

    A version-3 record (SITE_PARAMETERS_VERSION) holds six values: the two factors with their base, as a
    version-2 record, and root_beta, supply_tau_days (whole days), diff_factor (the diffusivity length in mm)
    and drainage_slope. Its length goes with the fixed scale, so it states no diffusivity_scale or "fixed". The
    four further values are returned with the others. A record of version 1 or 2 that states one of them is
    refused, because the value would go unread.
    """
    record = json.loads(Path(path).read_text())
    version = record.get("schema_version")
    if (version not in (*SITE_CALIBRATION_VERSIONS, SITE_PARAMETERS_VERSION)
            or record.get("artifact_id") != canonical_id(record)):
        raise ValueError("Incompatible or modified site calibration record")
    if record.get("formulation_version") != FORMULATION_VERSION:
        raise ValueError("Site calibration formulation version differs; fit the site again")
    if not record.get("site"):
        raise ValueError("Site calibration record names no site")
    if version == SITE_CALIBRATION_VERSIONS[0]:
        # The schema fixes the base of a version-1 record, so a stated base would go unread.
        if "extraction_threshold_base" in record:
            raise ValueError("A version-1 site calibration record cannot state extraction_threshold_base")
        base = "wilting-point"
    else:
        base = record.get("extraction_threshold_base")
        if base not in EXTRACTION_THRESHOLD_OPTIONS:
            raise ValueError(f"extraction_threshold_base must be one of {EXTRACTION_THRESHOLD_OPTIONS}")
    further = {}
    if version == SITE_PARAMETERS_VERSION:
        # The length of a six-value record goes with the fixed scale; another stated scale would contradict it.
        if record.get("diffusivity_scale", "fixed") != "fixed":
            raise ValueError("A version-3 site calibration record states its diffusivity length in diff_factor, which "
                             "goes with the fixed scale: leave diffusivity_scale out or state fixed")
        numbers = ("porosity_factor", "extraction_threshold_factor", *SITE_PARAMETERS)
        missing = [key for key in numbers
                   if isinstance(record.get(key), bool) or not isinstance(record.get(key), (int, float))]
        if missing:
            raise ValueError("A version-3 site calibration record states each of its six values as a number; "
                             f"without one: {', '.join(missing)}")
        further = validate_site_parameters(**{key: record[key] for key in SITE_PARAMETERS})
        scale, real = "fixed", _real
    else:
        # These versions hold two bounds, so one of the four further values would go unread.
        stray = [key for key in SITE_PARAMETERS if key in record]
        if stray:
            raise ValueError(f"A site calibration record of {version} cannot state {', '.join(stray)}; "
                             f"a record of {SITE_PARAMETERS_VERSION} holds these values")
        scale, real = record["diffusivity_scale"], float
    values = dict(porosity_factor=real(record["porosity_factor"]),
                  extraction_threshold_factor=real(record["extraction_threshold_factor"]),
                  diffusivity_scale=scale)
    validate_column_options(**values)
    # The rain input under which the site was fitted, when the record states it; the site workflow checks it.
    return dict(values, artifact_id=record["artifact_id"], site=record["site"], precipitation=record.get("precipitation"),
                extraction_threshold_base=base, schema_version=version, **further)


def load_calibration(path, reference_file=None, **fixed_settings):
    """Never reinterpret a four-parameter or unversioned fit as the revised model."""
    # The daily trajectory can distinguish neighbouring float64 coefficients.
    # Preserve exactly the values written by calibration's 17-digit CSV export.
    table = pd.read_csv(path, float_precision="round_trip")
    reject_legacy(table.columns)
    if len(table) != 1:
        raise ValueError("Calibration CSV must contain exactly one parameter row")
    row = table.iloc[0]
    for key, expected in settings_identity(reference_file, **fixed_settings).items():
        if key not in row or (str(row[key]) != expected if isinstance(expected, str)
                              else not np.isclose(float(row[key]), expected, rtol=0, atol=1e-15)):
            raise ValueError(f"Incompatible calibration {key}; recalibration is required")
    values = {key: float(row[key]) for key in PARAMETER_NAMES}
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite calibrated parameter")
    if not (10 <= values["diff_factor"] <= 10000 and .9 <= values["root_beta"] <= .995):
        raise ValueError("Calibrated parameters outside the supported bounds")
    return values


BASE_BUDGET_NAMES = ("infiltration", "actual_et", "actual_evaporation", "actual_transpiration",
                    "requested_evaporation", "requested_transpiration", "unmet_evaporation",
                    "unmet_transpiration", "drainage", "overflow", "storage_adjustment",
                    "storage_change", "balance_residual", "substeps")


def budget_names(layers):
    return (BASE_BUDGET_NAMES
            + tuple(f"interface_flux_{i+1}" for i in range(layers-1))
            + tuple(f"transpiration_layer_{i+1}" for i in range(layers))
            + tuple(f"layer_residual_{i+1}" for i in range(layers))
            + tuple(f"below_wp_days_layer_{i+1}" for i in range(layers))
            + tuple(f"below_reference_days_layer_{i+1}" for i in range(layers))
            + tuple(f"above_reference_days_layer_{i+1}" for i in range(min(2, layers))))
