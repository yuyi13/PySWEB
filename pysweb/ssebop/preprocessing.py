"""
Script: preprocessing.py
Objective: Apply configured Landsat restrictions and independently gated L7 gap filling.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2026-12-11
Inputs: Immutable scene records, raw QA-bearing rasters, optical masks and acceptance rules.
Outputs: Physical L7 bands, per-band provenance and identity-bound validation receipts.
Usage: from pysweb.ssebop.preprocessing import prepare_l7, select_scenes
Dependencies: numpy, pandas, rasterio, rioxarray, xarray, pysweb
"""
from math import isfinite
from numbers import Real
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import rioxarray  # noqa: F401  (registers the .rio accessor that prepare_l7 uses)
import xarray as xr
from pysweb.io.provenance import atomic_json, atomic_netcdf, input_manifest, sha256
from pysweb.ssebop.gapfill import (local_linear_gapfill, similar_pixel_gapfill, stripe_interpolation,
                                   SPATIAL_PROVENANCE)
from pysweb.ssebop.quality import (convert_landsat_reflectance, landsat_c2_qa_mask,
                                   landsat_c2_l2_bands, validate_cross_sensor)

# Physical limits of LST (K) and of red and NIR surface reflectance for accepted estimates.
BAND_LIMITS = ((200, 370), (-.2, 1.6), (-.2, 1.6))
# The scan-line corrector of Landsat 7 failed on this date; earlier scenes have no scan gaps.
SLC_FAILURE = "2003-05-31"


def validate_thermal_screen(limits):
    """Check the eight numeric settings of the optional site thermal screen."""
    margins = {"median_below_K", "median_above_K", "pixel_below_K", "pixel_above_K"}
    required = margins | {"pixel_minimum_K", "pixel_maximum_K", "maximum_failed_share", "minimum_pixels"}
    if not isinstance(limits, dict) or set(limits) != required:
        raise ValueError(f"thermal_screen requires exactly these keys: {sorted(required)}")
    for key, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"thermal_screen.{key} must be a finite number")
    if any(limits[key] <= 0 for key in margins):
        raise ValueError("thermal_screen median and pixel margins must be positive")
    if limits["pixel_minimum_K"] >= limits["pixel_maximum_K"]:
        raise ValueError("thermal_screen.pixel_minimum_K must be below pixel_maximum_K")
    if not 0 < limits["maximum_failed_share"] < 1:
        raise ValueError("thermal_screen.maximum_failed_share must be strictly between 0 and 1")
    if limits["minimum_pixels"] < 1:
        raise ValueError("thermal_screen.minimum_pixels must be at least 1")


def screen_thermal_scenes(records, tmax, limits):
    """Judge whole Landsat 5/7 scenes against absolute and daily air-temperature limits."""
    validate_thermal_screen(limits)
    daily = tmax.set_axis(pd.DatetimeIndex(tmax.index).normalize())
    results = []
    for record in records:
        sensor = record["sensor"]
        if sensor not in ("LT05", "LE07"):
            continue
        with rasterio.open(record["file"]) as src:
            bands = [src.descriptions.index(name) + 1 for name in ("ST_B6", "QA_PIXEL", "QA_RADSAT")]
            st, qa, radsat = src.read(bands)
        valid = landsat_c2_qa_mask(qa, radsat, sensor=sensor) & (st > 0)
        temperature = st[valid] * 0.00341802 + 149.0
        pixels = temperature.size
        air = daily.get(pd.Timestamp(record["date"]).normalize())
        air = float(air) if pd.notna(air) and isfinite(air) else None
        low, high = limits["pixel_minimum_K"], limits["pixel_maximum_K"]
        if air is not None:
            low = max(low, air - limits["pixel_below_K"])
            high = min(high, air + limits["pixel_above_K"])
        median = float(np.median(temperature)) if pixels else None
        failed = float(np.mean((temperature < low) | (temperature > high))) if pixels else None
        reason = None
        passed = True
        if pixels < limits["minimum_pixels"]:
            reason = "too few pixels to judge"
        elif air is not None and median - air < -limits["median_below_K"]:
            passed, reason = False, "median below limit"
        elif air is not None and median - air > limits["median_above_K"]:
            passed, reason = False, "median above limit"
        elif failed > limits["maximum_failed_share"]:
            passed, reason = False, "failed pixel share"
        results.append(dict(scene_id=record["scene_id"], sensor=sensor, date=record["date"],
                            file=str(record["file"]), pixels=pixels, median_K=median, tmax_K=air,
                            low_K=low, high_K=high, failed_share=failed, passed=passed, reason=reason))
    return results


def select_scenes(records, sensors, start, end, *, sensor_windows=None, wrs=None):
    """Select immutable products, then resolve same-day ties by cloud cover/id."""
    result = []
    ids = set()
    for record in records:
        required = {"scene_id", "sensor", "date", "path", "row", "cloud_cover", "file"}
        if required-set(record):
            raise ValueError(f"Scene record lacks {sorted(required-set(record))}")
        if record["scene_id"] in ids:
            raise ValueError("Duplicate scene identifier")
        ids.add(record["scene_id"])
        date = pd.Timestamp(record["date"])
        if record["sensor"] not in sensors or not pd.Timestamp(start) <= date <= pd.Timestamp(end):
            continue
        if wrs and (int(record["path"]), int(record["row"])) != tuple(wrs):
            continue
        if record["sensor"] in (sensor_windows or {}):
            first, last = sensor_windows[record["sensor"]]
            if not pd.Timestamp(first) <= date <= pd.Timestamp(last):
                continue
        if not np.isfinite(record["cloud_cover"]):
            raise ValueError("Finite cloud cover required for deterministic selection")
        result.append(record)
    selected = {}
    for record in sorted(result, key=lambda r: (r["date"], r["cloud_cover"], r["scene_id"])):
        selected.setdefault(str(pd.Timestamp(record["date"]).date()), record)
    return list(selected.values())


def donors_for(target, records, *, start, end, max_days=64, max_donors=5, sensors=("LE07",), boundary=None):
    """Donor scenes of one Landsat 7 target, nearest in time first.

    Donors share the path and row of the target and lie within ``max_days``.
    ``sensors`` names the missions that may donate; at equal distance a
    mission without scan gaps comes before Landsat 7. With ``boundary`` (the
    end of the development period) a donor must lie on the same side of the
    boundary as its target, so no estimate crosses it.
    """
    if target["sensor"] != "LE07" or not pd.Timestamp(start) <= pd.Timestamp(target["date"]) <= pd.Timestamp(end):
        raise ValueError("L7 target outside approved development window")
    if max_days < 1 or max_donors < 1:
        raise ValueError("Positive donor limits required")
    sensors = tuple(sensors)
    if not sensors or set(sensors) - {"LT05", "LE07", "LC08", "LC09"}:
        raise ValueError("Donor sensors must be chosen from LT05, LE07, LC08, LC09")
    date = pd.Timestamp(target["date"])
    side = None if boundary is None else date <= pd.Timestamp(boundary)
    donors = [r for r in records if r["sensor"] in sensors and r["scene_id"] != target["scene_id"]
        and (r["path"], r["row"]) == (target["path"], target["row"])
        and pd.Timestamp(start) <= pd.Timestamp(r["date"]) <= pd.Timestamp(end)
        and abs((pd.Timestamp(r["date"])-date).days) <= max_days
        and (side is None or (pd.Timestamp(r["date"]) <= pd.Timestamp(boundary)) == side)]
    return sorted(donors, key=lambda r: (abs((pd.Timestamp(r["date"])-date).days), r["sensor"] == "LE07",
                                         r["cloud_cover"], r["scene_id"]))[:max_donors]


def _transform_in(crs, transform, target_crs):
    """Affine of a raster as seen in ``target_crs``, or None when the two grids cannot be compared exactly.

    The northern and southern definitions of one UTM zone (EPSG:326zz and
    EPSG:327zz) describe the same projection and differ only by the false
    northing of 10,000,000 m. Scenes of one path and row in the southern
    hemisphere are delivered under either code, so the offset is applied
    here; no pixel is resampled.
    """
    if crs == target_crs:
        return transform
    source, target = crs.to_epsg(), target_crs.to_epsg()
    if source and target and {source//100, target//100} == {326, 327} and source % 100 == target % 100:
        shift = 1e7 if target//100 == 327 else -1e7
        return transform.__class__(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f+shift)
    return None


def _read(record, template=None, crop_size=None, *, cross_sensor="none", lst_limits=None):
    """Read original bands only; exact integer-pixel windows align native donors."""
    sensor = record.get("sensor", "LE07")
    with rasterio.open(record["file"]) as src:
        names = {name: i+1 for i, name in enumerate(src.descriptions)}
        required = [*landsat_c2_l2_bands(sensor), "QA_PIXEL", "QA_RADSAT"]
        if not set(required) <= set(names):
            raise ValueError("L7 preprocessing requires named raw C2 bands and QA")
        window = None
        if template is not None:
            placed = _transform_in(src.crs, src.transform, template["crs"])
            if placed is None or not np.allclose(tuple(placed)[:2]+tuple(placed)[3:5],
                    tuple(template["transform"])[:2]+tuple(template["transform"])[3:5], atol=1e-9, rtol=0):
                raise ValueError("L7 donors must share source CRS and pixel basis")
            col, row = ~placed * (template["transform"].c, template["transform"].f)
            if not np.allclose([col, row], np.rint([col, row]), atol=1e-6, rtol=0):
                raise ValueError("L7 donor native grids are not congruent")
            window = Window(round(col), round(row), template["width"], template["height"])
        elif crop_size:
            width, height = min(crop_size, src.width), min(crop_size, src.height)
            window = Window((src.width-width)//2, (src.height-height)//2, width, height)
        raw = src.read([names[n] for n in required], window=window, boundless=window is not None, fill_value=0)
        profile = dict(crs=src.crs, transform=src.window_transform(window) if window else src.transform,
                       width=raw.shape[2], height=raw.shape[1])
        st, red, nir, qa, saturation = raw
    valid = landsat_c2_qa_mask(qa, saturation, sensor=sensor) & (st > 0) & (red > 0) & (nir > 0)
    scaled_red, scaled_nir = convert_landsat_reflectance(red*.0000275-.2, nir*.0000275-.2, sensor, cross_sensor)
    values = np.array([st*.00341802+149, scaled_red, scaled_nir])
    if lst_limits is not None:
        low, high = lst_limits
        valid &= (values[0] >= low) & (values[0] <= high)
    values[:, ~valid] = np.nan
    if sensor != "LE07":
        # A donor of another mission has no scan gaps and no gap mask.
        return values, np.zeros(valid.shape, dtype=bool), profile
    # Masked QA zeros cannot distinguish scan gaps from source footprint edges.
    with rasterio.open(record["gap_mask_file"]) as src:
        if src.crs != profile["crs"]:
            raise ValueError("Optical support mask CRS differs")
        col, row = ~src.transform * (profile["transform"].c, profile["transform"].f)
        if not np.allclose([col, row], np.rint([col, row]), atol=1e-6, rtol=0) or not np.allclose(
                [src.transform.a, src.transform.b, src.transform.d, src.transform.e],
                [profile["transform"].a, profile["transform"].b, profile["transform"].d, profile["transform"].e], atol=1e-9, rtol=0):
            raise ValueError("Optical support mask grid differs")
        masks = src.read([1, 2], window=Window(round(col), round(row), profile["width"], profile["height"]), boundless=True, fill_value=0)
    gaps = (masks[0] == 1) & (masks[1] == 1) & (red == 0) & (nir == 0)
    return values, gaps, profile


def _ndvi(values):
    denominator = values[1]+values[2]
    result = np.divide(values[2]-values[1], denominator, out=np.full(denominator.shape, np.nan), where=np.abs(denominator) > 1e-8)
    return np.where((result >= -1) & (result <= 1), result, np.nan)


def consistent_donors(primary, donors, maximum_sd_K, *, min_common=144):
    """Flag donors whose LST is radiometrically consistent with the target.

    The standard deviation of the LST difference over the common pixels must
    not exceed ``maximum_sd_K``. Scenes with corrupt thermal data have passed
    the quality flags (seen in Landsat 5 scenes of 2001 and 2002), and one
    such donor spoils every estimate drawn from it.
    """
    flags = []
    for donor in donors:
        common = np.isfinite(primary[0]) & np.isfinite(donor[0])
        flags.append(bool(common.sum() >= min_common
                          and float(np.std(primary[0][common]-donor[0][common])) <= maximum_sd_K))
    return flags


def fill_bands(primary, donors, gaps, *, min_common=144, max_window=31, method="local_linear",
               min_similar=20, threshold=0.4, spatial_max_run=0, donor_lst_sd_max_K=None,
               ndvi_sign_guard=False):
    """Fill LST, red and NIR of the eligible gap pixels and return one result per band.

    ``method`` is "local_linear" (each band matched to each donor by local
    regression) or "similar_pixel" (all bands of a pixel estimated together
    from similar pixels of one donor). ``donor_lst_sd_max_K`` rejects
    inconsistent donors; a rejected donor keeps its index and fills nothing.
    With ``spatial_max_run`` above zero, gap pixels that no donor filled are
    interpolated across the stripe inside the scene when the run of missing
    rows is at most that long; they carry the provenance value
    ``SPATIAL_PROVENANCE`` and method 4. Other holes remain missing.

    ``ndvi_sign_guard`` (similar pixels only) withdraws a filled pixel whose
    NDVI is negative where the NDVI of its donor is not: the retrieval reads a
    negative NDVI as open water, and an estimate may not create that signal.
    A withdrawn pixel loses all three bands before the interpolation inside
    the scene, which may fill it from its neighbours; the count is returned
    as ``ndvi_sign_withdrawn``.
    """
    if method not in ("local_linear", "similar_pixel"):
        raise ValueError("Gap-fill method must be local_linear or similar_pixel")
    if ndvi_sign_guard and method != "similar_pixel":
        # Local linear matching may take red and NIR of one pixel from different donors.
        raise ValueError("The NDVI sign guard requires the similar_pixel method")
    donors = [np.asarray(d, dtype=np.float64) for d in donors]
    rejected = []
    if donor_lst_sd_max_K is not None:
        flags = consistent_donors(primary, donors, donor_lst_sd_max_K, min_common=min_common)
        rejected = [number for number, fine in enumerate(flags) if not fine]
        donors = [d if fine else np.full(d.shape, np.nan) for d, fine in zip(donors, flags)]
    if method == "local_linear":
        results = [local_linear_gapfill(primary[b], (d[b] for d in donors), gaps,
            value_limits=limits, min_common=min_common, max_window=max_window)
            for b, limits in enumerate(BAND_LIMITS)]
    else:
        joint = similar_pixel_gapfill(primary, donors, gaps, min_similar=min_similar, max_window=max_window,
            threshold=threshold, min_common=min_common, value_limits=BAND_LIMITS)
        results = [dict(values=joint["values"][b], **{key: joint[key].copy() for key in
                        ("provenance", "window", "common_count", "method")}) for b in range(3)]
    withdrawn = np.zeros(gaps.shape, dtype=bool)
    if ndvi_sign_guard:
        # Almost all such pixels come from the fallback estimate (donor value plus the mean change of the
        # window, band by band), which can push the NIR of a dark pixel below its red reflectance.
        values = np.array([r["values"] for r in results])
        number = results[1]["provenance"]
        shown_by_donor = np.zeros(gaps.shape, dtype=bool)
        for index, donor in enumerate(donors, start=2):
            shown_by_donor |= (number == index) & (_ndvi(donor) < 0)
        withdrawn = gaps & (number > 1) & (_ndvi(values) < 0) & ~shown_by_donor
        for result in results:
            result["values"][withdrawn] = np.nan
            for key in ("provenance", "window", "common_count", "method"):
                result[key][withdrawn] = 0
    if spatial_max_run:
        # Anchors are pixels that hold all three bands; a pixel is interpolated in all bands or in none.
        complete = np.all([np.isfinite(r["values"]) for r in results], axis=0)
        need = gaps & ~complete
        for b, result in enumerate(results):
            values, done = stripe_interpolation(np.where(complete, result["values"], np.nan), need, max_run=int(spatial_max_run))
            result["values"][done] = values[done]
            result["provenance"][done] = SPATIAL_PROVENANCE
            result["method"][done], result["window"][done], result["common_count"][done] = 4, 0, 0
    for b, result in enumerate(results):
        good = np.isfinite(primary[b])
        if not np.array_equal(result["values"][good], primary[b][good]) or np.any((result["provenance"] > 1) & ~gaps):
            raise ValueError("Gap-fill preservation/eligibility contract failed")
        result["rejected_donors"] = rejected
        result["ndvi_sign_withdrawn"] = int(withdrawn.sum())
    return results


def withheld_check(original, donors, gaps, rules, **options):
    # A reference pixel needs a defined NDVI as well; reflectance near zero gives none.
    eligible = np.isfinite(original).all(axis=0) & np.isfinite(_ndvi(original))
    withheld = np.roll(gaps, int(rules.get("stripe_shift_rows", 7)), axis=0) & eligible
    border = int(rules.get("border_pixels", 16))
    if border:
        withheld[:border] = withheld[-border:] = False
        withheld[:, :border] = withheld[:, -border:] = False
    primary = original.copy()
    primary[:, withheld] = np.nan
    results = fill_bands(primary, donors, withheld, **options)
    values = np.array([r["values"] for r in results])
    supported = withheld & np.isfinite(values).all(axis=0) & np.isfinite(_ndvi(values))
    dt, dv = values[0][supported]-original[0][supported], _ndvi(values)[supported]-_ndvi(original)[supported]
    n = len(dt)
    fraction = float(n/withheld.sum()) if withheld.any() else 0.
    rmse = float(np.sqrt(np.mean(dt**2))) if n else None
    bias = float(dt.mean()) if n else None
    ndvi_rmse = float(np.sqrt(np.mean(dv**2))) if n else None
    passed = n >= rules["min_scored_pixels"] and fraction >= rules["minimum_fill_fraction"] and rmse is not None and rmse <= rules["LST_RMSE_max_K"] and abs(bias) <= rules["LST_absolute_bias_max_K"] and ndvi_rmse <= rules["NDVI_RMSE_max"]
    return dict(passed=bool(passed), scored_pixels=n, fill_fraction=fraction,
        LST_RMSE_K=rmse, LST_bias_K=bias, NDVI_RMSE=ndvi_rmse)


def prepare_l7(records, output_dir, config, *, development_end, cross_sensor="none", lst_limits=None):
    """Validate first, then process original L7 inputs with full identity receipts."""
    validate_cross_sensor(cross_sensor)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    partition = config.get("partition", "development")
    if partition not in ("development", "both"):
        raise ValueError("Gap-fill partition must be development or both")
    if partition == "development" and pd.Timestamp(config["end"]) > pd.Timestamp(development_end):
        raise ValueError("Gap-fill donors cannot include holdout dates")
    inside = lambda r: pd.Timestamp(config["start"]) <= pd.Timestamp(r["date"]) <= pd.Timestamp(config["end"])
    selected = [r for r in records if r["sensor"] == "LE07" and inside(r)]
    if not selected:
        raise ValueError("No eligible L7 scenes")
    donor_sensors = tuple(config.get("donor_sensors", ["LE07"]))
    others = [r for r in records if r["sensor"] != "LE07" and r["sensor"] in donor_sensors and inside(r)]
    candidates = ([*selected] if "LE07" in donor_sensors else []) + others
    paths = [r[k] for r in selected for k in ("file", "gap_mask_file")] + [r["file"] for r in others]
    # The absent key is the historical identity for unconverted products.
    manifest = input_manifest(config, paths)
    if cross_sensor != "none":
        manifest["cross_sensor"] = cross_sensor
    if lst_limits is not None:
        manifest["lst_limits"] = {path: list(pair) for path, pair in lst_limits.items()}
    manifest["scene_records"] = selected
    if others:
        manifest["donor_records"] = others
    # Include catalogue identity: cloud ranking and dates can change donors even
    # when the files are unchanged.
    import hashlib
    import json
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    gate_path = output_dir/"validation.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    options = {k: config[k] for k in ("min_common", "max_window", "method", "min_similar", "threshold",
                                      "spatial_max_run", "donor_lst_sd_max_K", "ndvi_sign_guard") if k in config}
    donor_options = {k: config[k] for k in ("start", "end", "max_days", "max_donors") if k in config}
    if "donor_sensors" in config:
        donor_options["sensors"] = donor_sensors
    if partition == "both":
        # A target and its donors stay on one side of the development boundary.
        donor_options["boundary"] = development_end
    def read_scene(record, template=None, crop_size=None):
        pair = lst_limits.get(str(Path(record["file"]).resolve())) if lst_limits is not None else None
        return _read(record, template, crop_size, cross_sensor=cross_sensor, lst_limits=pair)

    rules = config["validation"]
    test_scene = rules.get("test_scene", "first_scorable")
    if test_scene not in ("first_scorable", "least_cloudy"):
        raise ValueError("Gap-fill validation test_scene must be first_scorable or least_cloudy")
    if gate.get("identity") != identity or not gate.get("passed"):
        checks = []
        for year in rules["years"]:
            for half in (0, 1):
                tested = [r for r in selected if pd.Timestamp(r["date"]).year == year and (pd.Timestamp(r["date"]).month-1)//6 == half]
                if not tested:
                    if rules.get("allow_missing_half_years"):
                        # Recorded as a failed check, so the counts required below still decide.
                        checks.append(dict(scene_id=None, year=year, date=None, donors=[], passed=False, missing_scene=True))
                        continue
                    raise ValueError("Missing prospectively required L7 validation scene")
                ranked = sorted(tested, key=lambda r: (r["cloud_cover"], r["date"], r["scene_id"]))
                # first_scorable: the least cloudy scene whose withheld stripes hold min_scored_pixels.
                # A snow-covered or mostly masked scene cannot be scored and says nothing about the fill,
                # so the next scene in the same order is tested. Scenes that can be scored are judged as
                # before; when none can, the least cloudy scene's failed check is recorded.
                if test_scene == "least_cloudy":
                    ranked = ranked[:1]
                first, skipped = None, []
                for target in ranked:
                    original, gaps, profile = read_scene(target, crop_size=rules.get("crop_pixels", 512))
                    donors = donors_for(target, candidates, **donor_options)
                    arrays = [read_scene(donor, profile)[0] for donor in donors]
                    check = dict(scene_id=target["scene_id"], year=year, date=target["date"],
                                 donors=[d["scene_id"] for d in donors],
                                 **withheld_check(original, arrays, gaps, rules, **options))
                    first = first or check
                    if check["scored_pixels"] >= rules["min_scored_pixels"]:
                        break
                    skipped.append(dict(scene_id=target["scene_id"], date=target["date"],
                                        scored_pixels=check["scored_pixels"]))
                else:
                    check, skipped = first, skipped[1:]
                if test_scene == "first_scorable":
                    check["unscorable_scenes_skipped"] = skipped
                checks.append(check)
        # A year without any scene cannot be tested; with allow_missing_half_years it does not block the site.
        years = [year for year in rules["years"] if not rules.get("allow_missing_half_years")
                 or any(c["year"] == year and not c.get("missing_scene") for c in checks)]
        passed = sum(c["passed"] for c in checks) >= rules["minimum_passed_scenes"] and all(
            any(c["passed"] and c["year"] == year for c in checks) for year in years)
        gate = dict(identity=identity, passed=passed, checks=checks, inputs=manifest)
        atomic_json(gate_path, gate)
    if not gate["passed"]:
        raise ValueError("L7 withholding acceptance failed; retrieval withheld")
    outputs = {}
    for target in selected:
        path = output_dir/(target["scene_id"].split("/")[-1]+".nc")
        receipt = path.with_suffix(".json")
        cached = json.loads(receipt.read_text()) if receipt.exists() else {}
        if cached.get("identity") == identity and path.exists() and cached.get("sha256") == sha256(path):
            outputs[str(Path(target["file"]).resolve())] = str(path)
            continue
        original, gaps, profile = read_scene(target)
        if config.get("skip_complete") and (not gaps.any() or pd.Timestamp(target["date"]) <= pd.Timestamp(SLC_FAILURE)):
            # A scene without scan gaps is read from its raw file. Before the scan-line corrector failed, the few
            # pixels without optical data inside the footprint are no scan gaps and stay missing.
            continue
        donors = donors_for(target, candidates, **donor_options)
        results = fill_bands(original, [read_scene(donor, profile)[0] for donor in donors],
                             gaps, **options)
        transform = profile["transform"]
        coords = dict(y=transform.f+(np.arange(profile["height"])+.5)*transform.e,
                      x=transform.c+(np.arange(profile["width"])+.5)*transform.a)
        ds = xr.Dataset(coords=coords)
        for b, name in enumerate(("lst_K", "red_reflectance", "nir_reflectance")):
            ds[name] = xr.DataArray(results[b]["values"].astype("float32"), dims=("y", "x"))
            for key in ("provenance", "method", "window", "common_count"):
                ds[name+"_"+key] = xr.DataArray(results[b][key], dims=("y", "x"))
        ds["scan_gap_candidate"] = xr.DataArray(gaps.astype("uint8"), dims=("y", "x"))
        ds["original_support"] = xr.DataArray(np.isfinite(original).all(axis=0).astype("uint8"), dims=("y", "x"))
        if cross_sensor != "none":
            # Written only where a conversion acted; an absent attribute means unconverted reflectance.
            ds.attrs["cross_sensor"] = cross_sensor
        ds.attrs.update(gapfill_identity=identity, source_scene=target["scene_id"],
            donors=json.dumps([d["scene_id"] for d in donors]), validation_receipt=str(gate_path),
            gapfill_method=options.get("method", "local_linear"),
            rejected_donors=json.dumps([donors[i]["scene_id"] for i in results[0].get("rejected_donors", [])]),
            ndvi_sign_withdrawn=int(results[0].get("ndvi_sign_withdrawn", 0)),
            scientific_status="spatiotemporal estimates; residual holes remain unavailable")
        ds = ds.rio.write_crs(profile["crs"]).rio.write_transform(transform)
        # Lossless compression: the uncompressed fields of one 47 km window take about 100 MB. The settings are
        # added to each variable's own encoding, which also holds the grid mapping written above.
        for name in ds.data_vars:
            ds[name].encoding.update(zlib=True, complevel=4, shuffle=True)
        atomic_netcdf(ds, path)
        # Verify written float32 originals and provenance, not just in-memory data.
        with xr.open_dataset(path) as written:
            for b, name in enumerate(("lst_K", "red_reflectance", "nir_reflectance")):
                native = np.isfinite(original[b])
                if not np.array_equal(written[name].values[native], original[b].astype("float32")[native]):
                    raise ValueError("Written original L7 pixels changed")
        atomic_json(receipt, dict(identity=identity, sha256=sha256(path), target=target,
                                 donors=donors, validation=str(gate_path)))
        outputs[str(Path(target["file"]).resolve())] = str(path)
    atomic_json(output_dir/"products.json", dict(identity=identity, passed=True, products=outputs))
    return outputs


def read_verified_product(path, raw_path):
    """Reject stale or substituted preprocessing before a retrieval consumes it."""
    import json
    path = Path(path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    gate = json.loads(Path(receipt["validation"]).read_text())
    if not gate["passed"] or gate["identity"] != receipt["identity"] or sha256(path) != receipt["sha256"]:
        raise ValueError("L7 preprocessing receipt is stale or failed")
    if Path(receipt["target"]["file"]).resolve() != Path(raw_path).resolve():
        raise ValueError("L7 preprocessing belongs to a different raw scene")
    expected = {item["path"]: item["sha256"] for item in gate["inputs"]["inputs"]}
    for record in [receipt["target"], *receipt["donors"]]:
        for key in ("file", "gap_mask_file"):
            if key not in record:
                continue  # donors of other missions carry no gap mask
            source = str(Path(record[key]).resolve())
            if sha256(source) != expected[source]:
                raise ValueError("L7 raw inputs changed after validation")
    with xr.open_dataset(path, decode_coords="all") as ds:
        if ds.attrs["gapfill_identity"] != receipt["identity"]:
            raise ValueError("L7 product identity mismatch")
        return ds.load()
