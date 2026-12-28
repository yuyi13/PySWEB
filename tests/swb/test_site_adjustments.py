"""
Script: test_site_adjustments.py
Objective: Verify the site adjustments of the soil column (porosity factor, extraction-threshold factor, retention-curve diffusivity scale, wilting-point threshold base), their records with either threshold base, and their passage through the gridded run and the paired product.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-19
Last updated: 2026-12-21
Inputs: Synthetic soil columns and forcing; the offline demo inputs.
Outputs: Pytest assertions.
Usage: pytest tests/swb/test_site_adjustments.py
Dependencies: numpy, pandas, pytest, xarray, pysweb
"""
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pysweb.demo import run_demo
from pysweb.swb import formulation
from pysweb.swb.conservative import column_kernel
from pysweb.swb.formulation import (FORMULATION_VERSION, SITE_CALIBRATION_VERSION, SITE_CALIBRATION_VERSIONS, adjusted_porosity,
    adjusted_threshold, canonical_id, extraction_thresholds, load_site_calibration, retention_length)
from pysweb.swb.solver import _compute_root_distribution_beta, soil_water_balance_1d

BOTTOMS = np.array([50., 150., 300., 600., 1000.])
THICK = np.diff(np.r_[0., BOTTOMS])


def column():
    return {
        "layer_depth": BOTTOMS.copy(),
        "layer_thickness": THICK.copy(),
        "porosity": np.array([.46, .45, .44, .43, .42]),
        "wilting_point": np.array([.11, .12, .14, .15, .16]),
        "available_water_capacity": np.array([.17, .16, .15, .14, .13]),
        "b_coefficient": np.array([4.2, 4.6, 5.3, 6.1, 6.8]),
        "conductivity_sat": np.array([14., 11., 8., 5., 3.]),
        "root_beta": .96, "max_root_depth": 1000.,
        "drainage_slope": .5, "drainage_upper_limit": 25., "drainage_lower_limit": 0.,
    }


def forcing(days=240, seed=3):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2020-01-01", periods=days)
    rain = np.where(rng.random(days) < .25, rng.gamma(1.2, 9., days), 0.)
    # A wet spell and a dry spell, so that both storage bounds act.
    rain[40:46] += 60.
    rain[120:200] = 0.
    et = 2.5 + 2. * np.sin(np.arange(days) / 30.) ** 2
    return times, rain, et, .6 * et


def record(tmp_path, **changes):
    content = dict(schema_version=SITE_CALIBRATION_VERSION, formulation_version=FORMULATION_VERSION, site="site",
                   porosity_factor=1.12, extraction_threshold_factor=.6, diffusivity_scale="retention-curve",
                   extraction_threshold_base="wilting-point",
                   fitted_on=["2016-01-01", "2020-12-31"], objective="correlation, variability and level")
    content.update(changes)
    # A key set to None is left out, as a version-1 record leaves out the threshold base.
    content = {key: value for key, value in content.items() if value is not None}
    content["artifact_id"] = canonical_id(content)
    path = tmp_path / "site-calibration.json"
    path.write_text(json.dumps(content))
    return path, content


def test_neutral_options_leave_the_run_unchanged():
    times, rain, et, tr = forcing()
    plain = soil_water_balance_1d(rain, et, column(), times, transpiration_data=tr)
    neutral = soil_water_balance_1d(rain, et, dict(column(), porosity_factor=1., extraction_threshold_factor=1.,
                                                   diffusivity_scale="fixed"), times, transpiration_data=tr)
    np.testing.assert_array_equal(plain.to_numpy(), neutral.to_numpy())
    for name, values in plain.attrs["water_balance"].items():
        np.testing.assert_array_equal(values, neutral.attrs["water_balance"][name], err_msg=name)
    np.testing.assert_array_equal(plain.attrs["porosity"], column()["porosity"])
    assert plain.attrs["diffusivity_scale"] == "fixed" and plain.attrs["diffusivity_factor"] == formulation.DEFAULT_DIFF_FACTOR


def test_retention_length_is_the_diffusivity_of_the_campbell_curve():
    props = column()
    fc = props["wilting_point"] + props["available_water_capacity"]
    por, b, ks = props["porosity"], props["b_coefficient"], props["conductivity_sat"]
    # psi(theta) = psi_e S^-b passes through field capacity at 33 kPa (3,365 mm of water).
    entry = 33. * 101.97 * (fc / por) ** b
    np.testing.assert_allclose(entry * (fc / por) ** -b, 33. * 101.97)
    theta, step = .8 * por, 1e-6
    suction = lambda value: entry * (value / por) ** -b
    slope = -(suction(theta + step) - suction(theta - step)) / (2 * step)
    diffusivity = ks * (theta / por) ** (2 * b + 3) * slope
    per_layer = b * entry / por
    np.testing.assert_allclose(diffusivity, per_layer * ks * (theta / por) ** (b + 2), rtol=1e-6)
    np.testing.assert_allclose(retention_length(por, fc, b, THICK), np.average(per_layer, weights=THICK), rtol=0, atol=0)
    # A stack of columns (layer first) gives one length per column.
    stack = lambda value: np.stack([value, value], axis=1)[:, :, None]
    lengths = retention_length(stack(por), stack(fc), stack(b), THICK)
    assert lengths.shape == (2, 1)
    np.testing.assert_allclose(lengths, retention_length(por, fc, b, THICK))


@pytest.mark.parametrize("f_por,f_dry,c_dry", [(1.12, .6, 1.), (.85, 1.25, 1.), (1., .4, 1.), (1.3, 1., 1.), (1.12, .6, .3), (.85, 1.25, .25)])
def test_adjusted_column_equals_the_direct_kernel_call(f_por, f_dry, c_dry):
    """The options give the column of the station-pixel fits: the fitted values keep their meaning.

    With a dry factor below one (the reference base of a version-2 record), the site factor multiplies the
    threshold that already carries the dry factor in the upper layers.
    """
    props = column()
    times, rain, et, tr = forcing()
    por0, wp, awc = props["porosity"], props["wilting_point"], props["available_water_capacity"]
    b, ks = props["b_coefficient"], props["conductivity_sat"]
    fc = wp + awc
    length = float(np.average(b * (33. * 101.97 * np.power(fc / por0, b)) / por0, weights=THICK))
    por = np.clip(por0 * f_por, fc + .01, .95)
    dry = np.minimum(extraction_thresholds(wp, BOTTOMS, c_dry) * f_dry, .999 * por)
    roots = _compute_root_distribution_beta({"layer_depth": BOTTOMS}, beta=.96, max_root_depth_mm=1000.)
    states, budgets, valid, final = column_kernel(rain, et, np.minimum(tr, et), fc.copy(), por, wp, b, ks, THICK, dry,
                                                  por.copy(), roots, length, True, 1., .5, 25., 5., False)
    result = soil_water_balance_1d(rain, et, dict(props, porosity_factor=f_por, extraction_threshold_factor=f_dry,
                                                  diffusivity_scale="retention-curve", dry_reference_factor=c_dry),
                                   times, transpiration_data=tr)
    np.testing.assert_array_equal(result.to_numpy(), states)
    np.testing.assert_array_equal(result.attrs["final_state"], final)
    np.testing.assert_array_equal(result.attrs["water_balance"]["actual_et"], budgets[:, 1])
    np.testing.assert_array_equal(result.attrs["porosity"], por)
    np.testing.assert_array_equal(result.attrs["extraction_threshold"], dry)
    assert result.attrs["diffusivity_factor"] == length and result.attrs["diffusivity_scale"] == "retention-curve"
    assert result.attrs["porosity_factor"] == f_por and result.attrs["extraction_threshold_factor"] == f_dry


def test_each_adjustment_acts_on_its_own_bound():
    times, rain, et, tr = forcing()
    plain = soil_water_balance_1d(rain, et, column(), times, transpiration_data=tr)
    wide = soil_water_balance_1d(rain, et, dict(column(), porosity_factor=1.2), times, transpiration_data=tr)
    low = soil_water_balance_1d(rain, et, dict(column(), extraction_threshold_factor=.5), times, transpiration_data=tr)
    # A larger porosity raises the upper bound; the mapped one is exceeded only with the factor.
    assert plain.to_numpy()[:, 0].max() <= column()["porosity"][0]
    assert wide.to_numpy()[:, 0].max() > column()["porosity"][0]
    assert np.all(wide.to_numpy() <= wide.attrs["porosity"] + 1e-12)
    # A lower threshold in every layer lets the roots take more water in the dry spell.
    np.testing.assert_allclose(low.attrs["extraction_threshold"], .5 * column()["wilting_point"])
    unmet = lambda run: run.attrs["water_balance"]["unmet_transpiration"][120:200].sum()
    assert unmet(low) < unmet(plain)
    assert low.to_numpy()[199].min() < plain.to_numpy()[199].min()
    # The hydraulic wilting point stays the mapped one.
    np.testing.assert_array_equal(low.attrs["hydraulic_wilting_point"], column()["wilting_point"])


def test_threshold_is_capped_by_the_porosity_in_use():
    """A lowered porosity lowers the cap of the extraction threshold with it."""
    props = dict(column(), porosity=np.full(5, .40), wilting_point=np.full(5, .30), available_water_capacity=np.full(5, .02))
    times, rain, et, tr = forcing(60)
    result = soil_water_balance_1d(rain, et, dict(props, porosity_factor=.5, extraction_threshold_factor=1.5), times,
                                   transpiration_data=tr)
    np.testing.assert_allclose(result.attrs["porosity"], .33)
    np.testing.assert_allclose(result.attrs["extraction_threshold"], .999 * .33)
    assert result.attrs["physical_upper_bound"] == "hydraulic_porosity_times_site_factor"
    assert np.all(result.to_numpy() <= .33 + 1e-12)
    plain = soil_water_balance_1d(rain, et, props, times, transpiration_data=tr)
    assert plain.attrs["physical_upper_bound"] == "hydraulic_porosity"


def test_adjusted_bounds_never_invalidate_a_column():
    por = np.array([.40, .30, .97, .50])
    fc = np.array([.20, .295, .50, .30])
    # A factor of one changes nothing, also where the mapped porosity lies outside the limits.
    np.testing.assert_array_equal(adjusted_porosity(por, fc, 1.), por)
    low = adjusted_porosity(por, fc, .5)
    np.testing.assert_allclose(low, [.21, .30, .51, .31])
    high = adjusted_porosity(por, fc, 2.)
    np.testing.assert_allclose(high, [.80, .60, .97, .95])
    assert np.all(low >= fc) and np.all(high <= 1.)
    np.testing.assert_allclose(adjusted_threshold(np.array([.2, .3]), np.array([.4, .35]), 1.3), [.26, .999 * .35])


@pytest.mark.parametrize("options,message", [
    (dict(porosity_factor=.4), "porosity_factor"), (dict(porosity_factor=np.nan), "porosity_factor"),
    (dict(extraction_threshold_factor=1.6), "extraction_threshold_factor"),
    (dict(extraction_threshold_factor=-.1), "extraction_threshold_factor"),
    (dict(diffusivity_scale="other"), "diffusivity_scale")])
def test_adjustments_outside_the_supported_range_are_rejected(options, message):
    times, rain, et, tr = forcing(20)
    with pytest.raises(ValueError, match=message):
        soil_water_balance_1d(rain, et, dict(column(), **options), times, transpiration_data=tr)


def test_site_calibration_record_is_checked(tmp_path):
    path, content = record(tmp_path)
    loaded = load_site_calibration(path)
    assert loaded == dict(porosity_factor=1.12, extraction_threshold_factor=.6, diffusivity_scale="retention-curve",
                          artifact_id=content["artifact_id"], site="site", precipitation=None,
                          extraction_threshold_base="wilting-point", schema_version="site-storage-bounds-v2")
    # A version-1 record (19 December 2026) is read as before: it states no base and starts from the wilting point.
    first, content = record(tmp_path, schema_version="site-storage-bounds-v1", extraction_threshold_base=None)
    assert load_site_calibration(first) == dict(loaded, artifact_id=content["artifact_id"], schema_version="site-storage-bounds-v1")
    assert SITE_CALIBRATION_VERSIONS == ("site-storage-bounds-v1", "site-storage-bounds-v2")
    reference, content = record(tmp_path, extraction_threshold_base="reference")
    assert load_site_calibration(reference)["extraction_threshold_base"] == "reference"
    stated, _ = record(tmp_path, precipitation=dict(product="gsmap-v8-gauge-adjusted", effective_rainfall="none"))
    assert load_site_calibration(stated)["precipitation"] == dict(product="gsmap-v8-gauge-adjusted", effective_rainfall="none")
    path, content = record(tmp_path)
    # A changed value without a new identity, another formulation, another schema and a value out of range.
    path.write_text(json.dumps(dict(content, porosity_factor=1.3)))
    with pytest.raises(ValueError, match="modified"):
        load_site_calibration(path)
    for changes, message in [(dict(formulation_version="swb-implicit-depth-extraction-2p-v4"), "formulation version"),
                             (dict(schema_version="other"), "Incompatible"), (dict(porosity_factor=2.5), "porosity_factor"),
                             (dict(site=""), "names no site"), (dict(diffusivity_scale="none"), "diffusivity_scale"),
                             (dict(extraction_threshold_base=None), "extraction_threshold_base must be"),
                             (dict(extraction_threshold_base="gssm"), "extraction_threshold_base must be"),
                             (dict(schema_version="site-storage-bounds-v1"), "version-1 site calibration record cannot"),
                             (dict(schema_version="site-storage-bounds-v1", extraction_threshold_base="reference"),
                              "version-1 site calibration record cannot")]:
        other, _ = record(tmp_path, **changes)
        with pytest.raises(ValueError, match=message):
            load_site_calibration(other)


def demo_inputs(tmp_path):
    base = tmp_path / "reference"
    reference = run_demo(base, workers=1)
    inputs = base / "prepared"
    tag = "20240101_20240114"
    arguments = dict(precip=str(inputs / f"rain_daily_{tag}.nc"), effective_precip=str(inputs / f"effective_precip_daily_{tag}.nc"),
                     et=str(inputs / f"et_daily_{tag}.nc"), transpiration=str(inputs / f"transpiration_daily_{tag}.nc"),
                     soil_dir=str(inputs), start_date="2024-01-01", end_date="2024-01-14", workers=1)
    return reference, inputs, arguments


def test_gridded_run_applies_the_site_calibration(tmp_path):
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    path, content = record(tmp_path)
    calibrated = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "site"), site_calibration_file=str(path))
    explicit = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "explicit"), porosity_factor=1.12,
                                       extraction_threshold_factor=.6, diffusivity_scale="retention-curve",
                                       extraction_threshold="wilting-point")
    again = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "again"))
    with xr.open_dataset(reference) as plain, xr.open_dataset(calibrated) as site, xr.open_dataset(explicit) as same, \
            xr.open_dataset(again) as unchanged:
        # A run without the options keeps the values and the attributes of an unadjusted run.
        for name in plain.data_vars:
            np.testing.assert_array_equal(unchanged[name].values, plain[name].values, err_msg=name)
        for key in ("porosity_factor", "extraction_threshold_factor", "diffusivity_scale", "extraction_threshold",
                    "site_calibration_id"):
            assert key not in unchanged.attrs
        assert "diffusivity_length" not in unchanged and unchanged.attrs["diffusivity_factor"] == 1500.
        # The record and the explicit options are the same run.
        for name in site.data_vars:
            np.testing.assert_array_equal(site[name].values, same[name].values, err_msg=name)
        assert site.attrs["site_calibration_id"] == content["artifact_id"] and site.attrs["site_calibration_site"] == "site"
        assert site.attrs["porosity_factor"] == 1.12 and site.attrs["extraction_threshold_factor"] == .6
        assert site.attrs["diffusivity_scale"] == "retention-curve" and site.attrs["extraction_threshold"] == "wilting-point"
        assert "diffusivity_factor" not in site.attrs and site.attrs["dry_reference_factor"] == 1.
        assert not np.array_equal(site.rzsm_layer_1.values, plain.rzsm_layer_1.values)
        # One cell against the column solver with the same options.
        soil = {}
        for key, stem in [("porosity", "porosity"), ("wilting_point", "wilting_point"),
                          ("available_water_capacity", "available_water_capacity"), ("b_coefficient", "b_coefficient"),
                          ("conductivity_sat", "conductivity_sat")]:
            with xr.open_dataset(inputs / f"soil_{stem}.nc") as ds:
                soil[key] = ds[key].transpose("layer", "lat", "lon").values.astype(float)
        bottoms = np.asarray(site.attrs["layer_bottoms_mm"], float)
        thickness = np.diff(np.r_[0., bottoms])
        cell = {key: value[:, 0, 0] for key, value in soil.items()}
        cell.update(layer_depth=bottoms, layer_thickness=thickness, root_beta=.96, max_root_depth=1000.,
                    drainage_slope=.5, drainage_upper_limit=25., drainage_lower_limit=0., porosity_factor=1.12,
                    extraction_threshold_factor=.6, diffusivity_scale="retention-curve")
        series = {}
        for key, name in [("rain", "effective_precip"), ("et", "et"), ("tr", "transpiration")]:
            with xr.open_dataset(arguments[name]) as ds:
                variable = next(v for v in ds.data_vars if v != "spatial_ref")
                series[key] = ds[variable].transpose("time", "lat", "lon").values[:, 0, 0].astype(float)
        direct = soil_water_balance_1d(series["rain"], series["et"], cell, pd.DatetimeIndex(site.time.values),
                                       transpiration_data=series["tr"])
        for layer in range(len(bottoms)):
            np.testing.assert_allclose(site[f"rzsm_layer_{layer + 1}"].values[:, 0, 0], direct.to_numpy()[:, layer],
                                       rtol=0, atol=1e-6)
        capacity = soil["wilting_point"] + soil["available_water_capacity"]
        expected = retention_length(soil["porosity"], capacity, soil["b_coefficient"], thickness)
        np.testing.assert_allclose(site.diffusivity_length.values, expected, rtol=1e-6)
        assert site.diffusivity_length.values[0, 0] == pytest.approx(direct.attrs["diffusivity_factor"], rel=1e-6)
    with pytest.raises(ValueError, match="cannot be combined"):
        runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "both"), site_calibration_file=str(path),
                                param_grid=str(path))
    # The two fitted coefficients of a calibration file do not go with the site options.
    for options in (dict(porosity_factor=1.1), dict(extraction_threshold_factor=.8), dict(diffusivity_scale="retention-curve"),
                    dict(extraction_threshold="wilting-point")):
        with pytest.raises(ValueError, match="calibration file cannot be combined"):
            runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "mixed"), calibration_file=str(path), **options)
    # A record with neutral values still marks its run, and the values equal the unadjusted run.
    neutral, content = record(tmp_path, porosity_factor=1., extraction_threshold_factor=1., diffusivity_scale="fixed")
    marked = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "neutral"), site_calibration_file=str(neutral))
    with xr.open_dataset(reference) as plain, xr.open_dataset(marked) as same:
        assert same.attrs["site_calibration_id"] == content["artifact_id"] and same.attrs["porosity_factor"] == 1.
        assert same.attrs["diffusivity_scale"] == "fixed" and same.attrs["diffusivity_factor"] == 1500.
        for name in plain.data_vars:
            np.testing.assert_array_equal(same[name].values, plain[name].values, err_msg=name)


def test_compiled_backend_gives_the_adjusted_column(tmp_path):
    pytest.importorskip("numba")
    from pysweb.swb.accelerated import soil_water_balance_1d as compiled
    times, rain, et, tr = forcing()
    options = dict(column(), porosity_factor=1.12, extraction_threshold_factor=.6, diffusivity_scale="retention-curve")
    slow = soil_water_balance_1d(rain, et, options, times, transpiration_data=tr)
    fast = compiled(rain, et, options, times, transpiration_data=tr)
    np.testing.assert_allclose(fast.to_numpy(), slow.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.attrs["water_balance"]["actual_et"], slow.attrs["water_balance"]["actual_et"], rtol=0, atol=1e-10)
    assert fast.attrs["diffusivity_factor"] == slow.attrs["diffusivity_factor"] and fast.attrs["solver_backend"] == "numba"
    np.testing.assert_array_equal(fast.attrs["porosity"], slow.attrs["porosity"])
    # The gridded run with worker processes passes the options to every column.
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    path, _ = record(tmp_path)
    serial = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "serial"), site_calibration_file=str(path))
    arguments.update(workers=2, solver_backend="numba")
    parallel = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "parallel"), site_calibration_file=str(path))
    with xr.open_dataset(serial) as slow, xr.open_dataset(parallel) as fast:
        assert fast.attrs["solver_backend"] == "numba" and fast.attrs["porosity_factor"] == 1.12
        for name in slow.data_vars:
            np.testing.assert_allclose(fast[name], slow[name], rtol=1e-6, atol=1e-7, equal_nan=True, err_msg=name)


def test_wilting_point_base_ignores_the_reference_factor(tmp_path, monkeypatch):
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    # A demand large enough to dry the column, so that the extraction threshold acts.
    for key in ("et", "transpiration"):
        with xr.open_dataset(arguments[key]) as ds:
            strong = (ds * 40.).load()
        strong.to_netcdf(tmp_path / f"{key}_strong.nc")
        arguments[key] = str(tmp_path / f"{key}_strong.nc")
    plain = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "plain"))
    # A reference artifact with a dry factor below one, as a site with reference soil moisture holds.
    monkeypatch.setattr(runner, "reference_properties", lambda path: dict(dry_reference_factor=.3, wet_reference_factor=1.2))
    scaled = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "scaled"))
    base = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "base"), extraction_threshold="wilting-point")
    # A site record starts from the wilting point as well: under the artifact it equals the run with explicit options.
    path, _ = record(tmp_path)
    site = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "site"), site_calibration_file=str(path))
    monkeypatch.setattr(runner, "reference_properties", lambda path: dict(dry_reference_factor=1., wet_reference_factor=1.))
    explicit = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "explicit"), porosity_factor=1.12,
                                       extraction_threshold_factor=.6, diffusivity_scale="retention-curve")
    # An artifact with a dry factor of 1 leaves the wilting point as well.
    unit = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "unit"))
    with xr.open_dataset(plain) as plain, xr.open_dataset(scaled) as low, xr.open_dataset(base) as same, \
            xr.open_dataset(site) as fitted, xr.open_dataset(explicit) as direct, xr.open_dataset(unit) as one:
        assert low.attrs["dry_reference_factor"] == .3 and low.attrs["wet_reference_factor"] == 1.2
        assert same.attrs["dry_reference_factor"] == 1. and same.attrs["wet_reference_factor"] == 1.
        assert same.attrs["extraction_threshold"] == "wilting-point" and "extraction_threshold" not in low.attrs
        for name in one.data_vars:
            np.testing.assert_array_equal(same[name].values, one[name].values, err_msg=name)
        # Without an artifact, the upper soil dries to half its wilting point: between the 2 other bounds.
        assert plain.attrs["dry_reference_factor"] == .5 and plain.attrs["wet_reference_factor"] == 1.
        assert plain.attrs["reference_artifact_id"] == "half-wilting-point-v1" and "extraction_threshold" not in plain.attrs
        assert (float(low.actual_transpiration.sum()) > float(plain.actual_transpiration.sum())
                > float(same.actual_transpiration.sum()))
        assert fitted.attrs["dry_reference_factor"] == 1. and fitted.attrs["wet_reference_factor"] == 1.
        for name in direct.data_vars:
            np.testing.assert_array_equal(fitted[name].values, direct[name].values, err_msg=name)


def test_reference_base_record_scales_the_reference_threshold(tmp_path, monkeypatch):
    """A version-2 record on the reference base keeps the dry factor of the artifact under its own factor."""
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    # A demand large enough to dry the column, so that the extraction threshold acts.
    for key in ("et", "transpiration"):
        with xr.open_dataset(arguments[key]) as ds:
            strong = (ds * 40.).load()
        strong.to_netcdf(tmp_path / f"{key}_strong.nc")
        arguments[key] = str(tmp_path / f"{key}_strong.nc")
    monkeypatch.setattr(runner, "reference_properties", lambda path: dict(dry_reference_factor=.3, wet_reference_factor=1.2))
    path, content = record(tmp_path, extraction_threshold_base="reference")
    site = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "site"), site_calibration_file=str(path))
    # The same factors given as options on the reference base: the record and the options are the same run.
    explicit = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "explicit"), porosity_factor=1.12,
                                       extraction_threshold_factor=.6, diffusivity_scale="retention-curve")
    # An option of the call does not replace the base that the record names.
    overridden = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "overridden"), site_calibration_file=str(path),
                                         extraction_threshold="wilting-point")
    # The version-1 record with the same factors starts from the wilting point of every layer.
    first, _ = record(tmp_path, schema_version="site-storage-bounds-v1", extraction_threshold_base=None)
    wilting = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "wilting"), site_calibration_file=str(first))
    with xr.open_dataset(site) as fitted, xr.open_dataset(explicit) as direct, xr.open_dataset(overridden) as same, \
            xr.open_dataset(wilting) as base:
        for name in direct.data_vars:
            np.testing.assert_array_equal(fitted[name].values, direct[name].values, err_msg=name)
            np.testing.assert_array_equal(same[name].values, fitted[name].values, err_msg=name)
        assert fitted.attrs["dry_reference_factor"] == .3 and fitted.attrs["wet_reference_factor"] == 1.2
        assert fitted.attrs["extraction_threshold"] == "reference" and fitted.attrs["site_calibration_id"] == content["artifact_id"]
        assert "extraction_threshold" not in direct.attrs
        assert base.attrs["dry_reference_factor"] == 1. and base.attrs["extraction_threshold"] == "wilting-point"
        # The lower thresholds of the upper layers let the roots take more water than on the wilting-point base.
        assert float(fitted.actual_transpiration.sum()) > float(base.actual_transpiration.sum())


def test_paired_product_names_the_threshold_base_of_each_scenario(tmp_path, monkeypatch):
    from pysweb.swb.paired import run_default_and_calibrated
    runner = import_module("pysweb.swb.run")
    monkeypatch.setattr(runner, "reference_properties", lambda path: dict(dry_reference_factor=.4, wet_reference_factor=1.1))
    reference, inputs, arguments = demo_inputs(tmp_path)
    arguments["date_range"] = [arguments.pop("start_date"), arguments.pop("end_date")]
    path, content = record(tmp_path, extraction_threshold_base="reference")
    product = run_default_and_calibrated(**arguments, output_dir=tmp_path / "paired", site_calibration_file=path)
    with xr.open_dataset(product) as ds:
        assert ds.attrs["extraction_threshold_calibrated"] == "reference" and "extraction_threshold_default" not in ds.attrs
        assert ds.attrs["dry_reference_factor_calibrated"] == ds.attrs["dry_reference_factor_default"] == .4
        assert ds.attrs["wet_reference_factor_calibrated"] == 1.1
        assert ds.attrs["site_calibration_id_calibrated"] == content["artifact_id"]


def test_paired_product_holds_default_and_site_scenarios(tmp_path):
    from pysweb.swb.paired import run_default_and_calibrated
    from pysweb.evaluation import validate_simulation
    reference, inputs, arguments = demo_inputs(tmp_path)
    # A factor that lets the top layer hold more than the mapped porosity under heavy rain.
    path, content = record(tmp_path, porosity_factor=1.3, extraction_threshold_factor=.7)
    with xr.open_dataset(arguments["effective_precip"]) as ds:
        wet = (ds + 400.).load()
    wet.to_netcdf(tmp_path / "wet.nc")
    arguments.update(effective_precip=str(tmp_path / "wet.nc"))
    arguments["date_range"] = [arguments.pop("start_date"), arguments.pop("end_date")]
    product = run_default_and_calibrated(**arguments, output_dir=tmp_path / "paired", site_calibration_file=path)
    with xr.open_dataset(product) as ds:
        assert ds.attrs["scenarios"] == "default,calibrated"
        assert ds.attrs["porosity_factor_calibrated"] == 1.3 and ds.attrs["extraction_threshold_factor_calibrated"] == .7
        assert ds.attrs["diffusivity_scale_calibrated"] == "retention-curve"
        assert ds.attrs["site_calibration_id_calibrated"] == content["artifact_id"]
        assert ds.attrs["extraction_threshold_calibrated"] == "wilting-point"
        assert "porosity_factor_default" not in ds.attrs and ds.attrs["diffusivity_factor_default"] == 1500.
        assert "diffusivity_length_calibrated" in ds and "diffusivity_length_default" not in ds
        mapped = ds.soil_porosity.transpose("layer", "lat", "lon").values
        assert (ds.rzsm_calibrated.transpose("time", "layer", "lat", "lon").values > mapped[None] + 1e-4).any()
        assert not (ds.rzsm_default.transpose("time", "layer", "lat", "lon").values > mapped[None] + 1e-6).any()
        mask = xr.ones_like(ds.precipitation.isel(time=0, drop=True), dtype=bool)
    # The upper bound of each scenario is the porosity it used.
    report = validate_simulation(product, mask, development_end="2024-01-14")
    assert report["passed"] and report["scenarios"]["calibrated"]["state_or_finite_violations"] == 0
    with xr.open_dataset(product) as ds:
        assert ds.attrs["physical_upper_bound_calibrated"] == "hydraulic_porosity_times_site_factor"
        assert "physical_upper_bound_default" not in ds.attrs and ds.attrs["physical_upper_bound"] == "hydraulic_porosity"
    # A factor below one: the scenario saturates at the lowered porosity, which the mapped bound would not detect.
    low, _ = record(tmp_path, porosity_factor=.8, extraction_threshold_factor=1.)
    narrow = run_default_and_calibrated(**arguments, output_dir=tmp_path / "narrow", site_calibration_file=low)
    with xr.open_dataset(narrow) as ds:
        from pysweb.swb.formulation import adjusted_porosity
        capacity = (ds.soil_wilting_point + ds.soil_available_water_capacity).transpose("layer", "lat", "lon").values
        bound = adjusted_porosity(ds.soil_porosity.transpose("layer", "lat", "lon").values, capacity, .8)
        states = ds.rzsm_calibrated.transpose("time", "layer", "lat", "lon").values
        assert np.nanmax(states - bound[None]) <= 1e-6 and np.isclose(states, bound[None], atol=1e-6).any()
    assert validate_simulation(narrow, mask, development_end="2024-01-14")["passed"]
    # A product whose states pass the lowered bound is refused: the mapped porosity would have let it through.
    import netCDF4
    with netCDF4.Dataset(narrow, "a") as handle:
        variable = handle["rzsm_calibrated"]
        block = variable[3, 0]
        variable[3, 0] = block + .02
    assert not validate_simulation(narrow, mask, development_end="2024-01-14")["passed"]
    # A factor that the margin above field capacity limits: the bound of the validation is that limit.
    least, _ = record(tmp_path, porosity_factor=.5, extraction_threshold_factor=1.)
    limited = run_default_and_calibrated(**arguments, output_dir=tmp_path / "limited", site_calibration_file=least)
    with xr.open_dataset(limited) as ds:
        capacity = (ds.soil_wilting_point + ds.soil_available_water_capacity).transpose("layer", "lat", "lon").values
        states = ds.rzsm_calibrated.transpose("time", "layer", "lat", "lon").values
        assert np.isclose(states, capacity[None] + .01, atol=1e-6).any()
    assert validate_simulation(limited, mask, development_end="2024-01-14")["passed"]
    with pytest.raises(ValueError, match="either a calibration file or a site calibration"):
        run_default_and_calibrated(**arguments, output_dir=tmp_path / "two", site_calibration_file=path,
                                   calibration_file=path)


def test_effective_rainfall_option():
    from pysweb.swb.preprocess import compute_effective_precipitation, compute_effective_precipitation_smith
    times = pd.date_range("2024-01-01", "2024-02-29")
    values = np.zeros((len(times), 1, 2), "float32")
    values[5], values[20], values[40] = 80., 150., 30.
    rain = xr.DataArray(values, dims=("time", "lat", "lon"), coords=dict(time=times, lat=[0.], lon=[0., 1.]), name="precipitation")
    smith = compute_effective_precipitation_smith(rain, "float32")
    xr.testing.assert_identical(compute_effective_precipitation(rain, "float32"), smith)
    plain = compute_effective_precipitation(rain, "float32", "none")
    np.testing.assert_array_equal(plain.values, values)
    # A negative day counts as no rain, as in the Smith path; a missing day stays missing for that day alone.
    odd = rain.copy()
    odd[2, 0, 0], odd[7, 0, 1] = -.4, np.nan
    passed = compute_effective_precipitation(odd, "float32", "none")
    assert passed.values[2, 0, 0] == 0. and np.isnan(passed.values[7, 0, 1]) and int(np.isnan(passed.values).sum()) == 1
    assert plain.name == "effective_precipitation" and plain.attrs["method"].startswith("none")
    assert float(smith.sum()) < float(plain.sum())
    with pytest.raises(ValueError, match="effective_rainfall"):
        compute_effective_precipitation(rain, "float32", "other")
