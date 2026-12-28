"""
Script: test_protocols.py
Objective: Verify holdout isolation, donor restrictions, spin-up and evaluation contracts.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2026-12-11
Inputs: Small deterministic synthetic scenes, forcing and observation arrays.
Outputs: Scientific protocol regression assertions.
Usage: python -m pytest tests/test_protocols.py
Dependencies: numpy, pandas, pytest, xarray, pysweb
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pysweb.forcing import daily_support, reconstruct, paired_support, complete_support, precipitation_qc, low_demand_gaps
from pysweb.swb.spinup import cycle_indices, verify_convergence, prepend_cycles
from pysweb.ssebop.preprocessing import donors_for, select_scenes, fill_bands
from pysweb.evaluation import depth_weights, metrics, evaluate_series, cell_day_objective, aggregate_probe_storage

SOLVER_BACKEND = "numba" if importlib.util.find_spec("numba") is not None else "reference"


def test_cycle_phase_and_holdout_rejection():
    dates = pd.date_range("2010-01-01", "2025-12-31")
    indices, metadata = cycle_indices(dates, "2013-05-17", 2, 2014, "2020-12-31")
    assert len(indices) == 730
    assert dates[indices[0]] == pd.Timestamp("2014-05-17")
    assert dates[indices[-1]] == pd.Timestamp("2014-05-16")
    assert (dates[indices].year == 2014).all()
    leap, _ = cycle_indices(dates, "2012-02-29", 1, 2014, "2020-12-31")
    assert dates[leap[-1]] == pd.Timestamp("2014-02-28")
    with pytest.raises(ValueError, match="development year"):
        cycle_indices(dates, "2013-05-17", 2, 2021, "2020-12-31")
    with pytest.raises(ValueError, match="Complete source"):
        cycle_indices(dates[dates != pd.Timestamp("2014-05-01")], "2013-05-17", 2, 2014, "2020-12-31")


def scene(name, date, sensor="LE07", path=92, row=84, cloud=1):
    return dict(scene_id=name, sensor=sensor, date=date, path=path, row=row, cloud_cover=cloud, file=name+".tif")


def test_donor_restrictions_and_same_day_choice():
    target = scene("target", "2020-12-20")
    records = [target, scene("holdout", "2021-01-01"), scene("other_sensor", "2020-12-19", "LC08"),
        scene("other_wrs", "2020-12-19", path=91), scene("distant", "2020-01-01"),
        scene("z", "2020-12-04", cloud=2), scene("a", "2020-12-04", cloud=1)]
    donors = donors_for(target, records, start="2010-01-01", end="2020-12-31")
    assert [r["scene_id"] for r in donors] == ["a", "z"]
    selected = select_scenes(records, ["LE07"], "2010-01-01", "2025-12-31",
        sensor_windows={"LE07": ["2010-01-01", "2020-12-31"]}, wrs=[92, 84])
    assert [r["scene_id"] for r in selected] == ["distant", "a", "target"]


def test_gapfill_preserves_original_and_unrequested_holes():
    y, x = np.indices((21, 21))
    raw = np.array([280+x+y, .2+x*.002+y*.003, .4+x*.003+y*.002])
    donor = raw.copy()
    target = raw.copy()
    target[:, 10, 10] = np.nan
    target[:, 2, 2] = np.nan
    gap = np.zeros((21, 21), bool)
    gap[10, 10] = True
    result = fill_bands(target, [donor], gap, min_common=16, max_window=9)
    for band, item in enumerate(result):
        np.testing.assert_array_equal(item["values"][np.isfinite(target[band])], target[band][np.isfinite(target[band])])
        assert item["values"][10, 10] == pytest.approx(raw[band, 10, 10])
        assert np.isnan(item["values"][2, 2])
        assert item["provenance"][10, 10] == 2


def test_other_missions_donate_nearest_first_and_never_across_the_boundary():
    target = scene("target", "2020-12-20")
    records = [target, scene("l7_before", "2020-12-04"), scene("l8_before", "2020-12-12", "LC08"),
        scene("l8_after", "2020-12-28", "LC08"), scene("l9_holdout", "2021-01-05", "LC09"),
        scene("l5_same_distance", "2020-12-04", "LT05"), scene("other_wrs", "2020-12-12", "LC08", path=91)]
    kwargs = dict(start="2010-01-01", end="2025-12-31", sensors=("LE07", "LT05", "LC08", "LC09"))
    # Eight days before Landsat 7 at sixteen; at sixteen days the missions without scan gaps come first.
    assert [r["scene_id"] for r in donors_for(target, records, **kwargs)] == [
        "l8_after", "l8_before", "l5_same_distance", "l9_holdout", "l7_before"]
    assert [r["scene_id"] for r in donors_for(target, records, boundary="2020-12-31", **kwargs)] == [
        "l8_after", "l8_before", "l5_same_distance", "l7_before"]
    late = scene("late", "2021-01-13")
    assert [r["scene_id"] for r in donors_for(late, records, boundary="2020-12-31", **kwargs)] == ["l9_holdout"]
    assert [r["scene_id"] for r in donors_for(target, records, start="2010-01-01", end="2025-12-31")] == ["l7_before"]
    with pytest.raises(ValueError, match="Donor sensors"):
        donors_for(target, records, start="2010-01-01", end="2025-12-31", sensors=("S2A",))


def test_similar_pixel_bands_reject_inconsistent_donor_and_interpolate_remainder():
    y, x = np.indices((41, 45))
    field = np.where((x // 9) % 2 == 0, 1.0, 3.0)
    raw = np.array([290 + 5 * field + 0.01 * y, 0.05 * field, 0.2 + 0.1 * field])
    gap = (y % 14) >= 9
    target = raw.copy()
    target[:, gap] = np.nan
    corrupt = raw.copy()
    corrupt[0] = 150 + 200 * ((x * 7 + y * 13) % 11) / 10  # thermal noise with clear quality flags
    partial = raw.copy()
    partial[:, :, 30:] = np.nan
    options = dict(method="similar_pixel", min_common=100)
    spoiled = fill_bands(target, [corrupt, partial], gap, **options)
    screened = fill_bands(target, [corrupt, partial], gap, donor_lst_sd_max_K=8., **options)
    inside = gap & (x < 30)
    assert (spoiled[0]["provenance"][inside] == 2).all() and spoiled[0]["rejected_donors"] == []
    assert screened[0]["rejected_donors"] == [0]
    assert (screened[0]["provenance"][inside] == 3).all()  # the second donor keeps its index
    for band, item in enumerate(screened):
        np.testing.assert_allclose(item["values"][inside], raw[band][inside], atol=0.1)
        assert np.isnan(item["values"][gap & (x >= 30)]).all()
    remainder = fill_bands(target, [corrupt, partial], gap, donor_lst_sd_max_K=8., spatial_max_run=6, **options)
    outside = gap & (x >= 30) & (y < 37)
    for band, item in enumerate(remainder):
        assert (item["provenance"][outside] == 65535).all() and (item["method"][outside] == 4).all()
        np.testing.assert_allclose(item["values"][outside], raw[band][outside], atol=0.1)
        assert np.isnan(item["values"][gap & (x >= 30) & (y >= 37)]).all()  # the last stripe has no lower bound
        np.testing.assert_array_equal(item["values"][~gap], raw[band][~gap])
    with pytest.raises(ValueError, match="method"):
        fill_bands(target, [partial], gap, method="kriging")


def test_ndvi_sign_guard_withdraws_negative_ndvi_that_the_donor_does_not_show():
    y, x = np.indices((41, 45))
    donor = np.array([300 + 0.01 * y + 0.0 * x, np.full(y.shape, 0.20), np.full(y.shape, 0.30)])
    # Dark pixels unlike any other pixel of the window: no similar pixel exists, so they take the fallback estimate.
    dark = (y == 11) & (x % 9 == 4)
    donor[1][dark], donor[2][dark] = 0.05, 0.09
    # Open water in the donor inside another stripe: its negative NDVI is real and has to survive.
    water = (y == 25) & (x == 20)
    donor[1][water], donor[2][water] = 0.06, 0.02
    # The target scene is darker than the donor, more in the NIR than in the red.
    raw = donor.copy()
    raw[1], raw[2] = donor[1] - 0.01, donor[2] - 0.06
    gap = (y % 14) >= 9
    target = raw.copy()
    target[:, gap] = np.nan
    options = dict(method="similar_pixel", min_common=100, min_similar=20)
    ndvi = lambda v: (v[2] - v[1]) / (v[2] + v[1])
    plain = fill_bands(target, [donor], gap, **options)
    values = np.array([r["values"] for r in plain])
    assert (plain[1]["method"][dark] == 2).all() and ((ndvi(values)[dark] < 0) & (ndvi(values)[dark] > -1)).all()  # the artefact
    assert plain[0]["ndvi_sign_withdrawn"] == 0
    guarded = fill_bands(target, [donor], gap, ndvi_sign_guard=True, **options)
    for band, item in enumerate(guarded):
        assert np.isnan(item["values"][dark]).all() and (item["provenance"][dark] == 0).all() and (item["method"][dark] == 0).all()
        assert item["ndvi_sign_withdrawn"] == int(dark.sum())
        assert np.isfinite(item["values"][water]).all()
        np.testing.assert_array_equal(item["values"][~dark], plain[band]["values"][~dark])
    assert (ndvi(np.array([r["values"] for r in guarded]))[water] < 0).all()
    # With the interpolation inside the scene the withdrawn pixels are filled from their neighbours.
    remainder = fill_bands(target, [donor], gap, ndvi_sign_guard=True, spatial_max_run=6, **options)
    values = np.array([r["values"] for r in remainder])
    assert (remainder[1]["method"][dark] == 4).all() and (ndvi(values)[dark] > 0).all()
    with pytest.raises(ValueError, match="similar_pixel"):
        fill_bands(target, [donor], gap, ndvi_sign_guard=True)


def test_daily_support_uses_actual_pixel_observations():
    dates = pd.to_datetime(["2020-01-01", "2020-01-17", "2020-02-02", "2020-02-18"])
    valid = np.array([[True, True], [True, False], [True, False], [True, True]])
    result = daily_support(valid, dates, pd.date_range(dates[0], dates[-1]), 32)
    assert result[:, 0].all()
    assert result[[0, -1], 1].all() and not result[1:-1, 1].any()


def test_reconstruction_never_crosses_holdout_and_retains_flags():
    dates = pd.to_datetime(["2020-12-01", "2020-12-17", "2021-01-02", "2021-01-18"])
    data = xr.DataArray(np.array([.2, .2, .9, .9])[:, None, None], dims=("time", "y", "x"),
                        coords={"time": dates, "y": [0], "x": [0]})
    scenes = xr.Dataset(dict(etf=data, ndvi=data, original_support=xr.ones_like(data)))
    result = reconstruct(scenes, pd.date_range("2020-12-01", "2021-01-31"), development_end="2020-12-31",
                         acquisition_max_gap_days=64, boundary_carry=True)
    assert result.etf.sel(time="2020-12-31").item() == pytest.approx(.2)
    assert result.etf.sel(time="2021-01-01").item() == pytest.approx(.9)
    assert result.boundary_extrapolated.sel(time="2020-12-31").item() == 1
    assert result.original_supported.sel(time="2020-12-31").item() == 0
    assert result.reconstructed.sel(time="2020-12-31").item() == 1


def test_reconstruction_without_partition_is_continuous_across_the_boundary():
    # The first accepted value after the boundary comes two months into 2021.
    dates = pd.to_datetime(["2020-11-02", "2020-11-18", "2020-12-04", "2020-12-20", "2021-01-05", "2021-01-21",
                            "2021-02-06", "2021-02-22", "2021-03-10", "2021-03-26", "2021-04-11"])
    values = np.array([.2, .2, .2, .2, np.nan, np.nan, np.nan, .8, .8, .8, .8])
    data = xr.DataArray(values[:, None, None], dims=("time", "y", "x"), coords={"time": dates, "y": [0], "x": [0]})
    scenes = xr.Dataset(dict(etf=data, ndvi=data, original_support=xr.ones_like(data)))
    calendar = pd.date_range("2020-11-02", "2021-04-30")
    options = dict(development_end="2020-12-31", acquisition_max_gap_days=64, boundary_carry=True)
    split = reconstruct(scenes, calendar, **options, minimum_samples=3)
    whole = reconstruct(scenes, calendar, **options, minimum_samples=3, partition="none")
    # Split: the value of 22 February is carried back to 1 January and leaves a step of 0.6.
    step = lambda ds: (ds.etf.sel(time="2021-01-01") - ds.etf.sel(time="2020-12-31")).item()
    assert step(split) == pytest.approx(.6)
    assert abs(step(whole)) < .02
    assert whole.etf.sel(time="2021-01-01").item() < .4
    assert split.boundary_extrapolated.sel(time="2021-01-01").item() == 1
    assert whole.boundary_extrapolated.sel(time="2021-01-01").item() == 0
    # The end of the record is still carried, and only a requested continuous run is labelled.
    assert whole.boundary_extrapolated.sel(time="2021-04-30").item() == 1
    assert whole.attrs["reconstruction_partition"] == "none" and "reconstruction_partition" not in split.attrs
    xr.testing.assert_identical(split, reconstruct(scenes, calendar, **options, minimum_samples=3, partition="development"))
    with pytest.raises(ValueError, match="partition must be"):
        reconstruct(scenes, calendar, **options, partition="holdout")


def test_continuous_reconstruction_judges_a_long_gap_across_the_boundary():
    scenes, calendar, demand = _gap_scenes()
    options = dict(development_end="2015-12-31", acquisition_max_gap_days=64, boundary_carry=True, demand=demand,
                   low_demand_gap=dict(max_gap_days=160, max_demand_days=64))
    whole = reconstruct(scenes, calendar, **options, partition="none")
    assert int(whole.low_demand_gap_extended.sel(time=slice("2015-11-03", "2016-02-05")).min()) == 1
    assert whole.etf.sel(time=slice("2016-06-14", "2016-08-31")).isnull().all()


def _gap_scenes():
    # Scenes 16 days apart with one 96-day winter gap and one 80-day summer gap.
    dates = pd.to_datetime(["2015-10-01", "2015-10-17", "2015-11-02", "2016-02-06", "2016-02-22",
                            "2016-03-09", "2016-04-10", "2016-06-13", "2016-09-01", "2016-09-17"])
    values = np.linspace(.2, .8, len(dates))
    data = xr.DataArray(values[:, None, None], dims=("time", "y", "x"), coords={"time": dates, "y": [0], "x": [0]})
    calendar = pd.date_range("2015-01-01", "2016-12-31")
    # Reference demand with a winter minimum near 0.3 and a summer maximum near 6.3 mm per day.
    demand = pd.Series(3.3-3*np.cos(2*np.pi*(calendar.dayofyear-15)/365.25), index=calendar)
    return xr.Dataset(dict(etf=data, ndvi=data, original_support=xr.ones_like(data))), calendar, demand


def test_low_demand_gaps_weigh_each_gap_by_reference_demand():
    scenes, calendar, demand = _gap_scenes()
    gaps = low_demand_gaps(scenes.time.values, calendar, demand, acquisition_max_gap_days=64,
                           max_gap_days=160, max_demand_days=64)
    assert [(gap["start"], gap["gap_days"], gap["admitted"]) for gap in gaps] == [
        ("2015-11-02", 96, True), ("2016-06-13", 80, False)]
    assert gaps[0]["demand_days"] < 30 and gaps[1]["demand_days"] > 100
    # The calendar limit holds whatever the demand.
    short = low_demand_gaps(scenes.time.values, calendar, demand, acquisition_max_gap_days=64,
                            max_gap_days=90, max_demand_days=64)
    assert not short[0]["admitted"]
    # Missing demand inside a gap admits nothing.
    broken = demand.copy()
    broken["2015-12-25"] = np.nan
    assert not any(gap["admitted"] for gap in low_demand_gaps(scenes.time.values, calendar, broken,
        acquisition_max_gap_days=64, max_gap_days=160, max_demand_days=64))
    with pytest.raises(ValueError, match="Invalid low-demand gap limits"):
        low_demand_gaps(scenes.time.values, calendar, demand, acquisition_max_gap_days=64, max_gap_days=48, max_demand_days=64)
    with pytest.raises(ValueError, match="cover the reconstruction calendar"):
        low_demand_gaps(scenes.time.values, calendar, demand.iloc[:400], acquisition_max_gap_days=64, max_gap_days=160, max_demand_days=64)


def test_reconstruction_admits_only_low_demand_gaps():
    scenes, calendar, demand = _gap_scenes()
    options = dict(development_end="2016-12-31", acquisition_max_gap_days=64, boundary_carry=True)
    plain = reconstruct(scenes, calendar, **options)
    ruled = reconstruct(scenes, calendar, **options, demand=demand,
                        low_demand_gap=dict(max_gap_days=160, max_demand_days=64))
    winter, summer = slice("2015-11-03", "2016-02-05"), slice("2016-06-14", "2016-08-31")
    assert plain.etf.sel(time=winter).isnull().all() and plain.etf.sel(time=summer).isnull().all()
    assert ruled.etf.sel(time=winter).notnull().all() and ruled.etf.sel(time=summer).isnull().all()
    assert ruled.ndvi.sel(time=winter).notnull().all() and ruled.ndvi.sel(time=summer).isnull().all()
    # Linear in time between the two bounding scenes.
    middle = ruled.etf.sel(time="2015-12-20").item()
    left, right = scenes.etf.sel(time="2015-11-02").item(), scenes.etf.sel(time="2016-02-06").item()
    assert middle == pytest.approx(left+(right-left)*48/96)
    assert int(ruled.low_demand_gap_extended.sel(time=winter).min()) == 1
    assert int(ruled.low_demand_gap_extended.sum()) == 95
    assert int(ruled.acquisition_gap_extended.sel(time=winter).min()) == 1
    # Days outside the two long gaps are identical with and without the rule.
    outside = (ruled.low_demand_gap_extended == 0).values[:, 0, 0]
    np.testing.assert_array_equal(plain.etf.values[outside], ruled.etf.values[outside])
    assert "low_demand_gap_extended" not in plain and "low_demand_gap_json" not in plain.attrs
    record = json.loads(ruled.attrs["low_demand_gap_json"])
    assert [gap["admitted"] for gap in record["gaps"]] == [True, False]
    with pytest.raises(ValueError, match="requires the daily reference demand"):
        reconstruct(scenes, calendar, **options, low_demand_gap=dict(max_gap_days=160, max_demand_days=64))
    with pytest.raises(ValueError, match="requires max_gap_days and max_demand_days"):
        reconstruct(scenes, calendar, **options, demand=demand, low_demand_gap=dict(max_gap_days=160))


def test_low_demand_gap_is_judged_inside_each_partition():
    scenes, calendar, demand = _gap_scenes()
    # A boundary inside the winter gap leaves no gap to admit: each side is carried, as before.
    ruled = reconstruct(scenes, calendar, development_end="2015-12-31", acquisition_max_gap_days=64, boundary_carry=True,
                        demand=demand, low_demand_gap=dict(max_gap_days=160, max_demand_days=64))
    assert int(ruled.low_demand_gap_extended.sel(time=slice("2015-11-03", "2016-02-05")).max()) == 0
    assert ruled.boundary_extrapolated.sel(time="2015-12-31").item() == 1


def test_support_excludes_missing_development_but_ignores_test():
    dates = pd.date_range("2020-12-29", "2021-01-02")
    a = xr.DataArray(np.ones((5, 1, 2)), dims=("time", "y", "x"), coords={"time": dates, "y": [1], "x": [1, 2]})
    a[1, 0, 0] = np.nan
    a[-1, 0, 1] = np.nan
    forcing = xr.Dataset({k: a for k in ("effective_precip", "et", "E_t", "ndvi")})
    soil = xr.ones_like(a[0], dtype=bool).drop_vars("time")
    mask = complete_support(forcing, soil, "2020-12-29", "2020-12-31")
    np.testing.assert_array_equal(mask, [[False, True]])
    np.testing.assert_array_equal(paired_support([mask, soil]), mask)
    with pytest.raises(ValueError):
        paired_support([mask, soil.assign_coords(x=[2, 3])])


def test_precipitation_correction_is_bounded_and_flagged():
    raw = xr.DataArray([-.0005, -.1, 2., np.nan], dims="time", coords={"time": pd.date_range("2020-01-01", periods=4)}, name="rain")
    output, gate = precipitation_qc(raw, small_negative_tolerance_mm=.001, maximum_annual_correction_mm=.1)
    np.testing.assert_allclose(output.rain, [0, np.nan, 2, np.nan], equal_nan=True)
    np.testing.assert_array_equal(output.precipitation_qc, [1, 2, 0, 2])
    assert gate["passed"] and gate["small_negative_values"] == 1


def test_reference_initialization_is_missing(tmp_path):
    dates = pd.date_range("2014-01-01", "2015-01-02")
    source, output = tmp_path/"reference.nc", tmp_path/"initialized.nc"
    xr.DataArray(np.ones(len(dates))*.2, dims="time", coords={"time": dates}, name="reference_ssm").to_netcdf(source)
    prepend_cycles(source, output, "2014-01-01", "2015-01-02", source_year=2014,
        repeats=1, development_end="2014-12-31", reference=True, scoring_start="2014-02-01")
    with xr.open_dataset(output) as ds:
        assert ds.reference_ssm.sel(time=slice(None, "2014-01-31")).isnull().all()
        assert ds.reference_ssm.sel(time="2015-01-01").isnull()
        assert float(ds.reference_ssm.sel(time="2014-02-01")) == pytest.approx(.2)


@pytest.mark.parametrize("start", ["2013-03-31", "2013-04-25"])
def test_actual_2013_prefix_is_preserved_and_excluded_from_objective(tmp_path, start):
    from pysweb.workflow_protocol import initialize_inputs, FORCING_FILES
    from pysweb.swb.calibrate import SOIL_FILE_STEMS, _prepare_observation_context
    end = "2014-01-03"
    dates = pd.date_range(start, end)
    coords = dict(time=dates, lat=[-35.], lon=[146.])
    field = xr.DataArray(np.arange(len(dates), dtype=float)[:, None, None],
                         dims=("time", "lat", "lon"), coords=coords)
    mask = field[0].drop_vars("time").astype(bool) | True
    mask.attrs["development_end"] = end
    mask.astype("uint8").rename("development_support").to_netcdf(tmp_path/"development_support.nc")
    for name, filename in SOIL_FILE_STEMS.items():
        (mask.astype(float).expand_dims(layer=[1, 2])*.2).rename(name).to_netcdf(tmp_path/filename)
    tag = f"{start.replace('-', '')}_{end.replace('-', '')}"
    for stem, variable in FORCING_FILES.values():
        field.rename(variable).to_netcdf(tmp_path/f"{stem}_daily_{tag}.nc")
    field.rename("reference_ssm").to_netcdf(tmp_path/f"reference_ssm_daily_{tag}.nc")
    record, _ = initialize_inputs(tmp_path, start, end, "2014-01-01", end)
    assert record["simulation_start"] == start
    assert record["initial_state"] == "physical_field_capacity"
    assert record["initialization_mode"] == "actual_forcing_prefix"
    assert record["artificial_warmup_days"] == 0 and record["spinup"] is None
    assert record["spinup_days"] == (pd.Timestamp("2014-01-01")-pd.Timestamp(start)).days
    with xr.open_dataset(record["files"]["effective_precip"][0]) as ds:
        np.testing.assert_array_equal(ds.time.values, dates.values)
        np.testing.assert_array_equal(ds.effective_precipitation.values, field.values)
    values = field.values
    context = _prepare_observation_context(values, values, values, values, mask.values,
        spinup_days=record["spinup_days"], objective="cell")
    assert not context["obs_mask"][dates.year == 2013].any()
    assert context["obs_mask"][dates.year == 2014].all()
    assert context["obs_mask"].sum() == 3


def test_depth_and_weighted_cell_day_objective():
    np.testing.assert_array_equal(depth_weights([50, 150, 300, 600, 1000], [30, 750]), [20, 100, 150, 300, 150])
    model = xr.DataArray([[[0., 1.]], [[1., 0.]]], dims=("time", "y", "x"))
    reference = xr.full_like(model, .5)
    mask = xr.ones_like(model[0], dtype=bool)
    weights = mask.astype(float)*xr.DataArray([1., 3.], dims="x")
    result = cell_day_objective(model, reference, mask, weights)
    assert result["rmse"] == .5 and result["n_cell_days"] == 4
    model[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="frozen"):
        cell_day_objective(model, reference, mask, weights)


def test_metrics_own_and_common_support_are_explicit():
    dates = pd.date_range("2020-12-30", "2021-01-02")
    a = pd.DataFrame(dict(sim=[1, 2, 3, 4], continuous_trajectory_valid=[True]*4), index=dates)
    b = a.copy()
    b.loc[dates[1], "sim"] = np.nan
    obs = pd.DataFrame(dict(obs=[1, 1, 1, 1]), index=dates)
    rows = evaluate_series(dict(a=a, b=b), obs, pairs={"surface": dict(model="sim", observed="obs", units="m3 m-3")},
        phases={"development": ["2020-01-01", "2020-12-31"], "test": ["2021-01-01", "2021-12-31"]},
        scoring_starts=dict(a="2020-12-30", b="2020-12-30"))
    selected = rows[(rows.model == "a") & (rows.phase == "development") & (rows.period == "pooled")]
    assert selected.set_index("support").n.to_dict() == dict(own=2, common=1)
    assert metrics([1, 2], [1, 1])["pearson_r"] is None


def test_fixed_joint_probe_support():
    observations = pd.DataFrame(dict(a=np.ones(48)*.2, b=np.ones(48)*.3, qa=np.zeros(48), qb=np.zeros(48)),
        index=pd.date_range("2020-01-01", periods=48, freq="30min"))
    observations.loc[observations.index[:13], "qa"] = 1
    daily = aggregate_probe_storage(observations, columns=["a", "b"], weights_mm=[100, 200],
        minimum_joint_samples=36, expected_samples=48, qc_columns=["qa", "qb"])
    assert daily.joint_samples.iloc[0] == 35 and np.isnan(daily.storage_mm.iloc[0])


def test_configured_native_support_path(tmp_path, monkeypatch):
    from tests.workflows import test_native_workflow as existing
    configuration = existing.configuration
    def configured(path):
        config = configuration(path)
        config["forcing"] = {"peer_runs": []}
        return config
    monkeypatch.setattr(existing, "configuration", configured)
    existing.test_native_full_offline_workflow(tmp_path)
    with xr.open_dataset(tmp_path/"native/run_inputs/initialized/fit_mask.nc") as ds:
        assert ds.fit_mask.any()


def test_wet_dry_convergence_and_missing_history():
    dates = pd.date_range('2013-01-01','2014-12-31')
    data = xr.DataArray(np.zeros((len(dates),1,1)),dims=('time','y','x'),coords=dict(time=dates,y=[0],x=[0]))
    forcing = xr.Dataset(dict(effective_precip=data,et=data+3,E_t=data+2,ndvi=data+.5))
    soil = xr.Dataset({k: xr.DataArray(np.full((2,1,1),v),dims=('layer','y','x'),
        coords=dict(layer=[1,2],y=[0],x=[0])) for k,v in dict(porosity=.45,wilting_point=.12,
        available_water_capacity=.2,b_coefficient=4.5,conductivity_sat=8.).items()})
    soil = soil.assign_coords(layer_depth=('layer',[50.,200.]))
    mask = data[0].drop_vars('time').astype(bool) | True
    parameters = dict(diff_factor=1000.,root_beta=.96)
    gate,difference = verify_convergence(forcing,soil,mask,parameters,scoring_start='2014-01-01',
        development_end='2014-12-31',tolerance=.005,minimum_fraction=.99,solver_backend=SOLVER_BACKEND)
    assert not gate['passed'] and gate['initialization_days'] == 365
    # Rain-free initially empty deep layers cannot gain the legacy floor water.
    forcing['effective_precip'] = data + 6.
    gate, difference = verify_convergence(forcing,soil,mask,parameters,scoring_start='2014-01-01',
        development_end='2014-12-31',tolerance=.005,minimum_fraction=.99,solver_backend=SOLVER_BACKEND)
    assert gate['passed']
    assert np.isfinite(difference).all()
    forcing.et[30] = np.nan
    with pytest.raises(ValueError,match='missing forcing'):
        verify_convergence(forcing,soil,mask,parameters,scoring_start='2014-01-01',
            development_end='2014-12-31',tolerance=.005,minimum_fraction=.99,solver_backend=SOLVER_BACKEND)


def test_field_capacity_cycle_comparison_preserves_real_prefix(monkeypatch):
    """The longer comparison repeats artificial weather, never the real prefix."""
    from types import SimpleNamespace
    import pysweb.swb.solver as solver
    dates = pd.date_range('2012-01-02', periods=370)
    data = xr.DataArray(np.arange(370, dtype=float)[:, None, None],
        dims=('time','y','x'),coords=dict(time=dates,y=[0],x=[0]))
    forcing = xr.Dataset(dict(effective_precip=data,et=data*0+3,E_t=data*0+2))
    soil = xr.Dataset({k: xr.DataArray(np.full((2,1,1),v),dims=('layer','y','x'),
        coords=dict(layer=[1,2],y=[0],x=[0])) for k,v in dict(porosity=.45,wilting_point=.12,
        available_water_capacity=.2,b_coefficient=4.5,conductivity_sat=8.).items()})
    soil = soil.assign_coords(layer_depth=('layer',[50.,200.]))
    mask = data[0].drop_vars('time').astype(bool) | True
    calls = []
    def capture(precip, et, props, times, **kwargs):
        calls.append((precip.copy(), times, kwargs['initial_soil_moisture']))
        return SimpleNamespace(attrs=dict(forcing_valid=np.ones(len(times),bool),final_state=np.array([.2,.3])))
    monkeypatch.setattr(solver, 'soil_water_balance_1d', capture)
    arguments = dict(scoring_start=str((dates[-1]+pd.Timedelta(days=1)).date()),
        development_end='2014-12-31',tolerance=.005,minimum_fraction=.99,solver_backend='reference',
        mode='field_capacity_cycles',cycle_days=365)
    gate, difference = verify_convergence(forcing,soil,mask,dict(diff_factor=1000.,root_beta=.96),**arguments)
    assert gate['passed'] and gate['mode'] == 'field_capacity_cycles'
    assert calls[0][2] is None and calls[1][2] is None
    np.testing.assert_array_equal(calls[0][0], np.arange(370))
    np.testing.assert_array_equal(calls[1][0], np.r_[np.arange(365),np.arange(370)])
    assert calls[0][1][-1] == calls[1][1][-1]
    assert len(calls[1][1]) == 735
    assert (difference == 0).all()
    with pytest.raises(ValueError, match='cycle_days'):
        verify_convergence(forcing,soil,mask,dict(diff_factor=1000.,root_beta=.96),
            **{**arguments,'cycle_days':364})


@pytest.fixture
def l7_gap_inputs(tmp_path):
    import rasterio
    from rasterio import Affine
    records=[]
    # Two half-years, with a near-date original donor for each target. Identical
    # physical fields make the withholding result known without fitting errors.
    for i,date in enumerate(['2014-02-01','2014-02-17','2014-08-01','2014-08-17']):
        raw=tmp_path/f'LE07_092084_{pd.Timestamp(date):%Y%m%d}.tif'
        mask=tmp_path/f'mask_{i}.tif'
        y,x=np.indices((40,40))
        values=np.array([40000+x+y,15000+2*x+y,20000+2*x+y,np.zeros_like(x),np.zeros_like(x)],dtype='uint16')
        gap=np.zeros((40,40),dtype='uint8')
        if i%2==0:
            gap[15:25,20]=1
            values[:3,gap.astype(bool)]=0
        profile=dict(driver='GTiff',width=40,height=40,crs='EPSG:32655',transform=Affine(30,0,400005,0,-30,-3800005))
        with rasterio.open(raw,'w',count=5,dtype='uint16',**profile) as dst:
            dst.write(values)
            dst.descriptions=('ST_B6','SR_B3','SR_B4','QA_PIXEL','QA_RADSAT')
        with rasterio.open(mask,'w',count=2,dtype='uint8',**profile) as dst:
            dst.write(np.array([gap,np.ones_like(gap)]))
        records.append({**scene(str(raw.stem),date,cloud=i%2), 'file':str(raw),'gap_mask_file':str(mask)})
    config=dict(start='2014-01-01',end='2014-12-31',min_common=16,max_window=9,
        validation=dict(years=[2014],minimum_passed_scenes=2,crop_pixels=40,stripe_shift_rows=7,border_pixels=2,
            min_scored_pixels=5,minimum_fill_fraction=.8,LST_RMSE_max_K=3.,LST_absolute_bias_max_K=1.,NDVI_RMSE_max=.1))
    return records, config


def test_l7_file_gate_and_receipt_reject_mutation(tmp_path, l7_gap_inputs):
    import rasterio
    from pysweb.ssebop.preprocessing import prepare_l7, read_verified_product
    records, config = l7_gap_inputs
    outputs=prepare_l7(records,tmp_path/'processed',config,development_end='2014-12-31')
    product=read_verified_product(outputs[records[0]['file']],records[0]['file'])
    assert product.lst_K_provenance.values[20,20] == 2
    from pysweb.ssebop.api import process_landsat_scene
    from pysweb.io.grids import open_template
    template=open_template(records[0]['file'])
    delta=(template.astype(float)+10).expand_dims(dayofyear=[32])
    (tmp_path/'etf').mkdir()
    (tmp_path/'ndvi').mkdir()
    process_landsat_scene(records[0]['file'],'auto','ndvi','SR_B3','SR_B4',False,None,
        delta,template.rio.crs,str(tmp_path/'etf'),str(tmp_path/'ndvi'),gapfill_product=outputs[records[0]['file']],tcold_method='legacy')
    with xr.open_dataset(tmp_path/'etf/auxiliary_2014-02-01.nc') as ds:
        assert ds.lst_K_provenance.values[20,20] == 2
        assert ds.original_support.values[20,20] == 0
    with rasterio.open(records[0]['file'],'r+') as dst:
        data=dst.read(1)
        data[0,0]+=1
        dst.write(data,1)
    with pytest.raises(ValueError,match='inputs changed'):
        read_verified_product(outputs[records[0]['file']],records[0]['file'])


def test_l7_gate_tests_first_scorable_scene(tmp_path, l7_gap_inputs):
    from pysweb.ssebop.preprocessing import prepare_l7
    records, config = l7_gap_inputs
    # The gap-free scene of the first half-year becomes the least cloudy one. Its withheld
    # stripes are empty, so it cannot be scored, as a snow-covered winter scene cannot.
    records = [dict(r) for r in records]
    records[0]["cloud_cover"], records[1]["cloud_cover"] = 1, 0
    old = {**config, "validation": {**config["validation"], "test_scene": "least_cloudy"}}
    with pytest.raises(ValueError, match="acceptance failed"):
        prepare_l7(records, tmp_path/"old", old, development_end="2014-12-31")
    gate = json.loads((tmp_path/"old"/"validation.json").read_text())
    assert [c["scored_pixels"] for c in gate["checks"]] == [0, 7]
    assert "unscorable_scenes_skipped" not in gate["checks"][0]
    outputs = prepare_l7(records, tmp_path/"new", config, development_end="2014-12-31")
    assert records[0]["file"] in outputs
    gate = json.loads((tmp_path/"new"/"validation.json").read_text())
    assert gate["passed"] and [c["date"] for c in gate["checks"]] == ["2014-02-01", "2014-08-01"]
    assert gate["checks"][0]["unscorable_scenes_skipped"] == [
        dict(scene_id=records[1]["scene_id"], date="2014-02-17", scored_pixels=0)]
    assert gate["checks"][1]["unscorable_scenes_skipped"] == []
    # A rule that no scene can satisfy records the least cloudy scene's failed check.
    strict = {**config, "validation": {**config["validation"], "min_scored_pixels": 1000}}
    with pytest.raises(ValueError, match="acceptance failed"):
        prepare_l7(records, tmp_path/"strict", strict, development_end="2014-12-31")
    gate = json.loads((tmp_path/"strict"/"validation.json").read_text())
    assert [c["date"] for c in gate["checks"]] == ["2014-02-17", "2014-08-01"]
    assert [len(c["unscorable_scenes_skipped"]) for c in gate["checks"]] == [1, 1]
    with pytest.raises(ValueError, match="test_scene"):
        bad = {**config, "validation": {**config["validation"], "test_scene": "any"}}
        prepare_l7(records, tmp_path/"bad", bad, development_end="2014-12-31")


def _with_later_first_half_scene(records, tmp_path):
    # A copy of the gappy first-half scene, later and cloudier, with its own files.
    import shutil
    extra = dict(records[0])
    for key in ("file", "gap_mask_file"):
        target = tmp_path/("extra_"+Path(extra[key]).name)
        shutil.copy(extra[key], target)
        extra[key] = str(target)
    extra.update(scene_id="LE07_092084_20140305", date="2014-03-05", cloud_cover=5)
    return [dict(r) for r in records] + [extra]


def test_l7_gate_accuracy_failure_is_not_shopped(tmp_path, l7_gap_inputs, monkeypatch):
    # A scene that can be scored and fails the accuracy limits counts as a failure:
    # the rule must not move on to a later scene of the same half-year.
    from pysweb.ssebop import preprocessing
    records, config = l7_gap_inputs
    records = _with_later_first_half_scene(records, tmp_path)
    # Seven withheld pixels can be scored in each gappy scene: a minimum equal to that count
    # also checks that a scene with exactly min_scored_pixels scored pixels counts as scorable.
    config = {**config, "validation": {**config["validation"], "min_scored_pixels": 7}}
    real, scored = preprocessing.withheld_check, []
    def inaccurate_first(original, donors, gaps, rules, **options):
        result = real(original, donors, gaps, rules, **options)
        scored.append(result["scored_pixels"])
        if len(scored) == 1:
            result.update(passed=False, LST_RMSE_K=99.0)
        return result
    monkeypatch.setattr(preprocessing, "withheld_check", inaccurate_first)
    with pytest.raises(ValueError, match="acceptance failed"):
        preprocessing.prepare_l7(records, tmp_path/"accuracy", config, development_end="2014-12-31")
    gate = json.loads((tmp_path/"accuracy"/"validation.json").read_text())
    assert scored == [7, 7]
    assert [c["date"] for c in gate["checks"]] == ["2014-02-01", "2014-08-01"]
    assert gate["checks"][0]["passed"] is False and gate["checks"][0]["unscorable_scenes_skipped"] == []


def test_l7_gate_skips_scene_whose_fill_fails(tmp_path, l7_gap_inputs, monkeypatch):
    # The rule as coded: a scene counts as scorable when at least min_scored_pixels withheld
    # pixels are filled and scored. A scene whose donors fill too few of its withheld pixels
    # is skipped like a snow-covered scene, and the skip is recorded with its scored count.
    from pysweb.ssebop import preprocessing
    records, config = l7_gap_inputs
    records = _with_later_first_half_scene(records, tmp_path)
    real = preprocessing.donors_for
    monkeypatch.setattr(preprocessing, "donors_for",
                        lambda target, *a, **k: [] if target["date"] == "2014-02-01" else real(target, *a, **k))
    old = {**config, "validation": {**config["validation"], "test_scene": "least_cloudy"}}
    with pytest.raises(ValueError, match="acceptance failed"):
        preprocessing.prepare_l7(records, tmp_path/"old", old, development_end="2014-12-31")
    preprocessing.prepare_l7(records, tmp_path/"new", config, development_end="2014-12-31")
    gate = json.loads((tmp_path/"new"/"validation.json").read_text())
    assert gate["passed"]
    first = gate["checks"][0]
    assert first["date"] == "2014-03-05" and first["passed"]
    assert first["unscorable_scenes_skipped"][0] == dict(scene_id=records[0]["scene_id"], date="2014-02-01", scored_pixels=0)


def test_prepare_l7_thermal_limits(tmp_path, l7_gap_inputs, monkeypatch):
    from pysweb.ssebop import preprocessing
    records, rule = l7_gap_inputs
    folder = tmp_path / 'processed'
    def prepare(**options):
        files = preprocessing.prepare_l7(records, folder, rule, development_end=rule['end'], **options)
        return files, json.loads((folder / 'validation.json').read_text())

    files, gate = prepare()
    plain = {raw: Path(path).read_bytes() for raw, path in files.items()}
    assert 'lst_limits' not in gate['inputs']
    for path in files.values():
        Path(path).unlink()  # Compare freshly written product bytes at the same receipt path.
    files, explicit_none = prepare(lst_limits=None)
    assert explicit_none == gate and {raw: Path(path).read_bytes() for raw, path in files.items()} == plain

    limits = {str(Path(r['file']).resolve()): (245. + i, 340.) for i, r in enumerate(records)}
    reads = []
    original_read = preprocessing._read
    def checked_read(record, template=None, crop_size=None, **options):
        assert options['lst_limits'] == limits[str(Path(record['file']).resolve())]
        reads.append((record['scene_id'], template is not None, crop_size is not None))
        return original_read(record, template, crop_size, **options)
    monkeypatch.setattr(preprocessing, '_read', checked_read)
    files, screened = prepare(lst_limits=limits)
    assert screened['identity'] != gate['identity']
    assert screened['inputs']['lst_limits'] == {k: list(v) for k, v in limits.items()}
    assert {r[0] for r in reads if r[2]} == {records[i]['scene_id'] for i in (0, 2)}
    assert {r[0] for r in reads if r[1]} == {r['scene_id'] for r in records}
    assert {r[0] for r in reads if not r[1] and not r[2]} == {r['scene_id'] for r in records}
    for path in files.values():
        with xr.open_dataset(path) as ds:
            assert ds.attrs['gapfill_identity'] == screened['identity']


@pytest.mark.parametrize('use_product', [False, True], ids=['raw', 'gapfill'])
def test_process_landsat_scene_thermal_limits(tmp_path, l7_gap_inputs, use_product, monkeypatch):
    import rasterio
    from pysweb.ssebop import api
    from pysweb.ssebop.preprocessing import prepare_l7
    records, rule = l7_gap_inputs
    target = records[0]['file']
    with rasterio.open(target, 'r+') as src:
        st = src.read(1)
        st[0, :2] = [293, 60854]  # Approximately 150 and 357 K.
        src.write(st, 1)
    product = None
    if use_product:
        product = prepare_l7(records, tmp_path/'processed', rule, development_end=rule['end'])[target]
    template = api.read_geotiff_bands(target)['ST_B6']
    dt = xr.full_like(template, 8.).expand_dims(dayofyear=[32])
    def cold_boundary(lst, ndvi, dt, **kwargs):
        assert lst[0, :2].isnull().all() and ndvi[0, :2].isnull().all()
        return lst - 4.
    monkeypatch.setattr(api, 'tcold_fano_simple_xr', cold_boundary)
    _, etf, ndvi = api.process_landsat_scene(target, 'auto', 'ndvi', 'auto', 'auto', False, None,
        dt, template.rio.crs, str(tmp_path), str(tmp_path), tcold_method='legacy',
        gapfill_product=product, lst_limits=(245., 340.))
    with xr.open_dataset(tmp_path/'auxiliary_2014-02-01.nc') as ds:
        np.testing.assert_array_equal(ds.attrs['lst_limits_K'], [245, 340])
        assert ds.lst_K[0, :2].isnull().all() and ds.lst_K[0, 2].notnull()
        assert ds.original_support[0, :2].sum() == 0 and ds.original_support[0, 2] == 1
        assert bool(ds.lst_K[20, 20].notnull()) == use_product
    for path in (etf, ndvi):
        with rasterio.open(path) as src:
            values = src.read(1)
            assert np.isnan(values[0, :2]).all() and np.isfinite(values[0, 2])


def test_prepare_gapfill_reuses_verified_products(tmp_path, l7_gap_inputs, monkeypatch):
    import socket
    from datetime import datetime, timezone
    from pysweb import site_workflow
    from pysweb.ssebop import preprocessing

    records, rule = l7_gap_inputs
    manifest = tmp_path / 'catalogue.json'
    manifest.write_text(json.dumps(dict(scenes=records)))
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(dict(config='site.toml', destination='delivery',
                                         development_end='2014-12-31')))
    base = tmp_path / 'work'
    cfg = dict(run=dict(name=base.name, root=str(tmp_path), sensors=['LE07'], end=rule['end']),
               landsat=dict(manifest_file=str(manifest), wrs=[92, 84], gapfill=rule))
    monkeypatch.setattr(site_workflow, 'load_config', lambda path: cfg)
    monkeypatch.setenv('PBS_JOBID', 'test-job')
    monkeypatch.setattr(site_workflow, 'run_plan', lambda *a: pytest.fail('Ran a site stage'))
    argv = ['--plan', str(plan_path), '--prepare-gapfill']
    with pytest.raises(SystemExit) as error:
        site_workflow.main([*argv, '--stages', 'retrieve'])
    assert error.value.code == 2
    assert site_workflow.main([*argv, '--dry-run']) == 0
    assert not base.exists()
    with site_workflow.site_lock(base), pytest.raises(RuntimeError, match='writer'):
        site_workflow.main(argv)

    connect = socket.socket.connect
    fill = preprocessing.fill_bands
    fill_calls = []

    def counted_fill(*args, **kwargs):
        assert socket.socket.connect is not connect
        fill_calls.append(1)
        return fill(*args, **kwargs)

    monkeypatch.setattr(preprocessing, 'fill_bands', counted_fill)
    assert site_workflow.main(argv) == 0
    count = len(fill_calls)
    assert count > 0
    summary = json.loads((base / 'gapfill-prepared.json').read_text())
    assert summary['scenes_selected'] == summary['landsat7_products'] == len(records)
    assert summary['job_id'] == 'test-job' and summary['seconds'] >= 0
    assert datetime.fromisoformat(summary['finished_at']).tzinfo == timezone.utc
    assert {p.name for p in base.iterdir()} == {'.writer.lock', 'l7_preprocessed', 'gapfill-prepared.json'}
    expected = json.loads((base / 'l7_preprocessed/products.json').read_text())['products']
    mtimes = {path: Path(path).stat().st_mtime_ns for path in expected.values()}

    selected, products = site_workflow.landsat_products(site_workflow.load_plan(plan_path))
    assert selected == records and products == expected
    assert len(fill_calls) == count
    assert {path: Path(path).stat().st_mtime_ns for path in products.values()} == mtimes


def test_cross_sensor_gapfill_products_and_retrieval(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from pysweb.ssebop.api import process_landsat_scene
    from pysweb.ssebop.preprocessing import prepare_l7, read_verified_product
    from pysweb.ssebop.quality import landsat_c2_l2_bands

    records = []
    profile = dict(driver="GTiff", width=13, height=9, crs="EPSG:32655", transform=from_origin(400005, 3800005, 30, 30))
    columns = [3, 6, 9]
    donor_sensors = ["LE07", "LT05", "LC08"]
    for i, sensor in enumerate(["LE07", *donor_sensors]):
        date = f"2014-01-0{i+1}"
        raw = tmp_path / f"{sensor}_{date}.tif"
        record = {**scene(raw.stem, date, sensor=sensor), "file": str(raw)}
        values = np.stack([np.full((9, 13), dn, dtype="uint16") for dn in (40000, 15000, 20000, 0, 0)])
        # Each donor has a known optical increment at exactly one of the target gaps.
        values[:3, 3, columns] = 0
        if i:
            values[:3, 3, columns[i-1]] = [40000, 16000, 21000]
        if i == 1:
            # A known donor NIR error on the shifted stripe also tests the units used by withholding.
            values[2, 5, columns] += 1000
        with rasterio.open(raw, "w", count=5, dtype="uint16", **profile) as dst:
            dst.write(values)
            dst.descriptions = (*landsat_c2_l2_bands(sensor), "QA_PIXEL", "QA_RADSAT")
        if sensor == "LE07":
            gap = np.zeros((9, 13), dtype="uint8")
            if i == 0:
                gap[3, columns] = 1
            mask = tmp_path / f"{raw.stem}_gap.tif"
            with rasterio.open(mask, "w", count=2, dtype="uint8", **profile) as dst:
                dst.write(np.stack([gap, np.ones_like(gap)]))
            record["gap_mask_file"] = str(mask)
        records.append(record)

    config = dict(start="2014-01-01", end="2014-12-31", donor_sensors=donor_sensors,
        min_common=4, max_window=3, skip_complete=True, validation=dict(years=[2014],
        allow_missing_half_years=True, minimum_passed_scenes=1, stripe_shift_rows=2, border_pixels=0,
        min_scored_pixels=3, minimum_fill_fraction=1., LST_RMSE_max_K=.001, LST_absolute_bias_max_K=.001, NDVI_RMSE_max=.05))
    folder = tmp_path / "processed"
    target = records[0]["file"]
    identities = []
    for options in ({}, {"cross_sensor": "roy2016"}, {"cross_sensor": "none"}):
        method = options.get("cross_sensor", "none")
        products = prepare_l7(records, folder, config, development_end=config["end"], **options)
        product = read_verified_product(products[target], target)
        identities.append(product.attrs["gapfill_identity"])
        # An unconverted product carries no method attribute, as before the conversion existed.
        assert product.attrs.get("cross_sensor") == (method if method != "none" else None)
        assert product.scan_gap_candidate.sum() == 3
        for name, base, intercept, slope in (("red_reflectance", .2125, .0061, .9047),
                                             ("nir_reflectance", .35, .0412, .8462)):
            level = intercept + slope * base if method == "roy2016" else base
            np.testing.assert_allclose(product[name][0, 0], level)
            gain = slope if method == "roy2016" else 1.
            np.testing.assert_allclose(product[name][3, columns], level + .0275 * np.array([gain, gain, 1.]))
        r, n = float(product.red_reflectance[0, 0]), float(product.nir_reflectance[0, 0])
        n_est = n + .0275 * (.8462 if method == "roy2016" else 1.)
        expected_rmse = (n_est - r) / (n_est + r) - (n - r) / (n + r)
        gate = json.loads((folder / "validation.json").read_text())
        np.testing.assert_allclose(gate["checks"][0]["NDVI_RMSE"], expected_rmse)
        delta = xr.full_like(product.lst_K, 10.).expand_dims(dayofyear=[1])
        args = dict(tif_path=target, lst_band="auto", ndvi_band="ndvi", red_band="auto", nir_band="auto",
            apply_water_mask=False, water_mask=None, dt_clim=delta, template_crs=product.rio.crs,
            etf_dir=str(tmp_path), ndvi_dir=str(tmp_path), gapfill_product=products[target], tcold_method="legacy")
        other = "roy2016" if method == "none" else "none"
        with pytest.raises(ValueError, match="cross_sensor"):
            process_landsat_scene(**args, cross_sensor=other)
        process_landsat_scene(**args, **options)
        with xr.open_dataset(tmp_path / "auxiliary_2014-01-01.nc") as ds:
            assert ds.attrs.get("cross_sensor") == (method if method != "none" else None)
            np.testing.assert_array_equal(ds.red_reflectance, product.red_reflectance)
            np.testing.assert_array_equal(ds.nir_reflectance, product.nir_reflectance)
            red, nir = product.red_reflectance, product.nir_reflectance
            np.testing.assert_allclose(ds.ndvi_observed, (nir - red) / (nir + red))
    assert identities[0] == identities[2] and identities[0] != identities[1]


def test_l7_similar_pixel_products_use_other_missions_on_both_sides_of_the_boundary(tmp_path):
    import rasterio
    from rasterio import Affine
    from pysweb.ssebop.preprocessing import prepare_l7, read_verified_product
    y, x = np.indices((40, 40))
    profile = dict(driver='GTiff', width=40, height=40, crs='EPSG:32655', transform=Affine(30, 0, 400005, 0, -30, -3800005))
    records = []

    def write(sensor, date, gap=None, shift=0, grid=profile):
        names = ('ST_B6', 'SR_B3', 'SR_B4') if sensor == 'LE07' else ('ST_B10', 'SR_B4', 'SR_B5')
        raw = tmp_path/f'{sensor}_092084_{pd.Timestamp(date):%Y%m%d}.tif'
        # Landsat 8 quality value 21824 is clear; zero is clear for Landsat 7 in this fixture.
        quality = np.full(x.shape, 21824 if sensor != 'LE07' else 0)
        values = np.array([40000 + x + y + shift, 15000 + 2*x + y, 20000 + 2*x + y, quality, np.zeros_like(x)], dtype='uint16')
        record = {**scene(str(raw.stem), date, sensor=sensor), 'file': str(raw)}
        if gap is not None:
            values[:3, gap.astype(bool)] = 0
            mask = tmp_path/f'{raw.stem}_gap.tif'
            with rasterio.open(mask, 'w', count=2, dtype='uint8', **grid) as dst:
                dst.write(np.array([gap, np.ones_like(gap)]))
            record['gap_mask_file'] = str(mask)
        with rasterio.open(raw, 'w', count=5, dtype='uint16', **grid) as dst:
            dst.write(values)
            dst.descriptions = (*names, 'QA_PIXEL', 'QA_RADSAT')
        records.append(record)
        return record

    stripes = np.zeros((40, 40), dtype='uint8')
    stripes[15:19] = 1
    none = np.zeros((40, 40), dtype='uint8')
    early = write('LE07', '2020-06-01', stripes)
    # The same pixels under the southern definition of the zone: the false northing differs by 10,000,000 m.
    southern = {**profile, 'crs': 'EPSG:32755', 'transform': Affine(30, 0, 400005, 0, -30, -3800005 + 1e7)}
    write('LC08', '2020-06-09', shift=300, grid=southern)
    complete = write('LE07', '2020-11-20', none)
    late = write('LE07', '2021-02-01', stripes)
    write('LC09', '2021-02-09', shift=-200)
    config = dict(start='2020-01-01', end='2021-12-31', method='similar_pixel', donor_sensors=['LE07', 'LC08', 'LC09'],
        partition='both', skip_complete=True, min_common=100, max_window=15, spatial_max_run=6, donor_lst_sd_max_K=8.,
        validation=dict(years=[2020, 2021], allow_missing_half_years=True, minimum_passed_scenes=2, crop_pixels=40,
            stripe_shift_rows=7, border_pixels=2, min_scored_pixels=5, minimum_fill_fraction=.8,
            LST_RMSE_max_K=1., LST_absolute_bias_max_K=.5, NDVI_RMSE_max=.05))
    with pytest.raises(ValueError, match='holdout'):
        prepare_l7(records, tmp_path/'refused', {**config, 'partition': 'development'}, development_end='2020-12-31')
    outputs = prepare_l7(records, tmp_path/'processed', config, development_end='2020-12-31')
    assert set(outputs) == {early['file'], late['file']} and complete['file'] not in outputs
    with xr.open_dataset(tmp_path/'processed'/(Path(early['file']).stem+'.nc')) as written:
        assert written.lst_K.encoding['zlib'] and written.lst_K_provenance.encoding['zlib']  # lossless compression
    for record, donor in ((early, 'LC08_092084_20200609'), (late, 'LC09_092084_20210209')):
        product = read_verified_product(outputs[record['file']], record['file'])
        assert json.loads(product.attrs['donors']) == [donor]  # never a donor from the other side of 2020-12-31
        assert product.attrs['gapfill_method'] == 'similar_pixel'
        assert (product.lst_K_provenance.values[15:19] == 2).all()
        expected = (40000 + x + y)*.00341802 + 149
        np.testing.assert_allclose(product.lst_K.values[15:19], expected[15:19], atol=0.05)
        assert product.original_support.values[16, 5] == 0 and product.original_support.values[5, 5] == 1
    gate = json.loads((tmp_path/'processed/validation.json').read_text())
    assert gate['passed'] and sum(bool(c.get('missing_scene')) for c in gate['checks']) == 1
    # A donor of another zone cannot be placed on the target grid without resampling and stops the site.
    foreign = write('LC08', '2020-05-24', shift=300, grid={**profile, 'crs': 'EPSG:32656'})
    with pytest.raises(ValueError, match='share source CRS'):
        prepare_l7(records, tmp_path/'foreign', config, development_end='2020-12-31')
    records.remove(foreign)
    donor_file = next(r['file'] for r in records if r['sensor'] == 'LC08')
    with rasterio.open(donor_file, 'r+') as dst:
        data = dst.read(1)
        data[0, 0] += 1
        dst.write(data, 1)
    with pytest.raises(ValueError, match='inputs changed'):
        read_verified_product(outputs[early['file']], early['file'])


def test_calendar_climatology_requires_full_source_and_ignores_holdout():
    from tests.io.test_native_grids import raster
    from rasterio import Affine
    from pysweb.ssebop.scene_protocol import calendar_day_dt
    dates=pd.date_range('2014-01-01','2015-12-31')
    grid=raster(np.ones((2,2)),Affine(.1,0,146,0,-.1,-34),'EPSG:4326')
    fields={k:(grid*v).expand_dims(time=dates).copy() for k,v in dict(tmax=30.,tmin=15.,rs=20.,ea=1.5).items()}
    for field in fields.values():
        field.loc[dict(time=slice('2015-01-01',None))]=np.nan
    dt=calendar_day_dt(fields,grid*100,grid*-34,'2025-03-01',start='2014-01-01',end='2014-12-31')
    assert np.isfinite(dt).all()
    fields['tmax']=fields['tmax'].drop_sel(time='2014-03-01')
    with pytest.raises(ValueError,match='missing calendar'):
        calendar_day_dt(fields,grid*100,grid*-34,'2025-03-01',start='2014-01-01',end='2014-12-31')


def test_screened_scene_workflow_offline(tmp_path):
    import json
    from pathlib import Path
    import rasterio
    from rasterio import Affine
    from rasterio.warp import transform_bounds
    from tests.io.test_native_grids import raster
    from pysweb.ssebop.scene_protocol import run_scene_workflow
    transform=Affine(30,0,496160,0,-30,6103840)
    source_grid=raster(np.ones((256,256)),transform)
    target=source_grid.isel(x=slice(122,134),y=slice(122,134))
    extent=list(transform_bounds(target.rio.crs,'EPSG:4326',*target.rio.bounds(),densify_pts=21))
    scenes=[]
    for day in ['2014-06-01','2014-06-05']:
        path=tmp_path/f'LC08_001001_{day.replace("-","")}.tif'
        data=np.stack([np.full((256,256),42000),np.full((256,256),12000),np.full((256,256),23000),
            np.zeros((256,256)),np.zeros((256,256))]).astype('uint16')
        with rasterio.open(path,'w',driver='GTiff',width=256,height=256,count=5,dtype='uint16',crs=source_grid.rio.crs,transform=transform) as dst:
            dst.write(data)
            dst.descriptions=('ST_B10','SR_B4','SR_B5','QA_PIXEL','QA_RADSAT')
        scenes.append(str(path))
    dem=tmp_path/'dem.tif'
    (source_grid*100).rio.to_raster(dem)
    landcover=tmp_path/'worldcover.tif'
    (source_grid*40).rio.to_raster(landcover)
    geographic=raster(np.ones((6,6)),Affine(.1,0,8.7,0,-.1,55.3),'EPSG:4326')
    dates=pd.date_range('2014-01-01','2014-12-31')
    files={}
    for name,value in dict(tmax=30.,tmin=15.,rs=20.,ea=1.5,et_tall_crop=4.).items():
        path=tmp_path/f'{name}.nc'
        (geographic*value).expand_dims(time=dates).rename(name).to_netcdf(path)
        files[name]=str(path)
    padding=dict(primary_bounds=[497120,6097120,502880,6102880],comparison_bounds=list(source_grid.rio.bounds()),
        crs='EPSG:32632',maximum_fallback_fraction=1e-8,minimum_agreement=.99,maximum_p99_difference=.01)
    protocol=dict(development_end='2014-12-31',climatology_start='2014-01-01',climatology_end='2014-12-31',
        meteorology_files=files,scene_cache_dir=str(tmp_path/'cache'),padding=padding,landcover_file=str(landcover))
    output=run_scene_workflow(date_range='2014-06-01 to 2014-06-05',scene_files=scenes,gapfill_products={},
        dem=str(dem),output_dir=tmp_path/'seb',extent=extent,protocol=protocol,
        reconstruction=dict(acquisition_max_gap_days=64,boundary_carry=True),workers=1)
    with xr.open_dataset(output,decode_coords='all') as ds:
        assert ds.sizes['time']==5 and ds.sizes['scene_time']==2
        assert ds.ET.notnull().any()
        assert {'original_supported','reconstructed','dt_K','cold_boundary_fallback_fraction'} <= set(ds)
        assert ds.rio.crs == source_grid.rio.crs
        assert ds.attrs['tcold_method'] == 'worldcover_fano'
        assert ds.worldcover_class.min() == 40
    # Cached retrievals must invalidate when categorical input content changes,
    # even if the replacement class has the same reference eligibility.
    from pysweb.ssebop.scene_protocol import _retrieve_scene
    receipt=tmp_path/'cache'/Path(scenes[0]).stem/'2014-06-01.json'
    fingerprint=json.loads(receipt.read_text())['fingerprint']
    original_mtime=receipt.stat().st_mtime_ns
    _retrieve_scene(scenes[0])
    assert receipt.stat().st_mtime_ns == original_mtime
    (source_grid*30).rio.to_raster(landcover)
    _retrieve_scene(scenes[0])
    assert json.loads(receipt.read_text())['fingerprint'] != fingerprint
    ruled=run_scene_workflow(date_range='2014-06-01 to 2014-06-05',scene_files=scenes,gapfill_products={},
        dem=str(dem),output_dir=tmp_path/'ruled',extent=extent,protocol=protocol,
        reconstruction=dict(acquisition_max_gap_days=64,boundary_carry=True,
            low_demand_gap=dict(max_gap_days=160,max_demand_days=64)),workers=1)
    assert json.loads((tmp_path/'ruled'/'low-demand-gaps.json').read_text())['gaps'] == []
    with xr.open_dataset(ruled,decode_coords='all') as ds, xr.open_dataset(output,decode_coords='all') as plain:
        assert int(ds.low_demand_gap_extended.max()) == 0
        np.testing.assert_array_equal(ds.ET.values, plain.ET.values)
    with pytest.raises(ValueError,match='before first supported scene'):
        run_scene_workflow(date_range='2014-05-31 to 2014-06-05',scene_files=scenes,gapfill_products={},
            dem=str(dem),output_dir=tmp_path/'early',extent=extent,
            protocol={**protocol,'require_supported_start':True},
            reconstruction=dict(acquisition_max_gap_days=64,boundary_carry=True),workers=1)
    # Landsat 8 scenes are never converted: a requested conversion leaves their cache entries untouched.
    previous = json.loads(receipt.read_text())
    assert 'cross_sensor' not in previous['config']
    untouched = receipt.stat().st_mtime_ns
    common = dict(date_range='2014-06-01 to 2014-06-05', gapfill_products={}, dem=str(dem), extent=extent,
        protocol=protocol, reconstruction=dict(acquisition_max_gap_days=64, boundary_carry=True))
    converted = run_scene_workflow(scene_files=scenes, output_dir=tmp_path/'converted', cross_sensor='roy2016', **common)
    assert json.loads(receipt.read_text()) == previous and receipt.stat().st_mtime_ns == untouched
    with xr.open_dataset(converted) as ds, xr.open_dataset(output) as plain:
        assert ds.attrs['cross_sensor'] == 'roy2016' and 'cross_sensor' not in plain.attrs
        np.testing.assert_array_equal(ds.ET.values, plain.ET.values)
    with pytest.raises(ValueError, match='cross_sensor'):
        run_scene_workflow(scene_files=scenes, output_dir=tmp_path/'unknown', cross_sensor='unknown', **common)
    # Landsat 7 scenes of the same content take the conversion through the scene workflow: the key reaches the
    # retrieval, the cache identity changes with it, and switching back restores the unconverted values.
    sevens = []
    for scene in scenes:
        path = tmp_path/Path(scene).name.replace('LC08', 'LE07')
        with rasterio.open(scene) as src, rasterio.open(path, 'w', **src.profile) as dst:
            dst.write(src.read())
            dst.descriptions = ('ST_B6', 'SR_B3', 'SR_B4', 'QA_PIXEL', 'QA_RADSAT')
        sevens.append(str(path))
    red, nir = 12000*.0000275-.2, 23000*.0000275-.2
    levels = {'none': (nir-red)/(nir+red)}
    red, nir = .0061+.9047*red, .0412+.8462*nir
    levels['roy2016'] = (nir-red)/(nir+red)
    seven_receipt = tmp_path/'cache'/Path(sevens[0]).stem/'2014-06-01.json'
    fingerprints, finals = {}, {}
    for step, method in enumerate(('none', 'roy2016', 'none')):
        options = {} if method == 'none' else dict(cross_sensor=method)
        result = run_scene_workflow(scene_files=sevens, output_dir=tmp_path/f'seven_{step}', **options, **common)
        record = json.loads(seven_receipt.read_text())
        assert record['config'].get('cross_sensor', 'none') == method
        fingerprints.setdefault(method, record['fingerprint'])
        assert record['fingerprint'] == fingerprints[method]
        with xr.open_dataset(seven_receipt.parent/'etf'/'auxiliary_2014-06-01.nc') as ds:
            assert ds.attrs.get('cross_sensor', 'none') == method
            np.testing.assert_allclose(ds.ndvi_observed.max(), levels[method], rtol=1e-6)
        with xr.open_dataset(result) as ds:
            assert ds.attrs.get('cross_sensor', 'none') == method
        # The manifest of the daily product carries the key as well.
        final = json.loads(Path(str(result)+'.manifest.json').read_text())
        assert final['config'].get('cross_sensor', 'none') == method
        finals.setdefault(method, final['fingerprint'])
        assert final['fingerprint'] == finals[method]
    assert fingerprints['none'] != fingerprints['roy2016'] and finals['none'] != finals['roy2016']

    # Only the limited scene changes receipt in a mixed-mission run.
    mixed = [sevens[0], scenes[1]]
    eight_receipt = tmp_path/'cache'/Path(scenes[1]).stem/'2014-06-05.json'
    def receipts():
        return [(p.read_bytes(), p.stat().st_mtime_ns) for p in (seven_receipt, eight_receipt)]
    plain = run_scene_workflow(scene_files=mixed, output_dir=tmp_path/'mixed', **common)
    before = receipts()
    assert all('lst_limits' not in json.loads(raw)['config'] for raw, _ in before)
    run_scene_workflow(scene_files=mixed, output_dir=tmp_path/'mixed', lst_limits=None, **common)
    assert receipts() == before
    pair = {str(Path(sevens[0]).resolve()): (245., 340.)}
    limited = run_scene_workflow(scene_files=mixed, output_dir=tmp_path/'limited', lst_limits=pair, **common)
    after = receipts()
    assert after[1] == before[1]
    seven = json.loads(after[0][0])
    assert seven['config']['lst_limits'] == [245., 340.]
    assert seven['fingerprint'] != json.loads(before[0][0])['fingerprint']
    with xr.open_dataset(seven_receipt.parent/'etf'/'auxiliary_2014-06-01.nc') as ds:
        np.testing.assert_array_equal(ds.attrs['lst_limits_K'], [245., 340.])
    plain_manifest = json.loads(Path(str(plain)+'.manifest.json').read_text())
    limited_manifest = json.loads(Path(str(limited)+'.manifest.json').read_text())
    assert 'lst_limits' not in plain_manifest['config']
    assert limited_manifest['fingerprint'] != plain_manifest['fingerprint']


@pytest.mark.parametrize("spinup_enabled, rule_record", [(True, None), (False, None), (False, "named"), (False, "written")])
def test_configured_spinup_products_and_endpoint_operator(tmp_path, monkeypatch, spinup_enabled, rule_record):
    """Run real orchestration, convergence, fitting, reproduction and extraction.

    The last 2 cases run under a reference record of the aridity rule: one that the configuration names, and one
    that the workflow wrote for a run that is no configured study. The fit takes the cells of its own support,
    the products carry the factor and the identity of the record, and the acceptance of the fit is bound to it.
    """
    from tests.io.test_native_grids import raster
    from rasterio import Affine
    from pyproj import Transformer
    from pysweb.workflow_native import run_native
    from pysweb.workflow_protocol import FORCING_FILES, write_support
    from pysweb.swb.calibrate import SOIL_FILE_STEMS
    from pysweb.evaluation import extract_point
    from pysweb.io.provenance import atomic_json
    import json
    base = tmp_path/'spinup'
    coarse, fine = base/'calibration_inputs', base/'run_inputs'
    dates = pd.date_range('2014-01-01','2015-01-05')
    geographic = raster(np.ones((2,2)),Affine(.01,0,9,0,-.01,55.04),'EPSG:4326')
    projected = raster(np.ones((2,2)),Affine(30,0,500000,0,-30,6100000))
    properties = dict(porosity=.45,wilting_point=.12,available_water_capacity=.2,
                      b_coefficient=4.5,conductivity_sat=8.)
    for folder,grid,calendar in ((coarse,geographic,dates[dates.year==2014]),(fine,projected,dates)):
        folder.mkdir(parents=True)
        if folder == coarse:
            grid=grid.rename(y='lat',x='lon').rio.set_spatial_dims(x_dim='lon',y_dim='lat')
        tag=f'{calendar[0]:%Y%m%d}_{calendar[-1]:%Y%m%d}'
        for name,(stem,variable) in FORCING_FILES.items():
            value={'et':3.,'E_t':2.,'ndvi':.6,'E_s':1.}.get(name,6.)
            array=(grid*value).expand_dims(time=calendar).rename(variable)
            array.attrs['units']='1' if name=='ndvi' else 'mm day-1'
            array.to_netcdf(folder/f'{stem}_daily_{tag}.nc')
        for name,value in properties.items():
            array=(grid*value).expand_dims(layer=[1,2]).rename(name)
            array=array.assign_coords(layer_depth=('layer',[50.,200.]))
            array.attrs['layer_bottoms_mm']=[50.,200.]
            array.to_netcdf(folder/SOIL_FILE_STEMS[name])
        if folder==coarse:
            reference=(grid*.12).expand_dims(time=calendar).rename('reference_ssm')
            if rule_record:
                # One cell lacks the reference on 2 days: it is still a cell of the fit.
                reference=reference.copy()
                reference.values[40:42,0,1]=np.nan
            reference.attrs['units']='m3 m-3'
            reference.to_netcdf(folder/f'reference_ssm_daily_{tag}.nc')
        write_support(folder,'2014-01-01',str(calendar[-1].date()),'2014-12-31')
    (base/'products').mkdir()
    (projected*3).expand_dims(time=dates).rename('ET').to_netcdf(base/'products/SSEBop_ET.nc')
    config=dict(run=dict(name='spinup',root=str(tmp_path),start='2014-01-01',end='2015-01-05',
        extent=[9,55.01,9.02,55.04],workers=1,state_timing='start',grid_mode='native',
        sensors=['LC08'],holdout_start='2015-01-01'),soil=dict(source='custom'),
        calibration=dict(enabled=True,start='2014-01-01',end='2014-12-31',max_iter=2,
            no_polish=True,serial_polish=True,solver_backend=SOLVER_BACKEND,seed=0,diff_bounds=[1000.,1000.],
            beta_bounds=[.96,.96]),
        model=dict(solver_backend=SOLVER_BACKEND),forcing=dict(peer_runs=[]),
        spinup=dict(enabled=spinup_enabled,source_year=2014,repeats=2,tolerance=.005,
                    minimum_fraction=.99,solver_backend=SOLVER_BACKEND))
    if rule_record == 'named':
        from pysweb.swb.references import aridity_reference
        rule = aridity_reference(.45, site='spinup', source=dict(name='Aridity index stated by the user'))
        atomic_json(tmp_path/'rule.json', rule)
        config['model']['reference_file'] = str(tmp_path/'rule.json')
    if rule_record == 'written':
        # A rain table with a development boundary follows the protocol and is no configured study: the
        # workflow wrote the record of the rule in the preprocess stage, which this test stands in for.
        from pysweb import aridity_bound
        from pysweb.io.grids import open_template
        from pysweb.workflow_native import configured_study, derives_dry_bound
        config['forcing'] = dict(precipitation=dict(effective_rainfall='smith1992'))
        config['model']['aridity_index'] = .45
        assert derives_dry_bound(config) and not configured_study(config)
        rule = aridity_bound.derive(base/'dry_bound', name='spinup', aridity_index=.45,
                                    grid=open_template(base/'products/SSEBop_ET.nc', 'ET'))
    # The fit hands its record and its cells to the check of the frozen cells.
    import pysweb.swb.references as reference_module
    checked, check = [], reference_module.check_frozen_support
    monkeypatch.setattr(reference_module, 'check_frozen_support', lambda reference, template, observed: (
        checked.append((reference['artifact_id'], template.shape, np.asarray(observed).tolist())),
        check(reference, template, observed))[1])
    run_native(config,['benchmark'])
    assert checked == ([(rule['artifact_id'], (2, 2), [[True, True], [True, True]])] if rule_record else [])
    assert not (base/'calibration.csv').exists()
    benchmark=json.loads((base/'calibration-benchmark.json').read_text())
    assert benchmark['cells']==4 and benchmark['simulated_days']==(1095 if spinup_enabled else 365)
    run_native(config,['calibrate','run'])
    acceptance=json.loads((base/'calibration-acceptance.json').read_text())
    assert acceptance['passed'] and acceptance['same_pair_count']
    # The acceptance names the reference of the run among its settings and its inputs.
    identity=acceptance['accepted_input_identity']
    accepted_reference=identity['config']['formulation']['reference_artifact_id']
    assert accepted_reference == (rule['artifact_id'] if rule_record else 'half-wilting-point-v1')
    record_files=[entry for entry in identity['inputs'] if str(entry['path']).endswith(('rule.json', 'dry_bound/reference.json'))]
    assert len(record_files) == (1 if rule_record else 0)
    for folder in (coarse,fine):
        for label in ('default','calibrated'):
            path=folder/'initialized'/f'{label}_convergence.json'
            if spinup_enabled:
                gate=json.loads(path.read_text())
                assert gate['passed'] and gate['initialization_days']==730
            else:
                assert not path.exists()
    product=base/'products/SWEB_RZSM.nc'
    longitude,latitude=Transformer.from_crs(projected.rio.crs,4326,always_xy=True).transform(
        projected.x.values[0],projected.y.values[0])
    table,operator=extract_point(product,longitude=longitude,latitude=latitude,depth_interval_mm=[30,200])
    assert len(table)==len(dates) and table.continuous_trajectory_valid.all()
    with xr.open_dataset(product) as ds:
        assert ds.sizes['time']==len(dates)
        if spinup_enabled:
            assert ds.initial_history_valid_default.astype(bool).all()
        else:
            assert 'initial_history_valid_default' not in ds
            np.testing.assert_allclose(ds.rzsm_default.isel(time=0), .32, atol=1e-7)
        last=ds.rzsm_calibrated.isel(time=-1,y=0,x=0).values
        final=np.array([ds[f'final_sm_layer_{i}_calibrated'].isel(y=0,x=0).item() for i in (1,2)])
        assert table.storage_dailymean_mm.iloc[-1]==pytest.approx(((last+final)/2)@np.array([20.,150.]))
        expected = (rule['dry_reference_factor'], rule['artifact_id']) if rule_record else (.5, 'half-wilting-point-v1')
        assert (ds.attrs['dry_reference_factor'], ds.attrs['reference_artifact_id']) == expected
    # Valid acceptance cannot be reused after changing development support.
    path=coarse/'development_support.nc'
    with xr.open_dataset(path) as ds:
        modified=ds.load()
    modified.development_support[0,0]=0
    modified.to_netcdf(path)
    with pytest.raises(ValueError,match='changed since acceptance'):
        run_native(config,['run'])


def test_seasonal_fraction_support_and_holdout_isolation(tmp_path):
    from pysweb.forcing import seasonal_fraction,write_seasonal_seb
    from tests.io.test_native_grids import raster
    from rasterio import Affine
    dates=pd.date_range('2018-01-01','2020-03-01')
    values=np.ones((len(dates),2,2))*.2
    values[dates.year==2020]=.9
    actual=seasonal_fraction(values,dates,'2018-01-01','2019-12-31',dates)
    np.testing.assert_allclose(actual,.2)
    missing=values.copy();missing[dates.year==2019,0,0]=np.nan
    result=seasonal_fraction(missing,dates,'2018-01-01','2019-12-31',dates)
    assert np.isnan(result[:,0,0]).all()
    grid=raster(np.ones((2,2)),Affine(30,0,500000,0,-30,6100000))
    fraction=grid.expand_dims(time=dates).copy(data=missing)
    ds=xr.Dataset(dict(ET=fraction*5,E_t=fraction*3,E_s=fraction*2,
        ndvi_interp=xr.ones_like(fraction)*.65,f_t=xr.ones_like(fraction)*.6,
        etf_interp=fraction,reference_et=xr.ones_like(fraction)*5))
    source=tmp_path/'source.nc';destination=tmp_path/'seasonal.nc'
    ds.reference_et[0,0,1]=np.nan
    ds.to_netcdf(source,encoding={'etf_interp':{'_FillValue':-9999.,'grid_mapping':'spatial_ref'},
                                 'reference_et':{'_FillValue':-9999.,'grid_mapping':'spatial_ref'}})
    with xr.open_dataset(source,decode_coords='all') as encoded:
        assert encoded.rio.crs==grid.rio.crs
    write_seasonal_seb(source,destination,development_start='2018-01-01',development_end='2019-12-31',block_rows=1)
    with xr.open_dataset(destination,decode_coords='all') as control:
        assert control.rio.crs==grid.rio.crs
        expected=np.ones_like(values)
        expected[:,0,0]=np.nan
        expected[0,0,1]=np.nan
        np.testing.assert_allclose(control.ET,expected)
        np.testing.assert_allclose(control.E_t,expected*.6)
        np.testing.assert_allclose(control.ET,control.E_t+control.E_s)
        np.testing.assert_array_equal(control.ndvi_interp,ds.ndvi_interp)
    import netCDF4 as nc
    with nc.Dataset(destination) as control:
        assert control['ET'].chunking()[0]<=32
        assert control['ET'].chunking()[1]==1


def test_explicit_none_cross_sensor_keeps_calibration_identity(tmp_path):
    # An accepted calibration must survive the key being written out as "none"; a conversion changes the identity.
    from pysweb.workflow_protocol import SOIL_FILE_STEMS, calibration_identity
    for name in (*SOIL_FILE_STEMS.values(), 'development_support.nc'):
        (tmp_path/name).write_bytes(b'x')
    config = dict(run=dict(workers=1, name='site'), landsat=dict(wrs=[1, 1]))
    absent, explicit, converted = (calibration_identity(
        {**config, 'landsat': {**config['landsat'], **extra}}, tmp_path)['fingerprint']
        for extra in ({}, dict(cross_sensor='none'), dict(cross_sensor='roy2016')))
    assert absent == explicit != converted
