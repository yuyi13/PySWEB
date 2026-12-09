"""
Script: test_conservative_formulation.py
Objective: Independently verify physical storage, analytical limits, conservative budgets and migration.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-18
Last updated: 2026-12-09
Inputs: Synthetic columns, extreme forcing and fitted float64 coefficient fixtures.
Outputs: Numerical assertions for the revised SWB contract.
Usage: python -m pytest tests/swb/test_conservative_formulation.py
Dependencies: numpy, pandas, pytest; pysweb
"""
import numpy as np
import pandas as pd
import pytest
from pysweb.swb.solver import soil_water_balance_1d, _compute_root_distribution_beta
from pysweb.swb.formulation import DEFAULT_DIFF_FACTOR, load_calibration, settings_identity


def props(n=5, **overrides):
    bottom = np.array([50., 150., 300., 600., 1000.])[:n]
    result = dict(layer_depth=bottom, layer_thickness=np.diff(np.r_[0., bottom]),
        porosity=np.full(n, .45), wilting_point=np.full(n, .15),
        available_water_capacity=np.full(n, .15), b_coefficient=np.full(n, 4.),
        conductivity_sat=np.zeros(n), root_beta=.96, dry_reference_factor=.4)
    result.update(overrides)
    return result


@pytest.mark.parametrize("backend", ["reference", "numba"])
def test_drydown_zero_reference_follows_implicit_relaxation_and_exponential_limit(backend):
    solver = soil_water_balance_1d
    if backend == "numba":
        pytest.importorskip("numba")
        from pysweb.swb.accelerated import soil_water_balance_1d as solver
    # With d=0, no hydraulics and ample demand, each implicit day divides
    # storage by 1 + h/tau.
    output = solver(np.zeros(15), np.full(15, 100.), props(1, dry_reference_factor=0.),
        pd.date_range("2020-01-01", periods=15), transpiration_data=np.zeros(15),
        initial_soil_moisture=[.12], state_timing="end")
    # tau = 5 days, so one implicit day retains 1/1.2 of the storage.
    np.testing.assert_allclose(output.values[:, 0], .12/1.2**np.arange(1, 16), atol=2e-15)
    assert output.attrs["water_balance"]["storage_adjustment"].sum() == 0
    # Shorter steps approach the continuous relaxation exp(-t/tau).
    parts = 64
    fine = solver(np.zeros(15*parts), np.full(15*parts, 100.), props(1, dry_reference_factor=0.),
        pd.date_range("2020-01-01", periods=15*parts, freq=pd.Timedelta(days=1/parts)),
        time_step=1/parts, transpiration_data=np.zeros(15*parts),
        initial_soil_moisture=[.12], state_timing="end")
    np.testing.assert_allclose(fine.values[parts-1::parts, 0], .12*np.exp(-np.arange(1, 16)/5.), rtol=.02)


def test_evaporation_crosses_wp_and_reference_without_adding_water():
    p = props(1)
    result = soil_water_balance_1d(np.zeros(120), np.full(120, 20.), p,
        pd.date_range("2020-01-01", periods=120), transpiration_data=np.zeros(120),
        initial_soil_moisture=[.16], state_timing="end")
    trace = result.values[:, 0]
    assert np.all(np.diff(trace) < 0) and 0 < trace[-1] < .01
    assert trace[0] < .15 and np.any(trace < .06)
    assert np.all(np.diff(result.attrs["water_balance"]["actual_evaporation"]) < 0)
    for initial in [0., .02, .06]:
        no_sink = soil_water_balance_1d([0.], [100.], p, ["2020-01-01"],
            transpiration_data=[100.], initial_soil_moisture=[initial])
        np.testing.assert_array_equal(no_sink.attrs["final_state"], [initial])


def test_physical_fc_initialisation_and_partial_root_geometry():
    p = props(max_root_depth=230.)
    result = soil_water_balance_1d([0.], [0.], p, ["2020-01-01"])
    np.testing.assert_array_equal(result.attrs["initial_state"], np.full(5, .3))
    roots = _compute_root_distribution_beta(p)
    expected = np.diff(1-.96**np.array([0., 5., 15., 23., 23., 23.]))/(1-.96**23.)
    np.testing.assert_allclose(roots, expected, atol=1e-15)
    assert roots[-1] == roots[-2] == 0


@pytest.mark.parametrize("beta_source", ["omitted", "soil_property", "argument"])
def test_root_beta_default_and_overrides_follow_expected_profile(beta_source):
    p = props(max_root_depth=1000.)
    p.pop("root_beta")
    expected_beta = .96 if beta_source == "omitted" else .93
    kwargs = {}
    if beta_source == "soil_property":
        p["root_beta"] = expected_beta
    elif beta_source == "argument":
        p["root_beta"] = .98
        kwargs["beta"] = expected_beta
    roots = _compute_root_distribution_beta(p, **kwargs)
    cumulative = 1 - expected_beta**np.array([0., 5., 15., 30., 60., 100.])
    np.testing.assert_allclose(roots, np.diff(cumulative)/cumulative[-1], rtol=0, atol=1e-15)


def test_run_and_workflow_use_the_same_default_root_profile():
    from pysweb.swb.run import _parser_defaults
    from pysweb.workflow_protocol import default_parameters

    assert _parser_defaults()["root_beta"] == .96
    assert default_parameters({})["root_beta"] == .96
    assert default_parameters({"root_beta": .93})["root_beta"] == .93


@pytest.mark.parametrize("backend", ["reference", "numba"])
def test_daily_step_satisfies_one_independent_implicit_balance(backend):
    solver = soil_water_balance_1d
    if backend == "numba":
        pytest.importorskip("numba")
        from pysweb.swb.accelerated import soil_water_balance_1d as solver
    p = props(2, porosity=np.full(2, .5), b_coefficient=np.ones(2),
              conductivity_sat=np.ones(2), drainage_slope=0.)
    result = solver([0.], [0.], p, ["2020-01-01"],
                    initial_soil_moisture=[.25, .1], diff_factor=10., state_timing="end")
    upper, lower = result.values[0]
    # K = S^5 and D = 10 S^3 use the upper layer at the end of the day;
    # centres are 75 mm apart.
    saturation = upper / .5
    transfer_mm = saturation**5 + 10. * saturation**3 * (upper - lower) / 75.
    np.testing.assert_allclose([upper, lower],
        [.25-transfer_mm/50., .1+transfer_mm/100.], rtol=0, atol=5e-11)
    assert result.attrs["water_balance"]["interface_flux_1"][0] == pytest.approx(transfer_mm, abs=1e-12)
    # The start-of-day coefficients overstate the transfer of a draining layer.
    assert 0 < transfer_mm < .03125 + 1.25 * .15 / 75.
    np.testing.assert_array_equal(result.attrs["water_balance"]["substeps"], [1.])
    assert result.attrs["time_step_days"] == 1.
    assert result.attrs["time_integration"] == "backward-euler-newton"


def test_subcycling_settings_and_prior_calibrations_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="max_substep_days"):
        soil_water_balance_1d([0.], [0.], props(max_substep_days=1/768), ["2020-01-01"])
    path = tmp_path / "subcycled.csv"
    identity = settings_identity()
    for previous in ["swb-conservative-2p-v1", "swb-daily-conservative-2p-v2",
                     "swb-daily-depth-extraction-2p-v3", "swb-implicit-depth-extraction-2p-v4"]:
        identity["formulation_version"] = previous
        pd.DataFrame([dict(diff_factor=1000., root_beta=.96, **identity)]).to_csv(path, index=False)
        with pytest.raises(ValueError, match="formulation_version"):
            load_calibration(path)


@pytest.mark.parametrize("initial", [0., .01, .149, .449, .45])
@pytest.mark.parametrize("rain,et", [(0., 0.), (0., 10000.), (1000., 10000.), (1000., 0.)])
def test_extremes_joint_donors_and_independent_layer_profile_balances(initial, rain, et):
    p = props(conductivity_sat=np.full(5, 300.))
    result = soil_water_balance_1d([rain]*2, [et]*2, p,
        pd.date_range("2020-01-01", periods=2), initial_soil_moisture=np.full(5, initial),
        transpiration_data=[et*.7]*2, state_timing="end", diff_factor=10000.)
    b = result.attrs["water_balance"]
    endpoints = np.vstack([result.attrs["initial_state"], result.values])
    changes = np.diff(endpoints, axis=0)*p["layer_thickness"]
    flux = np.column_stack([b["infiltration"], *[b[f"interface_flux_{i}"] for i in range(1, 5)], b["drainage"]+b["overflow"]])
    sinks = np.column_stack([b[f"transpiration_layer_{i}"] for i in range(1, 6)])
    sinks[:, 0] += b["actual_evaporation"]
    np.testing.assert_allclose(changes, flux[:, :-1]-flux[:, 1:]-sinks, atol=1e-9)
    np.testing.assert_allclose(changes.sum(axis=1), b["infiltration"]-b["actual_et"]-b["drainage"]-b["overflow"], atol=1e-9)
    for component in ("evaporation", "transpiration"):
        np.testing.assert_allclose(b[f"requested_{component}"], b[f"actual_{component}"]+b[f"unmet_{component}"], atol=1e-9)
        assert np.min(b[f"unmet_{component}"]) >= -1e-9
    assert np.min(result.values) >= 0 and np.max(result.values) <= .45
    assert not np.any(b["storage_adjustment"])


def test_upward_downward_and_no_inflow_conservation():
    p = props(2, conductivity_sat=np.full(2, 50.), drainage_slope=0.)
    for initial, sign in [([.1, .4], -1), ([.4, .1], 1)]:
        result = soil_water_balance_1d([0.], [0.], p, ["2020-01-01"],
            initial_soil_moisture=initial, diff_factor=10000.)
        b = result.attrs["water_balance"]
        assert b["interface_flux_1"][0]*sign > 0
        assert abs(np.dot(result.attrs["final_state"]-initial, p["layer_thickness"])) < 1e-10


def test_wet_reference_is_diagnostic_and_legacy_inputs_fail(tmp_path):
    baseline = soil_water_balance_1d([50.], [2.], props(), ["2020-01-01"])
    altered = soil_water_balance_1d([50.], [2.], props(wet_reference_factor=4.), ["2020-01-01"])
    np.testing.assert_array_equal(baseline.attrs["final_state"], altered.attrs["final_state"])
    with pytest.raises(ValueError, match="legacy"):
        soil_water_balance_1d([0.], [0.], props(sm_min_factor=1.), ["2020-01-01"])
    path = tmp_path/"legacy.csv"
    pd.DataFrame([dict(diff_factor=1000, root_beta=.96, sm_min_factor=.75)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="legacy"):
        load_calibration(path)
    pd.DataFrame([dict(diff_factor=1000, root_beta=.96)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Incompatible"):
        load_calibration(path)
    pd.DataFrame([dict(diff_factor=1000, root_beta=.96, **settings_identity())]).to_csv(path, index=False)
    assert load_calibration(path) == dict(diff_factor=1000., root_beta=.96)


@pytest.mark.parametrize("diff_factor,root_beta", [
    (9609.49560311022, 0.9352476318927986),
    (108.24431434733798, 0.9006237327166058),
])
def test_calibration_csv_preserves_exact_optimized_coefficients(tmp_path, diff_factor, root_beta):
    # These fitted values exposed a few-ulp shift with pandas' default parser.
    # Exact restoration matters when a rejected polish must retain the DE fit.
    expected = dict(diff_factor=diff_factor, root_beta=root_beta)
    path = tmp_path/"calibration.csv"
    pd.DataFrame([{**expected, **settings_identity()}]).to_csv(
        path, index=False, float_format="%.17g")
    restored = load_calibration(path)
    assert {key:value.hex() for key,value in restored.items()} == {
        key:value.hex() for key,value in expected.items()}


def test_default_diffusivity_scale_is_one_value_everywhere():
    """A run without a calibration uses 1,500 mm in the solvers, on the command line and in a workflow."""
    import inspect
    import importlib.util
    from pysweb.swb import solver
    from pysweb.swb.run import _parser_defaults
    from pysweb.workflow_protocol import default_parameters
    assert DEFAULT_DIFF_FACTOR == 1500.0
    functions = [solver.soil_water_balance_1d, solver._solve]
    if importlib.util.find_spec("numba"):  # the compiled backend exists only with the compiler
        from pysweb.swb import accelerated
        functions.append(accelerated.soil_water_balance_1d)
    for function in functions:
        assert inspect.signature(function).parameters["diff_factor"].default == DEFAULT_DIFF_FACTOR
    assert _parser_defaults()["diff_factor"] == DEFAULT_DIFF_FACTOR
    assert default_parameters({}) == dict(diff_factor=DEFAULT_DIFF_FACTOR, root_beta=.96)
    assert default_parameters(dict(diff_factor=1000.)) == dict(diff_factor=1000., root_beta=.96)
    # The default changes the trajectory: an explicit 1,000 mm differs from a call without the argument.
    soil = props(2, conductivity_sat=np.full(2, 100.))
    days = pd.date_range("2020-01-01", periods=20)
    arguments = dict(transpiration_data=np.zeros(20), initial_soil_moisture=[.16, .40], state_timing="end")
    rain, et = np.zeros(20), np.full(20, 1.)
    plain = soil_water_balance_1d(rain, et, soil, days, **arguments)
    explicit = soil_water_balance_1d(rain, et, soil, days, diff_factor=DEFAULT_DIFF_FACTOR, **arguments)
    earlier = soil_water_balance_1d(rain, et, soil, days, diff_factor=1000., **arguments)
    np.testing.assert_array_equal(plain.values, explicit.values)
    assert np.abs(plain.values - earlier.values).max() > 1e-4
