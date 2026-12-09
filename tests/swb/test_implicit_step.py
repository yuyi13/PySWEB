"""
Script: test_implicit_step.py
Objective: Verify the implicit daily soil-water step against independent derivatives, balances and a finely integrated reference.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-12-04
Last updated: 2026-12-09
Inputs: Synthetic layered columns, storm and drydown forcing, and an independent ODE integration.
Outputs: Assertions on the Jacobian, the implicit equations, the interface law, saturation routing, timestep convergence and step refinement.
Usage: python -m pytest tests/swb/test_implicit_step.py
Dependencies: numpy, pandas, scipy, pytest; pysweb and optional numba.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from pysweb.swb import conservative
from pysweb.swb.solver import _compute_root_distribution_beta, soil_water_balance_1d

BOTTOMS = np.array([50., 150., 300., 600., 1000.])


@pytest.fixture(params=["reference", "numba"])
def solve(request):
    if request.param == "numba":
        pytest.importorskip("numba")
        from pysweb.swb.accelerated import soil_water_balance_1d as accelerated
        return accelerated
    return soil_water_balance_1d


def properties(n=5, **overrides):
    bottom = BOTTOMS[:n]
    result = dict(layer_depth=bottom, layer_thickness=np.diff(np.r_[0., bottom]),
        porosity=np.array([.48, .46, .45, .43, .42])[:n],
        wilting_point=np.array([.10, .11, .12, .13, .14])[:n],
        available_water_capacity=np.full(n, .15),
        b_coefficient=np.array([4.5, 5., 5.5, 6., 6.5])[:n],
        conductivity_sat=np.array([120., 90., 60., 40., 25.])[:n],
        root_beta=.96, dry_reference_factor=.5, drainage_slope=.5,
        drainage_upper_limit=25., drainage_lower_limit=0.)
    result.update(overrides)
    return result


def interface_diffusivity(diffus, theta, upstream=True):
    """Diffusivity at each interface: that of the layer the diffusive flux leaves."""
    if not upstream:
        return diffus[..., :-1]
    return np.where(theta[..., :-1] >= theta[..., 1:], diffus[..., :-1], diffus[..., 1:])


def system(z, full, start, h, rain, evap, trans, p, dry, roots, diff, tau=5., upstream=True):
    """Assemble the kernel residual and its analytical Jacobian as a matrix."""
    n = len(z)
    thick = p["layer_thickness"]
    work = [np.zeros(n) for _ in range(8)]
    theta, gain, uptake, transfer, residual, lower, diagonal, upper = work
    conservative.step_system(np.asarray(z, dtype=float), full, start, h, rain, evap, trans,
        p["porosity"] * thick, p["porosity"], p["b_coefficient"], p["conductivity_sat"],
        thick, dry, roots, diff, upstream, p["drainage_slope"], p["drainage_upper_limit"],
        h / tau, theta, gain, uptake, transfer, residual, lower, diagonal, upper)
    return residual, np.diag(diagonal) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)


@pytest.mark.parametrize("upstream", [True, False])
@pytest.mark.parametrize("case", ["supply_limited", "demand_limited", "saturated_layers",
                                  "above_capacity_and_empty", "drainage_capped"])
def test_analytical_jacobian_matches_central_differences(case, upstream):
    p = properties()
    thick = p["layer_thickness"]
    capacity = p["porosity"] * thick
    dry = .5 * p["wilting_point"]
    roots = _compute_root_distribution_beta(p)
    start = np.array([.30, .28, .26, .27, .29]) * thick
    z = np.array([.33, .22, .29, .25, .31]) * thick
    rain, evap, trans, diff = 6., 40., 80., 1000.
    full = np.zeros(5, dtype=bool)
    if case == "demand_limited":
        evap, trans = .4, 1.2
    elif case == "saturated_layers":
        # Layer 2 passes positive excess; layer 5 is flagged with negative excess.
        full[[1, 4]] = True
        z[1], z[4] = capacity[1] + 7., capacity[4] - 2.
    elif case == "above_capacity_and_empty":
        # An unflagged iterate above capacity and a negative trial value.
        z[1], z[3] = capacity[1] + 3., -3.
    elif case == "drainage_capped":
        p["conductivity_sat"] = np.full(5, 900.)
        z[4] = .41 * thick[4]
    # The trial state holds interfaces with downward and with upward gradients,
    # so both branches of the interface law are differentiated.
    wetness = np.where(full, p["porosity"], np.clip(z / thick, 0., None))
    assert np.any(np.diff(wetness) > 0) and np.any(np.diff(wetness) < 0)
    law = dict(upstream=upstream)
    _, analytical = system(z, full, start, 1., rain, evap, trans, p, dry, roots, diff, **law)
    numerical = np.zeros((5, 5))
    for k in range(5):
        step = np.zeros(5)
        step[k] = 1e-6 * thick[k]
        plus = system(z + step, full, start, 1., rain, evap, trans, p, dry, roots, diff, **law)[0]
        minus = system(z - step, full, start, 1., rain, evap, trans, p, dry, roots, diff, **law)[0]
        numerical[:, k] = (plus - minus) / (2. * step[k])
    np.testing.assert_allclose(analytical, numerical, rtol=2e-6, atol=2e-7)
    # Only neighbouring layers are coupled.
    assert not np.any(np.triu(numerical, 2)) and not np.any(np.tril(numerical, -2))


def test_end_state_satisfies_independently_written_implicit_equations(solve):
    p = properties(3)
    thick = p["layer_thickness"]
    initial = np.array([.34, .22, .30])
    rain, et, tr, diff, tau = 9., 7., 4.5, 2500., 5.
    result = solve([rain], [et], p, ["2020-01-01"], transpiration_data=[tr],
                   initial_soil_moisture=initial, diff_factor=diff, state_timing="end")
    theta = result.values[0]
    dry = result.attrs["extraction_threshold"]
    roots = _compute_root_distribution_beta(p)
    # Every term below uses the end-of-day state.
    release = 1. / tau
    saturation = theta / p["porosity"]
    cond = p["conductivity_sat"] * saturation ** (2 * p["b_coefficient"] + 3)
    diffus = diff * p["conductivity_sat"] * saturation ** (p["b_coefficient"] + 2)
    # The end state has one interface of each direction.
    assert theta[0] > theta[1] and theta[1] < theta[2]
    interface = cond[:-1] + interface_diffusivity(diffus, theta) * (theta[:-1] - theta[1:]) / (.5 * (thick[:-1] + thick[1:]))
    evaporation = min(et - tr, thick[0] * theta[0] ** 2 / (theta[0] + dry[0]) * release)
    uptake = np.minimum(tr * roots, thick * np.maximum(theta - dry, 0.) * release)
    drainage = min(.5 * cond[-1], 25.)
    flow = np.r_[rain - evaporation, interface, drainage]
    np.testing.assert_allclose((theta - initial) * thick, flow[:-1] - flow[1:] - uptake,
                               rtol=0, atol=2e-9)
    budget = result.attrs["water_balance"]
    assert budget["actual_evaporation"][0] == pytest.approx(evaporation, abs=1e-9)
    assert budget["drainage"][0] == pytest.approx(drainage, abs=1e-9)
    np.testing.assert_allclose([budget[f"transpiration_layer_{i}"][0] for i in (1, 2, 3)],
                               uptake, rtol=0, atol=1e-9)
    np.testing.assert_allclose([budget[f"interface_flux_{i}"][0] for i in (1, 2)],
                               interface, rtol=0, atol=1e-9)
    assert budget["substeps"][0] == 1.
    assert abs(budget["balance_residual"][0]) < 1e-11


def test_storm_fills_and_spills_downward_without_hydraulic_transport(solve):
    p = properties(3, conductivity_sat=np.zeros(3))
    thick = p["layer_thickness"]
    initial = np.array([.30, .40, .44])
    headroom = (p["porosity"] - initial) * thick
    result = solve([60.], [0.], p, ["2020-01-01"], initial_soil_moisture=initial,
                   state_timing="end")
    budget = result.attrs["water_balance"]
    np.testing.assert_allclose(result.values[0], p["porosity"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(budget["interface_flux_1"][0], 60. - headroom[0], atol=1e-10)
    np.testing.assert_allclose(budget["interface_flux_2"][0], 60. - headroom[:2].sum(), atol=1e-10)
    np.testing.assert_allclose(budget["overflow"][0], 60. - headroom.sum(), atol=1e-10)
    assert budget["drainage"][0] == 0. and budget["substeps"][0] == 1.
    assert abs(budget["balance_residual"][0]) < 1e-11


def test_near_saturated_clay_profile_completes_each_day_in_one_step(solve):
    # Station-pixel soil and rain of an OzNet clay profile. An iteration that
    # changed branch at pore capacity stalled on the first two days.
    thick = np.diff(np.r_[0., BOTTOMS])
    p = dict(layer_depth=BOTTOMS, layer_thickness=thick,
        porosity=np.array([.443, .462, .483, .477, .477]),
        wilting_point=np.array([.078, .090, .250, .317, .317]),
        available_water_capacity=np.full(5, .10),
        b_coefficient=np.array([10.13, 11.22, 12.15, 11.84, 11.85]),
        conductivity_sat=np.array([28.08, 8.82, 2.91, 3.80, 3.65]),
        root_beta=.96, dry_reference_factor=.5, drainage_slope=.5,
        drainage_upper_limit=25., drainage_lower_limit=0.)
    initial = np.array([.43564, .45423, .45245, .43363, .45174])
    rain = np.array([17.683, 20.773, 0., 35., 0.])
    et = np.array([.563, 1.186, 3., 2., 3.])
    tr = np.array([.037, .132, 1.5, 1., 1.5])
    result = solve(rain, et, p, pd.date_range("2020-01-01", periods=5), transpiration_data=tr,
                   initial_soil_moisture=initial, diff_factor=1000., state_timing="end")
    budget = result.attrs["water_balance"]
    np.testing.assert_array_equal(budget["substeps"], np.ones(5))
    assert np.max(np.abs(budget["balance_residual"])) < 1e-10
    theta = result.values
    assert np.all(theta > 0.) and np.all(theta <= p["porosity"])
    # Transfer beyond the hydraulic flux leaves only a layer that ends the day
    # at capacity, and it is never negative.
    saturation = theta / p["porosity"]
    cond = p["conductivity_sat"] * saturation ** (2 * p["b_coefficient"] + 3)
    diffus = 1000. * p["conductivity_sat"] * saturation ** (p["b_coefficient"] + 2)
    hydraulic = cond[:, :-1] + interface_diffusivity(diffus, theta) * (theta[:, :-1] - theta[:, 1:]) / (.5 * (thick[:-1] + thick[1:]))
    reported = np.column_stack([budget[f"interface_flux_{i}"] for i in range(1, 5)])
    excess = reported - hydraulic
    at_capacity = p["porosity"] - theta < 1e-12
    assert np.all(excess > -1e-8) and np.all(np.abs(excess[~at_capacity[:, :-1]]) < 1e-8)
    assert at_capacity[:, :-1].any() and excess[at_capacity[:, :-1]].max() > 1.
    assert np.all(budget["overflow"][~at_capacity[:, -1]] < 1e-8)


def continuous_reference(p, rain, et, tr, initial, diff, tau=5.):
    """Integrate the same rate equations in continuous time with tight tolerances."""
    thick, por = p["layer_thickness"], p["porosity"]
    bottoms = p["layer_depth"]
    from pysweb.swb.formulation import extraction_thresholds
    dry = extraction_thresholds(p["wilting_point"], bottoms, p["dry_reference_factor"])
    roots = _compute_root_distribution_beta(p)

    def rate(_, theta, rain_rate, evap_rate, trans_rate):
        theta = np.clip(theta, 0., por)
        saturation = theta / por
        cond = p["conductivity_sat"] * saturation ** (2 * p["b_coefficient"] + 3)
        diffus = diff * p["conductivity_sat"] * saturation ** (p["b_coefficient"] + 2)
        interface = cond[:-1] + interface_diffusivity(diffus, theta) * (theta[:-1] - theta[1:]) / (.5 * (thick[:-1] + thick[1:]))
        evaporation = min(evap_rate, thick[0] * theta[0] ** 2 / (theta[0] + dry[0]) / tau)
        uptake = np.minimum(trans_rate * roots, thick * np.maximum(theta - dry, 0.) / tau)
        flow = np.r_[rain_rate - evaporation, interface, min(.5 * cond[-1], 25.)]
        return (flow[:-1] - flow[1:] - uptake) / thick

    theta = np.asarray(initial, dtype=float)
    states = [theta]
    for day in range(len(rain)):
        answer = solve_ivp(rate, (0., 1.), theta, method="LSODA", rtol=1e-10, atol=1e-12,
                           args=(rain[day], et[day] - tr[day], tr[day]))
        assert answer.success
        theta = answer.y[:, -1]
        states.append(theta)
    states = np.array(states)
    # The comparison excludes saturation routing, which the ODE does not represent.
    assert np.max(states / por) < .98
    return states


def test_daily_step_tracks_the_continuous_solution_and_converges_at_first_order(solve):
    p = properties()
    days = 90
    index = np.arange(days)
    rain = np.where(index % 9 == 2, 14., 0.) + np.where(index == 40, 30., 0.)
    et = 3.5 + 1.5 * np.sin(index / 9.)
    tr = .7 * et
    initial = p["wilting_point"] + p["available_water_capacity"]
    diff = 1000.
    reference = continuous_reference(p, rain, et, tr, initial, diff)
    errors = {}
    for parts in (1, 4, 16):
        step = 1. / parts
        times = pd.date_range("2020-01-01", periods=days * parts, freq=pd.Timedelta(days=step))
        result = solve(np.repeat(rain, parts), np.repeat(et, parts), p, times, time_step=step,
                       transpiration_data=np.repeat(tr, parts), initial_soil_moisture=initial,
                       diff_factor=diff, state_timing="end")
        assert np.all(result.attrs["water_balance"]["substeps"] == 1.)
        assert np.max(np.abs(result.attrs["water_balance"]["balance_residual"])) < 1e-10
        errors[parts] = np.abs(result.values[parts-1::parts] - reference[1:])
    # One step per day stays close to the continuous trajectory in every layer;
    # the largest differences follow rain on a dry surface layer.
    assert errors[1].max() < .04 and np.sqrt(np.mean(errors[1] ** 2)) < .008
    # First-order accuracy: each quartering of the step at least halves the difference.
    assert errors[4].max() < .5 * errors[1].max()
    assert errors[16].max() < .5 * errors[4].max()
    assert np.sqrt(np.mean(errors[16] ** 2)) < .25 * np.sqrt(np.mean(errors[1] ** 2))


def test_wet_layer_cannot_overshoot_equilibrium_in_one_day(solve):
    # A saturated layer above a dry one previously emptied in a single update.
    p = properties(2, drainage_slope=0.)
    initial = np.array([.46, .12])
    result = solve(np.zeros(6), np.zeros(6), p, pd.date_range("2020-01-01", periods=6),
                   initial_soil_moisture=initial, diff_factor=10000., state_timing="end")
    upper, lower = result.values.T
    assert np.all(np.diff(np.r_[initial[0], upper]) < 0)
    assert np.all(np.diff(np.r_[initial[1], lower]) > 0)
    # The upper layer relaxes towards the lower one; gravity leaves it
    # marginally drier at rest, and no update carries it past that state.
    assert upper[0] > .2 and np.all(upper - lower > -1e-3)
    storage = result.values @ p["layer_thickness"]
    np.testing.assert_allclose(storage, initial @ p["layer_thickness"], rtol=0, atol=1e-9)


def test_failed_iterations_refine_the_interval_and_keep_the_budget(monkeypatch):
    p = properties()
    days = 20
    index = np.arange(days)
    rain = np.where(index % 5 == 1, 35., 0.)
    et = np.full(days, 5.)
    tr = .6 * et
    times = pd.date_range("2020-01-01", periods=days)
    arguments = dict(transpiration_data=tr, diff_factor=3000., state_timing="end")
    ordinary = soil_water_balance_1d(rain, et, p, times, **arguments)
    assert np.all(ordinary.attrs["water_balance"]["substeps"] == 1.)
    # Too few evaluations force shorter implicit steps on demanding days.
    monkeypatch.setattr(conservative, "MAX_EVALUATIONS", 3)
    refined = soil_water_balance_1d(rain, et, p, times, **arguments)
    budget = refined.attrs["water_balance"]
    assert budget["substeps"].max() > 1. and budget["substeps"].min() >= 1.
    assert np.max(np.abs(budget["balance_residual"])) < 1e-10
    for layer in range(1, 6):
        assert np.max(np.abs(budget[f"layer_residual_{layer}"])) < 1e-10
    np.testing.assert_allclose(budget["requested_transpiration"], tr, rtol=0, atol=1e-12)
    assert np.max(np.abs(refined.values - ordinary.values)) < .02
    # Without any iteration the smallest step cannot be completed.
    monkeypatch.setattr(conservative, "MAX_EVALUATIONS", 1)
    with pytest.raises(ValueError, match="smallest step"):
        soil_water_balance_1d(rain, et, p, times, **arguments)


def storm_drydown_forcing(days=60):
    index = np.arange(days)
    rain = np.where(index % 9 == 2, 14., 0.) + np.where(index == 40, 30., 0.)
    et = 3.5 + 1.5 * np.sin(index / 9.)
    return rain, et, .7 * et


def test_upper_layer_law_and_three_day_scale_reproduce_the_v4_trajectory(solve):
    # End state, evapotranspiration and first-interface transfer of this run
    # under swb-implicit-depth-extraction-2p-v4 (main at 7bf27d8), in hexadecimal.
    expected = [float.fromhex(value) for value in (
        "0x1.6dc5aae58dc4ap-3", "0x1.97ae87c0f3425p-3", "0x1.1384b554b8ba2p-3",
        "0x1.85fc81dfa44a1p-3", "0x1.989e2466cc56ep-3")]
    rain, et, tr = storm_drydown_forcing()
    arguments = dict(transpiration_data=tr, initial_soil_moisture=np.array([.12, .30, .18, .33, .20]),
                     diff_factor=1000., state_timing="end")
    times = pd.date_range("2020-01-01", periods=len(rain))
    previous = solve(rain, et, properties(supply_tau_days=3., interface_diffusivity="upper-layer"),
                     times, **arguments)
    np.testing.assert_allclose(previous.values[-1], expected, rtol=0, atol=1e-13)
    budget = previous.attrs["water_balance"]
    assert budget["actual_et"].sum() == pytest.approx(float.fromhex("0x1.701399be0ea8bp+7"), abs=1e-10)
    assert budget["interface_flux_1"].sum() == pytest.approx(float.fromhex("0x1.939e70501d94ap+5"), abs=1e-10)
    assert previous.attrs["supply_tau_days"] == 3. and previous.attrs["interface_diffusivity"] == "upper-layer"
    # The default settings follow another trajectory and are recorded with it.
    current = solve(rain, et, properties(), times, **arguments)
    assert np.max(np.abs(current.values[-1] - expected)) > 5e-3
    assert current.attrs["supply_tau_days"] == 5. and current.attrs["interface_diffusivity"] == "upstream"
    assert np.max(np.abs(current.attrs["water_balance"]["balance_residual"])) < 1e-10
    with pytest.raises(ValueError, match="interface_diffusivity"):
        solve(rain, et, properties(interface_diffusivity="mean"), times, **arguments)


def test_dry_upper_layer_is_replenished_from_the_wetter_layer_below(solve):
    p = properties(2, drainage_slope=0.)
    thick = p["layer_thickness"]
    initial = np.array([0., .40])
    arguments = dict(initial_soil_moisture=initial, diff_factor=1000., state_timing="end")
    result = solve([0.], [0.], p, ["2020-01-01"], **arguments)
    upper, lower = result.values[0]
    transfer = result.attrs["water_balance"]["interface_flux_1"][0]
    # The exchange uses the diffusivity of the lower layer at the end of the
    # day, so an empty layer above a wet one gains water without rain.
    saturation = result.values[0] / p["porosity"]
    cond = p["conductivity_sat"] * saturation ** (2 * p["b_coefficient"] + 3)
    diffus = 1000. * p["conductivity_sat"] * saturation ** (p["b_coefficient"] + 2)
    assert transfer == pytest.approx(cond[0] + diffus[1] * (upper - lower) / 75., abs=1e-9)
    assert transfer < -1. and 0. < upper < lower < initial[1]
    np.testing.assert_allclose([upper * thick[0], lower * thick[1]],
                               [-transfer, initial[1] * thick[1] + transfer], rtol=0, atol=1e-9)
    # Under the law of v4 the coefficients of the empty layer are zero and nothing moves.
    still = solve([0.], [0.], dict(p, interface_diffusivity="upper-layer"), ["2020-01-01"], **arguments)
    np.testing.assert_array_equal(still.values[0], initial)
    assert still.attrs["water_balance"]["interface_flux_1"][0] == 0.


def test_recorded_identity_names_the_interface_law_and_time_scale():
    from pysweb.swb.formulation import FORMULATION_VERSION, settings_identity
    identity = settings_identity()
    assert FORMULATION_VERSION == "swb-implicit-upstream-diffusivity-2p-v5"
    assert identity["formulation_version"] == FORMULATION_VERSION
    assert identity["tau_days"] == 5. and identity["interface_diffusivity"] == "upstream"
