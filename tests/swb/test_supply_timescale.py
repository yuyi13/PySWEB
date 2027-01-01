"""
Script: test_supply_timescale.py
Objective: Verify the setting of the supply timescale in whole days (supply_tau_days): its check, the identity of a run, and its passage through the grid of soil properties, the gridded run and its command, the calibration and its file, the test of the initial state and the workflows. With the default of 5 days every result and identity is the one before the setting.
Author: Yi Yu (with assistance from Claude)
Created: 2027-01-01
Last updated: 2027-01-01
Inputs: Synthetic soil columns and forcing; the offline demo inputs; the synthetic inputs of the native workflow tests.
Outputs: Pytest assertions.
Usage: pytest tests/swb/test_supply_timescale.py
Dependencies: numpy, pandas, pytest, xarray; numba for the compiled solver; pysweb
"""
from importlib import import_module
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pysweb import cli
from pysweb.swb import calibrate as calibrate_module
from pysweb.swb.core import extract_soil_properties_for_cell, prepare_soil_property_grids
from pysweb.swb.formulation import (TAU_DAYS, load_calibration, settings_identity, supply_timescale,
    supply_timescale_option)
from pysweb.swb.solver import soil_water_balance_1d
from pysweb.swb.spinup import verify_convergence
from pysweb.workflow import load_config, run_config
from tests.swb.test_site_adjustments import BOTTOMS, column, demo_inputs, forcing
from tests.workflows import test_native_workflow as native
from tests.workflows.test_site_calibration_workflow import prepared, write_toml

ROOT = import_module("pathlib").Path(__file__).resolve().parents[2]
SOIL = ("porosity", "wilting_point", "available_water_capacity", "b_coefficient", "conductivity_sat")


def solver_of(backend):
    if backend == "reference":
        return soil_water_balance_1d
    pytest.importorskip("numba")
    return import_module("pysweb.swb.accelerated").soil_water_balance_1d


@pytest.mark.parametrize("value,days", [(5, 5), (5.0, 5), (1, 1), (30, 30), (np.int64(12), 12), (np.float32(3.), 3),
                                        (2 ** 53, 2 ** 53), (float(2 ** 53), 2 ** 53), (2 ** 53 - 1, 2 ** 53 - 1)])
def test_a_whole_number_of_days_is_taken(value, days):
    found = supply_timescale(value)
    assert found == days and type(found) is int


@pytest.mark.parametrize("value", [0, -3, .5, 2.5, 4.999999, float("nan"), float("inf"), True, False, np.True_, "5", None,
                                   [5], 10 ** 400, 2 ** 53 + 1, float(2 ** 54), 1e300, -0.0, np.float64("nan")])
def test_anything_but_whole_days_is_refused(value):
    # Beyond 2**53 a number with a decimal point no longer states every whole day, so the range ends there.
    with pytest.raises(ValueError, match="supply_tau_days must be a whole number of days of 1 or more"):
        supply_timescale(value)


@pytest.mark.parametrize("text,days", [("5", 5), ("5.0", 5), ("5.", 5), ("007", 7), ("12", 12), ("365", 365)])
def test_an_option_takes_digits(text, days):
    found = supply_timescale_option(text)
    assert found == days and type(found) is int


@pytest.mark.parametrize("text", ["5_0", "\u0665", "1e1", "+5", " 5", "5 ", "5.5", "", ".", "0", "0.0", "-1", "nan", "inf", "days",
                                  "9007199254740993", "5,0"])
def test_an_option_takes_nothing_but_digits(text):
    with pytest.raises(import_module("argparse").ArgumentTypeError, match="is no whole number of days of 1 or more"):
        supply_timescale_option(text)


def test_the_default_identity_is_the_one_before_the_setting():
    # The identity of release 0.1.0, written out: a run without the setting records it unchanged.
    before = dict(formulation_version="swb-implicit-upstream-diffusivity-2p-v5", tau_days=5.0, interface_diffusivity="upstream",
                  extraction_threshold_profile="gssm-wp-depth-blend-0-150-300mm-v1", physical_upper_bound="hydraulic_porosity",
                  time_integration="backward-euler-newton", time_step_days=1.0, reference_artifact_id="half-wilting-point-v1",
                  max_root_depth_mm=1000.0, drainage_slope=0.5, drainage_upper_limit=25.0, drainage_lower_limit=0.0)
    identity = settings_identity()
    assert identity == before and list(identity) == list(before)
    assert type(identity["tau_days"]) is float and TAU_DAYS == 5.0
    assert settings_identity(supply_tau_days=5) == settings_identity(supply_tau_days=5.0) == before
    assert settings_identity(supply_tau_days=7) == dict(before, tau_days=7.0)
    assert type(settings_identity(supply_tau_days=7)["tau_days"]) is float
    with pytest.raises(ValueError, match="whole number of days"):
        settings_identity(supply_tau_days=2.5)


@pytest.mark.parametrize("backend", ["reference", "numba"])
@pytest.mark.parametrize("days", [2, 10])
def test_the_grid_hands_the_timescale_to_every_column(backend, days):
    solve = solver_of(backend)
    times, rain, et, tr = forcing()
    place = dict(layer=np.arange(1, 6), lat=[0., 1.], lon=[0., 1.])
    arrays = {name: xr.DataArray(np.broadcast_to(column()[name][:, None, None], (5, 2, 2)).copy(), dims=("layer", "lat", "lon"),
                                 coords=place) for name in SOIL}
    fixed = dict(lat_dim="lat", lon_dim="lon", root_beta=.96, drainage_slope=.5, drainage_upper_limit=25., drainage_lower_limit=0.)
    grids = prepare_soil_property_grids(arrays, BOTTOMS, supply_tau_days=days, **fixed)
    assert grids["supply_tau_days"].shape == (2, 2) and (grids["supply_tau_days"] == days).all()
    cell = extract_soil_properties_for_cell(grids, 1, 0)
    assert cell["supply_tau_days"] == days
    through = solve(rain, et, cell, times, transpiration_data=tr)
    direct = solve(rain, et, dict(column(), supply_tau_days=days), times, transpiration_data=tr)
    plain = solve(rain, et, column(), times, transpiration_data=tr)
    np.testing.assert_array_equal(through.to_numpy(), direct.to_numpy())
    assert through.attrs["supply_tau_days"] == days and plain.attrs["supply_tau_days"] == 5.
    # Another timescale is another run: a shorter one lets the soil dry faster in the dry spell.
    assert np.abs(through.to_numpy() - plain.to_numpy()).max() > 1e-3
    # Without the setting the grid holds 5 days, and the column is the one without the property.
    default = extract_soil_properties_for_cell(prepare_soil_property_grids(arrays, BOTTOMS, **fixed), 1, 0)
    assert default["supply_tau_days"] == TAU_DAYS
    np.testing.assert_array_equal(solve(rain, et, default, times, transpiration_data=tr).to_numpy(), plain.to_numpy())
    for name, values in plain.attrs["water_balance"].items():
        np.testing.assert_array_equal(solve(rain, et, default, times, transpiration_data=tr).attrs["water_balance"][name], values)


@pytest.mark.parametrize("days", [2, 10])
def test_both_solvers_agree_on_another_timescale(days):
    times, rain, et, tr = forcing()
    properties = dict(column(), supply_tau_days=days)
    compiled = solver_of("numba")(rain, et, properties, times, transpiration_data=tr)
    interpreted = soil_water_balance_1d(rain, et, properties, times, transpiration_data=tr)
    np.testing.assert_allclose(compiled.to_numpy(), interpreted.to_numpy(), rtol=0, atol=1e-10)
    for value in (0, -1., float("nan")):
        with pytest.raises(ValueError, match="Invalid drainage or fixed closure settings"):
            soil_water_balance_1d(rain, et, dict(column(), supply_tau_days=value), times, transpiration_data=tr)


def cell_of(inputs, arguments, site, **properties):
    """The column of one square of the demo inputs, and its forcing, for the column solver."""
    soil = {}
    for name in SOIL:
        with xr.open_dataset(inputs / f"soil_{name}.nc") as ds:
            soil[name] = ds[name].transpose("layer", "lat", "lon").values.astype(float)[:, 0, 0]
    bottoms = np.asarray(site.attrs["layer_bottoms_mm"], float)
    soil.update(layer_depth=bottoms, layer_thickness=np.diff(np.r_[0., bottoms]), root_beta=.96, max_root_depth=1000.,
                drainage_slope=.5, drainage_upper_limit=25., drainage_lower_limit=0., dry_reference_factor=site.attrs["dry_reference_factor"])
    soil.update(properties)
    series = {}
    for key, name in [("rain", "effective_precip"), ("et", "et"), ("tr", "transpiration")]:
        with xr.open_dataset(arguments[name]) as ds:
            variable = next(v for v in ds.data_vars if v != "spatial_ref")
            series[key] = ds[variable].transpose("time", "lat", "lon").values[:, 0, 0].astype(float)
    return soil, series


def test_the_run_takes_the_timescale_and_records_it(tmp_path, capsys):
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    again = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "again"))
    five = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "five"), supply_tau_days=5)
    # 5.0 days are the 5 days of the default: the run records the whole number, so both have one identity.
    written = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "five"), supply_tau_days=5.0, output_file="again.nc")
    records = [json.loads(import_module("pathlib").Path(f"{path}.manifest.json").read_text())["config"] for path in (five, written)]
    assert all(record["supply_tau_days"] == 5 and type(record["supply_tau_days"]) is int for record in records)
    assert {key: value for key, value in records[0].items() if key != "output_file"} == {
        key: value for key, value in records[1].items() if key != "output_file"}
    # The soil of the demo stays wet, so only a long timescale lets the supply limit its evaporation.
    slow = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "slow"), supply_tau_days=365)
    options = [part for key, value in arguments.items() for part in (f"--{key.replace('_', '-')}", str(value))]
    assert cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "command"), "--supply-tau-days", "365"]) in (None, 0)
    command = next((tmp_path / "command").glob("*.nc"))
    with xr.open_dataset(reference) as plain, xr.open_dataset(again) as unchanged, xr.open_dataset(five) as same, \
            xr.open_dataset(slow) as long, xr.open_dataset(command) as typed:
        # A run without the setting, and one that states 5 days, keep the values and the attributes they had.
        assert unchanged.attrs["tau_days"] == same.attrs["tau_days"] == 5. and "supply_tau_days" not in unchanged.attrs
        assert list(same.attrs) == list(unchanged.attrs) and list(long.attrs) == list(unchanged.attrs)
        for name in plain.data_vars:
            np.testing.assert_array_equal(unchanged[name].values, plain[name].values, err_msg=name)
            np.testing.assert_array_equal(same[name].values, unchanged[name].values, err_msg=name)
            np.testing.assert_array_equal(typed[name].values, long[name].values, err_msg=name)
        for key, value in unchanged.attrs.items():
            if key != "run_fingerprint":
                assert np.array_equal(same.attrs[key], value), key
        assert long.attrs["tau_days"] == typed.attrs["tau_days"] == 365.
        assert np.abs(long.rzsm_layer_1.values - unchanged.rzsm_layer_1.values).max() > 1e-4
        soil, series = cell_of(inputs, arguments, long, supply_tau_days=365)
        direct = soil_water_balance_1d(series["rain"], series["et"], soil, pd.DatetimeIndex(long.time.values),
                                       transpiration_data=series["tr"])
        for layer in range(direct.shape[1]):
            np.testing.assert_allclose(long[f"rzsm_layer_{layer + 1}"].values[:, 0, 0], direct.to_numpy()[:, layer], rtol=0, atol=1e-6)
    # The command takes whole days of 1 or more, and so does the call from Python.
    capsys.readouterr()
    for text in ("2.5", "0", "-1", "days", "nan"):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "refused"), "--supply-tau-days", text])
        assert stopped.value.code == 2 and f"{text!r} is no whole number of days of 1 or more" in capsys.readouterr().err
    for value in (2.5, 0, True, "10"):
        with pytest.raises(ValueError, match="whole number of days of 1 or more"):
            runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "refused"), supply_tau_days=value)
    assert not (tmp_path / "refused").exists()


def calibration_inputs(monkeypatch, tmp_path):
    """Inputs of a fit whose optimiser returns its seed; the fixed properties of the objective are recorded."""
    days = ["2024-01-01 12:00:00", "2024-01-02 12:00:00"]
    place = dict(time=pd.to_datetime(days), lat=[-35.0, -35.1], lon=[148.0, 148.1])
    data = {f"{name}.nc": xr.DataArray(np.full((2, 2, 2), value), dims=("time", "lat", "lon"), coords=place, name=variable)
            for name, variable, value in [("effective", "effective_precipitation", 1.), ("et", "et", 1.), ("t", "t", 1.),
                                          ("reference", "reference_ssm", .3)]}
    soil = {name: xr.DataArray(np.full((5, 2, 2), value), dims=("layer", "lat", "lon"),
                               coords=dict(layer=np.arange(1, 6), lat=place["lat"], lon=place["lon"]), name=name)
            for name, value in zip(SOIL, (.45, .15, .2, 4.5, 8.))}
    monkeypatch.setattr(calibrate_module, "_load_single_variable", lambda path, var=None, **kwargs: data[path.name])
    monkeypatch.setattr(calibrate_module, "_load_soil_arrays", lambda soil_dir: soil)
    monkeypatch.setattr(calibrate_module, "_get_differential_evolution",
                        lambda: lambda *args, x0, **kwargs: type("Result", (), {"x": x0.copy(), "success": True})())
    seen = []

    def objective(*args, **kwargs):
        seen.extend(dict(part["fixed_properties"]) for part in (*args, *kwargs.values())
                    if isinstance(part, dict) and "fixed_properties" in part)
        return .42, 2

    monkeypatch.setattr(calibrate_module, "_compute_rmse", objective)
    for name, values in data.items():
        values.to_netcdf(tmp_path / name)
    (tmp_path / "soil").mkdir()
    for name, values in soil.items():
        values.to_netcdf(tmp_path / "soil" / f"soil_{name}.nc")
    arguments = dict(effective_precip=str(tmp_path / "effective.nc"), et=str(tmp_path / "et.nc"), t=str(tmp_path / "t.nc"),
                     soil_dir=str(tmp_path / "soil"), reference_ssm=str(tmp_path / "reference.nc"),
                     date_range=["2024-01-01", "2024-01-02"], sm_res=None)
    return arguments, seen


def test_the_fit_holds_the_timescale_and_its_file_states_it(monkeypatch, tmp_path):
    arguments, seen = calibration_inputs(monkeypatch, tmp_path)
    calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "default.csv"))
    assert seen and all(properties["supply_tau_days"] == 5. for properties in seen)
    del seen[:]
    calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "seven.csv"), supply_tau_days=7)
    assert seen and all(properties["supply_tau_days"] == 7. for properties in seen)
    assert float(pd.read_csv(tmp_path / "default.csv").tau_days.iloc[0]) == 5.
    assert float(pd.read_csv(tmp_path / "seven.csv").tau_days.iloc[0]) == 7.
    # A fit belongs to the timescale under which it was made.
    assert set(load_calibration(tmp_path / "seven.csv", supply_tau_days=7)) == {"diff_factor", "root_beta"}
    assert set(load_calibration(tmp_path / "default.csv")) == {"diff_factor", "root_beta"}
    for path, options in ((tmp_path / "seven.csv", {}), (tmp_path / "default.csv", dict(supply_tau_days=7))):
        with pytest.raises(ValueError, match="Incompatible calibration tau_days; recalibration is required"):
            load_calibration(path, **options)
    for value in (2.5, 0, "7"):
        with pytest.raises(ValueError, match="whole number of days of 1 or more"):
            calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "refused.csv"), supply_tau_days=value)
    parser = calibrate_module.build_parser()
    assert parser.get_default("supply_tau_days") == 5 and type(parser.get_default("supply_tau_days")) is int


def test_a_separate_polish_takes_the_timescale_of_its_fit(monkeypatch, tmp_path):
    """A fit that is polished in a second call reads its own file, which it accepts only under its timescale."""
    arguments, seen = calibration_inputs(monkeypatch, tmp_path)
    options = dict(no_polish=True, supply_tau_days=7)
    calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "de.csv"), **options)
    del seen[:]
    # 7.0 days are the 7 days of the fit: the polish has the identity of the fit whose file it reads.
    calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "polished.csv"), polish_file=tmp_path / "de.csv",
                                      no_polish=True, supply_tau_days=7.0)
    assert seen and all(properties["supply_tau_days"] == 7. for properties in seen)
    assert float(pd.read_csv(tmp_path / "polished.csv").tau_days.iloc[0]) == 7.
    with pytest.raises(ValueError, match="Serial polishing inputs, settings, software or DE output changed"):
        calibrate_module.calibrate_domain(**arguments, output=str(tmp_path / "other.csv"), polish_file=tmp_path / "de.csv",
                                          no_polish=True, supply_tau_days=5)


def test_the_acceptance_of_a_fit_states_the_timescale(monkeypatch, tmp_path):
    protocol = import_module("pysweb.workflow_protocol")
    monkeypatch.setattr(protocol, "input_manifest", lambda settings, paths: settings)
    plain = dict(run=dict(name="site", workers=1), model={})
    assert protocol.calibration_identity(plain, tmp_path)["formulation"] == settings_identity()
    stated = dict(plain, model=dict(supply_tau_days=7, drainage_slope=.2))
    assert protocol.calibration_identity(stated, tmp_path)["formulation"] == settings_identity(supply_tau_days=7, drainage_slope=.2)
    assert protocol.calibration_identity(stated, tmp_path)["formulation"]["tau_days"] == 7.


def test_the_objective_of_a_fit_takes_the_fixed_timescale():
    rng = np.random.default_rng(18)
    times = pd.date_range("2010-01-01", periods=120)
    rain = rng.exponential(5, (120, 1, 3))
    et = rng.uniform(0, 6, rain.shape)
    reference = rng.uniform(.1, .4, rain.shape)
    soil = {name: np.full((5, 1, 3), value) for name, value in zip(SOIL, (.45, .15, .2, 4.5, 8.))}
    arguments = (rain, et, et * .6, reference, times, soil, np.ones((1, 3), dtype=bool), None, [50, 150, 300, 600, 1000], 0,
                 .5, 25., 0., False, np.array([[1., 2., 3.]]), "start", 30)
    found = {}
    for label, fixed in (("none", {}), ("five", dict(supply_tau_days=5.)), ("two", dict(supply_tau_days=2.))):
        context = calibrate_module._prepare_observation_context(rain, et, et * .6, reference, arguments[6], arguments[14], 30,
                                                                "reference")
        context["fixed_properties"] = fixed
        found[label] = calibrate_module._compute_rmse([1000., .96], *arguments, context)[0]
    assert found["five"] == found["none"] and abs(found["two"] - found["none"]) > 1e-6


def test_the_test_of_the_initial_state_takes_the_timescale_of_the_run():
    dates = pd.date_range("2013-01-01", "2014-12-31")
    data = xr.DataArray(np.zeros((len(dates), 1, 1)), dims=("time", "y", "x"), coords=dict(time=dates, y=[0], x=[0]))
    history = xr.Dataset(dict(effective_precip=data, et=data + 3, E_t=data + 2, ndvi=data + .5))
    soil = xr.Dataset({name: xr.DataArray(np.full((2, 1, 1), value), dims=("layer", "y", "x"), coords=dict(layer=[1, 2], y=[0], x=[0]))
                       for name, value in zip(SOIL, (.45, .12, .2, 4.5, 8.))}).assign_coords(layer_depth=("layer", [50., 200.]))
    mask = data[0].drop_vars("time").astype(bool) | True
    fixed = dict(scoring_start="2013-03-01", development_end="2014-12-31", tolerance=.005, minimum_fraction=.99,
                 solver_backend="reference")
    parameters = dict(diff_factor=1000., root_beta=.96)
    plain, difference = verify_convergence(history, soil, mask, parameters, **fixed)
    five, same = verify_convergence(history, soil, mask, parameters, model_options=dict(supply_tau_days=5), **fixed)
    two, other = verify_convergence(history, soil, mask, parameters, model_options=dict(supply_tau_days=2), **fixed)
    assert plain["formulation"]["tau_days"] == five["formulation"]["tau_days"] == 5. and two["formulation"]["tau_days"] == 2.
    assert plain["formulation"] == settings_identity() and five == plain
    np.testing.assert_array_equal(same.values, difference.values)
    # After 2 dry months the wet and the dry start still differ, by an amount that follows the timescale.
    assert float(np.abs(other.values - difference.values).max()) > 1e-4
    for value in (2.5, 0, "2"):
        with pytest.raises(ValueError, match="whole number of days of 1 or more"):
            verify_convergence(history, soil, mask, parameters, model_options=dict(supply_tau_days=value), **fixed)


def test_a_configuration_states_the_timescale_in_whole_days(tmp_path):
    assert "supply_tau_days" not in load_config(write_toml(tmp_path))["model"]
    for text, days in (("7", 7), ("7.0", 7), ("1", 1)):
        found = load_config(write_toml(tmp_path, f"supply_tau_days = {text}"))["model"]["supply_tau_days"]
        assert found == days and type(found) is int
    for text in ("2.5", "0", "-2", '"7"', "true"):
        with pytest.raises(ValueError, match="model.supply_tau_days is a whole number of days of 1 or more"):
            load_config(write_toml(tmp_path, f"supply_tau_days = {text}"))


@pytest.mark.parametrize("stated", [True, False])
def test_the_fit_and_the_run_of_a_workflow_on_its_own_grid_share_the_timescale(monkeypatch, tmp_path, stated):
    config = load_config(ROOT / "tests/fixtures/workflow.toml")
    config["run"].update(root=str(tmp_path), state_timing="end", grid_mode="legacy", resolution=0.00025)
    config["calibration"].update(enabled=True, start="2023-12-01", end="2023-12-31")
    if stated:
        config["model"].update(supply_tau_days=7)
    calls = []
    # The package as the workflow finds it now: the import tests load it anew, after this file was read.
    swb = import_module("pysweb.swb")
    # Resolve lazy imports before patching: importing run also loads its sibling modules.
    [getattr(swb, name) for name in ("preprocess", "calibrate", "run")]
    for name in ("preprocess", "calibrate", "run"):
        monkeypatch.setattr(swb, name, lambda _name=name, **kw: calls.append((_name, kw)))
    run_config(config, stages=["preprocess", "calibrate", "run"])
    fit, final = (next(kw for name, kw in calls if name == wanted) for wanted in ("calibrate", "run"))
    if stated:
        assert fit["supply_tau_days"] == final["supply_tau_days"] == 7
    else:
        assert "supply_tau_days" not in fit and "supply_tau_days" not in final


def test_the_stages_of_a_workflow_on_the_landsat_grid_share_the_timescale(monkeypatch, tmp_path):
    configuration = native.configuration

    def configured(path):
        config = configuration(path)
        config["model"]["supply_tau_days"] = 10
        return config

    monkeypatch.setattr(native, "configuration", configured)
    # The fit writes its timescale into its file, and the run accepts the file only under the same timescale.
    native.test_native_full_offline_workflow(tmp_path)
    base = tmp_path / "native"
    assert float(pd.read_csv(base / "calibration.csv").tau_days.iloc[0]) == 10.
    with xr.open_dataset(base / "products/SWEB_RZSM.nc") as product:
        assert product.attrs["tau_days_default"] == product.attrs["tau_days_calibrated"] == 10.
    # The measurement of the speed of a fit takes the options of the fit.
    calls = []
    # The package as the workflow finds it now, as above.
    swb = import_module("pysweb.swb")
    getattr(swb, "calibrate")
    monkeypatch.setattr(swb, "calibrate", lambda **kw: calls.append(kw))
    run_config(configured(tmp_path), stages=["benchmark"])
    assert len(calls) == 1 and calls[0]["supply_tau_days"] == 10 and "benchmark_output" in calls[0]
    # A run that states another timescale refuses the fit of this one.
    other = configured(tmp_path)
    other["model"]["supply_tau_days"] = 4
    with pytest.raises(ValueError, match="Incompatible calibration tau_days"):
        run_config(other, stages=["run"])


def test_the_final_run_of_a_workflow_takes_the_timescale(tmp_path):
    found = {}
    for label, model in (("default", {}), ("thirty", dict(supply_tau_days=30))):
        config, base = prepared(tmp_path / label)
        config["model"].update(model)
        run_config(config, stages=["preprocess", "run"])
        with xr.open_dataset(base / "products/SWEB_RZSM.nc") as product:
            found[label] = (product.attrs["tau_days_default"], product.rzsm_default.values.copy())
    assert found["default"][0] == 5. and found["thirty"][0] == 30.
    # With 30 days the supply limits the evaporation from the upper layer.
    assert np.abs(found["thirty"][1] - found["default"][1]).max() > 1e-5
