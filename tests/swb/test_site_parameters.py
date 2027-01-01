"""
Script: test_site_parameters.py
Objective: Verify the six-value site calibration record (version 3): its reading and its limits, the gridded run that applies it, the refusal of options that contradict it, and the places that take records of versions 1 and 2 only. Records of versions 1 and 2 are read as before.
Author: Yi Yu (with assistance from Claude)
Created: 2027-01-01
Last updated: 2027-01-01
Inputs: Synthetic site calibration records; the offline demo inputs.
Outputs: Pytest assertions.
Usage: pytest tests/swb/test_site_parameters.py
Dependencies: numpy, pandas, pytest, xarray; numba for one test; pysweb
"""
from importlib import import_module
import json
import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pysweb import cli
from pysweb.swb import formulation
from pysweb.swb.formulation import (FORMULATION_VERSION, SITE_CALIBRATION_VERSION, SITE_CALIBRATION_VERSIONS, SITE_PARAMETERS,
    SITE_PARAMETERS_VERSION, canonical_id, load_site_calibration, six_values, states_six_values, validate_site_parameters)
from pysweb.swb.paired import run_default_and_calibrated
from pysweb.swb.solver import soil_water_balance_1d
from tests.swb.test_site_adjustments import column, demo_inputs, forcing, record
from tests.swb.test_supply_timescale import cell_of

SIX = dict(porosity_factor=1.12, extraction_threshold_factor=.6, root_beta=.93, supply_tau_days=7, diff_factor=2300.,
           drainage_slope=.2)
# The same values as options of the gridded run, whose threshold starts from the base of the record.
OPTIONS = dict(SIX, extraction_threshold="wilting-point")


def six(tmp_path, name="six.json", **changes):
    """A six-value record; a key set to None is left out."""
    content = dict(schema_version=SITE_PARAMETERS_VERSION, formulation_version=FORMULATION_VERSION, site="site", **SIX,
                   extraction_threshold_base="wilting-point", fitted_on=["2016-01-01", "2025-12-31"],
                   objective="correlation, variability and level, with a pull towards the default values")
    content.update(changes)
    content = {key: value for key, value in content.items() if value is not None}
    content["artifact_id"] = canonical_id(content)
    path = tmp_path / name
    path.write_text(json.dumps(content))
    return path, content


def test_a_six_value_record_is_read(tmp_path):
    path, content = six(tmp_path)
    loaded = load_site_calibration(path)
    assert loaded == dict(porosity_factor=1.12, extraction_threshold_factor=.6, diffusivity_scale="fixed",
                          artifact_id=content["artifact_id"], site="site", precipitation=None,
                          extraction_threshold_base="wilting-point", schema_version="site-parameters-v3", root_beta=.93,
                          supply_tau_days=7, diff_factor=2300., drainage_slope=.2)
    assert type(loaded["supply_tau_days"]) is int and six_values(loaded) and states_six_values(path)
    assert SITE_PARAMETERS_VERSION == "site-parameters-v3"
    assert SITE_PARAMETERS == ("root_beta", "supply_tau_days", "diff_factor", "drainage_slope")
    # The versions before keep their names, and their records are no six-value records.
    assert (SITE_CALIBRATION_VERSION, SITE_CALIBRATION_VERSIONS) == ("site-storage-bounds-v2",
                                                                     ("site-storage-bounds-v1", "site-storage-bounds-v2"))
    earlier, _ = record(tmp_path)
    assert not six_values(load_site_calibration(earlier)) and not states_six_values(earlier)
    assert set(load_site_calibration(earlier)) == {"porosity_factor", "extraction_threshold_factor", "diffusivity_scale",
                                                   "artifact_id", "site", "precipitation", "extraction_threshold_base",
                                                   "schema_version"}
    assert not states_six_values(tmp_path / "none.json") and not states_six_values(tmp_path)
    (tmp_path / "list.json").write_text("[1, 2]")
    (tmp_path / "text.json").write_text("site-parameters-v3")
    assert not states_six_values(tmp_path / "list.json") and not states_six_values(tmp_path / "text.json")
    # The scale may be stated as the fixed one; days may be written with a decimal point.
    stated, _ = six(tmp_path, diffusivity_scale="fixed", supply_tau_days=7.0, extraction_threshold_base="reference")
    again = load_site_calibration(stated)
    assert again["diffusivity_scale"] == "fixed" and again["supply_tau_days"] == 7 and type(again["supply_tau_days"]) is int
    assert again["extraction_threshold_base"] == "reference"
    # The ends of the ranges belong to them; a slope of 0 closes the drainage and is a value like any other.
    for changes in (dict(drainage_slope=0), dict(drainage_slope=0.0), dict(drainage_slope=1), dict(root_beta=.9),
                    dict(root_beta=.995), dict(supply_tau_days=1), dict(diff_factor=.001), dict(extraction_threshold_factor=0),
                    dict(porosity_factor=.5), dict(porosity_factor=2)):
        other, _ = six(tmp_path, **changes)
        for key, value in changes.items():
            found = load_site_calibration(other)[key]
            assert found == value and found is not None and not isinstance(found, bool)
    assert type(load_site_calibration(six(tmp_path, drainage_slope=0)[0])["drainage_slope"]) is float
    # A slope written as -0.0 is the slope 0, with the sign of 0: the run and its identity are those of 0.
    for written in (-0.0, 0, 0.0):
        slope = load_site_calibration(six(tmp_path, drainage_slope=written)[0])["drainage_slope"]
        assert slope == 0 and math.copysign(1., slope) == 1.
    assert math.copysign(1., validate_site_parameters(.93, 7, 2300., -0.0)["drainage_slope"]) == 1.


@pytest.mark.parametrize("changes,message", [
    (dict(root_beta=.89), "root_beta must lie between 0.9 and 0.995"), (dict(root_beta=.996), "root_beta must lie between"),
    (dict(root_beta="0.93"), "as a number; without one: root_beta"), (dict(root_beta=True), "without one: root_beta"),
    (dict(root_beta=None), "without one: root_beta"),
    (dict(supply_tau_days=0), "whole number of days of 1 or more"), (dict(supply_tau_days=2.5), "whole number of days"),
    (dict(supply_tau_days=-1), "whole number of days"), (dict(supply_tau_days="7"), "without one: supply_tau_days"),
    (dict(supply_tau_days=True), "without one: supply_tau_days"), (dict(supply_tau_days=None), "without one: supply_tau_days"),
    (dict(diff_factor=0), "diff_factor must be a length above 0 mm"), (dict(diff_factor=-5.), "diff_factor must be a length"),
    (dict(diff_factor=None), "without one: diff_factor"), (dict(diff_factor="1500"), "without one: diff_factor"),
    (dict(drainage_slope=-.01), "drainage_slope must lie between 0 and 1"), (dict(drainage_slope=1.01), "drainage_slope must lie"),
    (dict(drainage_slope=None), "without one: drainage_slope"), (dict(drainage_slope=False), "without one: drainage_slope"),
    (dict(porosity_factor=2.5), "porosity_factor must lie"), (dict(porosity_factor=None), "without one: porosity_factor"),
    (dict(extraction_threshold_factor="0.6"), "without one: extraction_threshold_factor"),
    (dict(extraction_threshold_factor=1.6), "extraction_threshold_factor must lie"),
    (dict(root_beta=None, drainage_slope=None), "without one: root_beta, drainage_slope"),
    (dict(diffusivity_scale="retention-curve"), "goes with the fixed scale"),
    (dict(diffusivity_scale="other"), "goes with the fixed scale"),
    (dict(extraction_threshold_base=None), "extraction_threshold_base must be"),
    (dict(extraction_threshold_base="gssm"), "extraction_threshold_base must be"),
    (dict(site=""), "names no site"), (dict(formulation_version="swb-implicit-depth-extraction-2p-v4"), "formulation version"),
    (dict(schema_version="site-parameters-v4"), "Incompatible or modified"),
    # A whole number beyond the range of a float is refused like any other value outside the limits.
    (dict(root_beta=10 ** 400), "root_beta must lie between"), (dict(supply_tau_days=10 ** 400), "whole number of days"),
    (dict(diff_factor=10 ** 400), "diff_factor must be a length"), (dict(drainage_slope=10 ** 400), "drainage_slope must lie"),
    (dict(porosity_factor=10 ** 400), "porosity_factor must lie"),
    (dict(extraction_threshold_factor=10 ** 400), "extraction_threshold_factor must lie"),
    (dict(supply_tau_days=2 ** 53 + 1), "whole number of days")])
def test_a_six_value_record_outside_its_limits_is_refused(tmp_path, changes, message):
    path, _ = six(tmp_path, **changes)
    with pytest.raises(ValueError, match=message):
        load_site_calibration(path)


def test_a_changed_record_and_stray_values_are_refused(tmp_path):
    path, content = six(tmp_path)
    for key, value in (("drainage_slope", 0), ("supply_tau_days", 8), ("root_beta", .94), ("diff_factor", 2301.)):
        path.write_text(json.dumps(dict(content, **{key: value})))
        with pytest.raises(ValueError, match="modified"):
            load_site_calibration(path)
    # A record of version 1 or 2 holds two bounds: one of the four further values would go unread there.
    for key, value in (("root_beta", .93), ("supply_tau_days", 7), ("diff_factor", 2300.), ("drainage_slope", 0)):
        for version, base in (("site-storage-bounds-v2", "wilting-point"), ("site-storage-bounds-v1", None)):
            stray, _ = record(tmp_path, schema_version=version, extraction_threshold_base=base, **{key: value})
            with pytest.raises(ValueError, match=f"{version} cannot state {key}; a record of site-parameters-v3"):
                load_site_calibration(stray)
    # The limits as the solver holds them: the root distribution refuses what the record refuses.
    times, rain, et, tr = forcing(20)
    for beta, accepted in ((.9, True), (.995, True), (.8999, False), (.9951, False)):
        if accepted:
            soil_water_balance_1d(rain, et, dict(column(), root_beta=beta), times, transpiration_data=tr)
            validate_site_parameters(beta, 5, 1500., .5)
        else:
            with pytest.raises(ValueError, match="root_beta must be between 0.9 and 0.995"):
                soil_water_balance_1d(rain, et, dict(column(), root_beta=beta), times, transpiration_data=tr)
            with pytest.raises(ValueError, match="root_beta must lie between 0.9 and 0.995"):
                validate_site_parameters(beta, 5, 1500., .5)
    assert validate_site_parameters(.93, 7., 2300, 0) == dict(root_beta=.93, supply_tau_days=7, diff_factor=2300., drainage_slope=0.)


def test_the_gridded_run_applies_six_values(tmp_path):
    runner = import_module("pysweb.swb.run")
    reference, inputs, arguments = demo_inputs(tmp_path)
    path, content = six(tmp_path)
    site = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "site"), site_calibration_file=str(path))
    explicit = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "explicit"), **OPTIONS)
    # Options that state the values of the record do not contradict it.
    both = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "both"), site_calibration_file=str(path), **OPTIONS,
                                   diffusivity_scale="fixed")
    with xr.open_dataset(reference) as plain, xr.open_dataset(site) as fitted, xr.open_dataset(explicit) as same, \
            xr.open_dataset(both) as stated:
        for name in fitted.data_vars:
            np.testing.assert_array_equal(fitted[name].values, same[name].values, err_msg=name)
            np.testing.assert_array_equal(stated[name].values, fitted[name].values, err_msg=name)
        assert not np.array_equal(fitted.rzsm_layer_1.values, plain.rzsm_layer_1.values)
        # The header states the six values, the fixed scale, the base and the record.
        assert fitted.attrs["root_beta"] == .93 and fitted.attrs["tau_days"] == 7. and fitted.attrs["diffusivity_factor"] == 2300.
        assert fitted.attrs["drainage_slope"] == .2 and fitted.attrs["porosity_factor"] == 1.12
        assert fitted.attrs["extraction_threshold_factor"] == .6 and fitted.attrs["diffusivity_scale"] == "fixed"
        assert fitted.attrs["extraction_threshold"] == "wilting-point" and fitted.attrs["dry_reference_factor"] == 1.
        assert fitted.attrs["site_calibration_id"] == content["artifact_id"] and fitted.attrs["site_calibration_site"] == "site"
        assert fitted.attrs["site_calibration_version"] == "site-parameters-v3" and "diffusivity_length" not in fitted
        assert "site_calibration_version" not in same.attrs and "site_calibration_version" not in plain.attrs
        for key in ("root_beta", "tau_days", "diffusivity_factor", "drainage_slope", "porosity_factor", "extraction_threshold_factor"):
            assert fitted.attrs[key] == same.attrs[key], key
        # One square against the column solver with the same six values.
        soil, series = cell_of(inputs, arguments, fitted, root_beta=.93, supply_tau_days=7, drainage_slope=.2, porosity_factor=1.12,
                               extraction_threshold_factor=.6, dry_reference_factor=1.)
        direct = soil_water_balance_1d(series["rain"], series["et"], soil, pd.DatetimeIndex(fitted.time.values), diff_factor=2300.,
                                       transpiration_data=series["tr"])
        for layer in range(direct.shape[1]):
            np.testing.assert_allclose(fitted[f"rzsm_layer_{layer + 1}"].values[:, 0, 0], direct.to_numpy()[:, layer], rtol=0, atol=1e-6)
    # Each of the four further values reaches the run: a record with another value is the run with that option.
    for key, value in (("root_beta", .97), ("supply_tau_days", 365), ("diff_factor", 300.), ("drainage_slope", 0)):
        other, _ = six(tmp_path, name=f"{key}.json", **{key: value})
        changed = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / key), site_calibration_file=str(other))
        expected = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / f"{key}_option"), **dict(OPTIONS, **{key: value}))
        with xr.open_dataset(changed) as new, xr.open_dataset(expected) as wanted, xr.open_dataset(site) as fitted:
            for name in new.data_vars:
                np.testing.assert_array_equal(new[name].values, wanted[name].values, err_msg=f"{key}: {name}")
            assert any(not np.array_equal(new[name].values, fitted[name].values, equal_nan=True) for name in new.data_vars), key
            stated = dict(root_beta="root_beta", supply_tau_days="tau_days", diff_factor="diffusivity_factor", drainage_slope="drainage_slope")
            assert new.attrs[stated[key]] == value and type(new.attrs[stated[key]]) is not bool
    # A record of version 2 leaves the four settings of the call alone and marks no version.
    earlier, _ = record(tmp_path)
    two = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "two"), site_calibration_file=str(earlier), root_beta=.93,
                                  supply_tau_days=7, diff_factor=2300., drainage_slope=.2)
    with xr.open_dataset(two) as bounds:
        assert bounds.attrs["root_beta"] == .93 and bounds.attrs["tau_days"] == 7. and bounds.attrs["drainage_slope"] == .2
        assert "site_calibration_version" not in bounds.attrs and bounds.attrs["diffusivity_scale"] == "retention-curve"


@pytest.mark.parametrize("option,value", [
    ("root_beta", .95), ("supply_tau_days", 3), ("diff_factor", 900.), ("drainage_slope", 0.), ("drainage_slope", .3),
    ("porosity_factor", 1.3), ("extraction_threshold_factor", .9), ("diffusivity_scale", "retention-curve"),
    ("extraction_threshold", "wilting-point")])
def test_an_option_that_contradicts_the_record_stops_the_run(tmp_path, option, value):
    runner = import_module("pysweb.swb.run")
    _, _, arguments = demo_inputs(tmp_path)
    # The record starts from the reference base, so the other base contradicts it.
    path, _ = six(tmp_path, extraction_threshold_base="reference")
    with pytest.raises(ValueError, match=f"The site calibration record sets {option}, and the call states other values"):
        runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "refused"), site_calibration_file=str(path), **{option: value})
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("option,value", [
    ("drainage_slope", .5), ("supply_tau_days", 5), ("root_beta", .96), ("diff_factor", 1500.), ("porosity_factor", 1.),
    ("extraction_threshold_factor", 1.), ("extraction_threshold", "reference")])
def test_an_option_that_states_its_default_contradicts_the_record_as_well(tmp_path, option, value):
    """The call states a value, and the record another one: that the value is the default of the option changes nothing."""
    runner = import_module("pysweb.swb.run")
    _, _, arguments = demo_inputs(tmp_path)
    path, _ = six(tmp_path)
    assert runner._parser_defaults()[option] == value
    with pytest.raises(ValueError, match=f"The site calibration record sets {option}, and the call states other values"):
        runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "refused"), site_calibration_file=str(path), **{option: value})
    assert not (tmp_path / "refused").exists()


def test_a_command_line_states_the_options_that_it_names(tmp_path, capsys):
    runner = import_module("pysweb.swb.run")
    _, _, arguments = demo_inputs(tmp_path)
    options = [part for key, value in arguments.items() for part in (f"--{key.replace('_', '-')}", str(value))]
    path, _ = six(tmp_path)
    named = runner.stated_options([*options, "--output-dir", "out", "--drainage-slope", "0.5", "--nan-to-zero"])
    assert set(named) == {*arguments, "output_dir", "drainage_slope", "nan_to_zero"}
    # The default of an option, named on the command line, is a statement like any other.
    for stated in (["--drainage-slope", "0.5"], ["--supply-tau-days", "5"], ["--extraction-threshold", "reference"],
                   ["--diffusivity-scale", "retention-curve"]):
        with pytest.raises(ValueError, match="The site calibration record sets .*, and the call states other values"):
            cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "refused"), "--site-calibration-file", str(path), *stated])
    assert not (tmp_path / "refused").exists()
    # Without these options the record acts, and so it does where the command line names the values of the record.
    assert cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "plain"), "--site-calibration-file", str(path)]) in (None, 0)
    assert cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "named"), "--site-calibration-file", str(path),
                     "--drainage-slope", "0.2", "--supply-tau-days", "7", "--root-beta", "0.93", "--diff-factor", "2300",
                     "--porosity-factor", "1.12", "--extraction-threshold-factor", "0.6", "--extraction-threshold", "wilting-point",
                     "--diffusivity-scale", "fixed"]) in (None, 0)
    with xr.open_dataset(next((tmp_path / "plain").glob("*.nc"))) as plain, xr.open_dataset(next((tmp_path / "named").glob("*.nc"))) as named:
        for name in plain.data_vars:
            np.testing.assert_array_equal(named[name].values, plain[name].values, err_msg=name)
        assert plain.attrs["drainage_slope"] == named.attrs["drainage_slope"] == .2 and plain.attrs["tau_days"] == 7.


def test_the_command_refuses_a_contradiction_and_takes_a_closed_drainage(tmp_path, capsys):
    _, _, arguments = demo_inputs(tmp_path)
    options = [part for key, value in arguments.items() for part in (f"--{key.replace('_', '-')}", str(value))]
    closed, _ = six(tmp_path, name="closed.json", drainage_slope=0, supply_tau_days=1)
    assert cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "closed"), "--site-calibration-file", str(closed)]) in (None, 0)
    with xr.open_dataset(next((tmp_path / "closed").glob("*.nc"))) as run:
        # A slope of 0 is the value of the record and not the default of 0.5.
        assert run.attrs["drainage_slope"] == 0. and run.attrs["tau_days"] == 1.
        assert math.copysign(1., float(run.attrs["drainage_slope"])) == 1.
        assert float(np.nanmax(np.abs(run.drainage.values))) == 0.
    path, _ = six(tmp_path)
    with pytest.raises(ValueError, match="record sets supply_tau_days, drainage_slope, and the call states other values"):
        cli.main(["swb-run", *options, "--output-dir", str(tmp_path / "refused"), "--site-calibration-file", str(path),
                  "--drainage-slope", "0", "--supply-tau-days", "6"])
    # A grid of lengths does not go with a site calibration of either kind.
    runner = import_module("pysweb.swb.run")
    with pytest.raises(ValueError, match="A site calibration cannot be combined with a calibration file or a parameter grid"):
        runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "mixed"), site_calibration_file=str(path), param_grid=str(path))


def test_the_compiled_solver_gives_the_six_value_run(tmp_path):
    pytest.importorskip("numba")
    runner = import_module("pysweb.swb.run")
    _, _, arguments = demo_inputs(tmp_path)
    path, _ = six(tmp_path)
    found = [runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / backend), site_calibration_file=str(path),
                                     solver_backend=backend) for backend in ("reference", "numba")]
    with xr.open_dataset(found[0]) as interpreted, xr.open_dataset(found[1]) as compiled:
        for name in interpreted.data_vars:
            np.testing.assert_allclose(compiled[name].values, interpreted[name].values, rtol=0, atol=1e-9, err_msg=name)
        assert compiled.attrs["tau_days"] == 7. and compiled.attrs["drainage_slope"] == .2


def test_a_product_of_two_scenarios_takes_two_bounds_only(tmp_path):
    _, _, arguments = demo_inputs(tmp_path)
    path, _ = six(tmp_path)
    with pytest.raises(ValueError, match="A product with a default and a calibrated scenario takes site calibration records of "
                                         "versions 1 and 2. A six-value record \\(site-parameters-v3\\) is applied by `pysweb swb-run`"):
        run_default_and_calibrated(**arguments, output_dir=str(tmp_path / "paired"), site_calibration_file=str(path))
    # Nothing was computed for the default scenario either.
    assert not (tmp_path / "paired").exists()
    assert formulation.six_values_elsewhere("Here").startswith("Here takes site calibration records of versions 1 and 2.")
