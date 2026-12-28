"""
Script: test_aridity_rule.py
Objective: Test the aridity rule of the dry bound: the dry factor that follows from the aridity index, the reference record of the rule with its checks, and the cells of a calibration that a record does or does not fix.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic indices, records and grids.
Outputs: Pytest assertions.
Usage: python -m pytest tests/swb/test_aridity_rule.py
Dependencies: numpy, pytest, xarray, rioxarray; pysweb
"""

import copy
import json
from decimal import Decimal
from importlib import import_module

import numpy as np
import pytest
import xarray as xr

from pysweb.io.provenance import sha256
from pysweb.swb.formulation import (
    ARIDITY_DRY_END, ARIDITY_REFERENCE_VERSION, ARIDITY_WET_START, DEFAULT_DRY_FACTOR, FORMULATION_VERSION,
    aridity_dry_factor, canonical_id, extraction_thresholds, load_reference, reference_properties, settings_identity)
from pysweb.swb.references import aridity_reference, check_frozen_support, fixes_cells, freeze_prepared_support
from tests.swb.test_site_adjustments import demo_inputs

BOTTOMS = [50., 150., 300., 600., 1000.]
STATED = dict(name="Aridity index stated by the user")


@pytest.mark.parametrize(
    "index, factor",
    [(0., .5), (.15, .5), (.3195, .5), (.4, .5), (.42, .6), (.45, .75), (.491, .955), (.5, 1.), (.65, 1.), (6.5535, 1.)],
)
def test_the_factor_is_half_up_to_an_index_of_0_4_and_1_from_0_5_with_a_line_between(index, factor):
    assert aridity_dry_factor(index) == pytest.approx(factor, abs=1e-12)


def test_the_rule_equals_its_formula_and_never_falls_towards_a_wetter_climate():
    indices = np.linspace(0, 1.2, 1201)
    factors = np.array([aridity_dry_factor(value) for value in indices])
    # The formula of the decision: 0.5 + 5 (index - 0.4), kept between 0.5 and 1.
    np.testing.assert_allclose(factors, np.clip(.5 + 5 * (indices - .4), .5, 1), rtol=0, atol=1e-12)
    assert np.all(np.diff(factors) >= 0) and factors.min() == .5 and factors.max() == 1.
    assert (DEFAULT_DRY_FACTOR, ARIDITY_DRY_END, ARIDITY_WET_START) == (.5, .4, .5)
    # The 2 ends of the line are met exactly, and whole numbers are indices as well.
    assert aridity_dry_factor(.4) == .5 and aridity_dry_factor(.5) == 1. and aridity_dry_factor(0) == .5
    assert aridity_dry_factor(np.float32(.45)) == pytest.approx(.75, abs=1e-6) and aridity_dry_factor(2) == 1.


def test_the_factor_is_the_same_number_on_every_machine():
    """The product gives 4 decimals: at each of them the factor is the decimal number itself."""
    for number in range(4000, 5001):
        # 0.5 + 5 (n / 10000 - 0.4) = n / 2000 - 1.5, without any rounding of a processor.
        exact = float(Decimal(number) / Decimal(2000) - Decimal("1.5"))
        assert aridity_dry_factor(number / 10000.) == exact, number
    # A fused multiply-add gives 0.737 here and 2 separate steps 0.7370000000000001: the rule gives one of them.
    assert repr(aridity_dry_factor(.4474)) == "0.737" and repr(aridity_dry_factor(.45)) == "0.75"
    # An index with more decimals, as the mean over an area has, keeps 10 decimals of the factor.
    assert aridity_dry_factor(.4123456789) == round(.5 + 5 * (.4123456789 - .4), 10) == .5617283945


def test_a_record_passes_from_one_machine_to_another(tmp_path):
    """A factor that differs in its last digits is the factor of the rule; one that differs more is not."""
    record = aridity_reference(.4474, site="farm", source=STATED)
    assert record["dry_reference_factor"] == .737
    for other, accepted in ((.7370000000000001, True), (.7369999999999999, True), (.737 + 5e-10, True), (.737 + 2e-9, False),
                            (.737001, False), (True, False), ("0.737", False), (None, False)):
        changed = dict(copy.deepcopy(record), dry_reference_factor=other)
        resealed(changed)
        path = written(tmp_path, changed)
        if accepted:
            assert load_reference(path)["dry_reference_factor"] == other
        else:
            with pytest.raises(ValueError, match="do not follow from its aridity index"):
                load_reference(path)
    # In a wetter climate the factor is 1, and `true` is no number for it.
    wetter = aridity_reference(.8, site="farm", source=STATED)
    assert wetter["dry_reference_factor"] == 1.
    for other in (True, "1.0"):
        changed = dict(copy.deepcopy(wetter), dry_reference_factor=other)
        resealed(changed)
        with pytest.raises(ValueError, match="do not follow from its aridity index"):
            load_reference(written(tmp_path, changed))


@pytest.mark.parametrize("index", [-.01, float("nan"), float("inf"), None, "0.3", True, [0.3]])
def test_an_index_that_is_no_number_of_0_or_more_is_refused(index):
    with pytest.raises(ValueError, match="number of 0 or more"):
        aridity_dry_factor(index)


def test_the_rule_sets_one_factor_and_the_depth_pattern_stays():
    """Full to 150 mm, by half from 150 to 300 mm, none below, in a dry and in a wetter climate."""
    wilting_point = np.full(5, .2)
    np.testing.assert_allclose(extraction_thresholds(wilting_point, BOTTOMS, aridity_dry_factor(.3)), [.1, .1, .15, .2, .2])
    np.testing.assert_allclose(extraction_thresholds(wilting_point, BOTTOMS, aridity_dry_factor(.45)), [.15, .15, .175, .2, .2])
    np.testing.assert_allclose(extraction_thresholds(wilting_point, BOTTOMS, aridity_dry_factor(.7)), wilting_point)


def written(tmp_path, record, name="reference.json"):
    path = tmp_path / name
    path.write_text(json.dumps(record))
    return path


def resealed(record):
    record["artifact_id"] = canonical_id(record)


def test_a_record_of_the_rule_holds_the_index_the_factor_and_the_source(tmp_path):
    record = aridity_reference(.45, site="farm", source=STATED)
    assert record["schema_version"] == ARIDITY_REFERENCE_VERSION == "aridity-rule-v1"
    assert record["formulation_version"] == FORMULATION_VERSION and record["site"] == "farm"
    assert record["dry_reference_factor"] == pytest.approx(.75, abs=1e-12) and record["wet_reference_factor"] == 1.
    assert record["aridity"] == dict(index=.45, dry_end=.4, wet_start=.5, dry_factor=.5) and record["sources"] == [STATED]
    assert record["artifact_id"] == canonical_id(record) and "spatial_support" not in record
    path = written(tmp_path, record)
    assert load_reference(path) == record
    assert reference_properties(path) == dict(dry_reference_factor=record["dry_reference_factor"], wet_reference_factor=1.)
    assert settings_identity(path)["reference_artifact_id"] == record["artifact_id"]
    # Another index, another place or another source is another record, also where the factor is the same.
    others = [aridity_reference(.3, site="farm", source=STATED), aridity_reference(.31, site="farm", source=STATED),
              aridity_reference(.3, site="field", source=STATED), aridity_reference(.3, site="farm", source=dict(name="a map"))]
    assert others[0]["dry_reference_factor"] == others[1]["dry_reference_factor"] == .5
    assert len({record["artifact_id"], *(other["artifact_id"] for other in others)}) == 5
    for source in ({}, None):
        with pytest.raises(ValueError, match="names the source of its aridity index"):
            aridity_reference(.45, site="farm", source=source)
    with pytest.raises(ValueError, match="number of 0 or more"):
        aridity_reference(-.2, site="farm", source=STATED)


@pytest.mark.parametrize(
    "change, message",
    [
        # A value changed by hand no longer matches the identity of the record.
        (lambda record: record.update(dry_reference_factor=.6), "modified reference record of the aridity rule"),
        (lambda record: record["aridity"].update(index=.3), "modified reference record of the aridity rule"),
        (lambda record: record.update(site="field"), "modified reference record of the aridity rule"),
        # A record that was sealed again has to follow the rule of this package.
        (lambda record: (record.update(dry_reference_factor=.6), resealed(record)), "do not follow from its aridity index"),
        (lambda record: (record["aridity"].update(index=.3), resealed(record)), "do not follow from its aridity index"),
        (lambda record: (record.update(wet_reference_factor=1.2), resealed(record)), "do not follow from its aridity index"),
        (lambda record: (record["aridity"].update(wet_start=.65), resealed(record)), "another aridity rule"),
        (lambda record: (record["aridity"].update(dry_end=.3), resealed(record)), "another aridity rule"),
        (lambda record: (record["aridity"].update(dry_factor=.4), resealed(record)), "another aridity rule"),
        (lambda record: (record.pop("aridity"), resealed(record)), "another aridity rule"),
        (lambda record: (record["aridity"].update(index="0.45"), resealed(record)), "number of 0 or more"),
        (lambda record: (record.update(formulation_version="swb-of-another-day"), resealed(record)), "formulation version differs"),
        (lambda record: (record.update(sources=[]), resealed(record)), "missing sources"),
    ],
)
def test_a_changed_record_of_the_rule_is_refused(tmp_path, change, message):
    record = copy.deepcopy(aridity_reference(.45, site="farm", source=STATED))
    change(record)
    with pytest.raises(ValueError, match=message):
        load_reference(written(tmp_path, record))


def test_a_record_of_the_rule_fixes_no_cells_of_a_calibration_and_a_record_of_gssm1km_fixes_its_squares():
    rule = aridity_reference(.3, site="farm", source=STATED)
    template = xr.DataArray(np.zeros((2, 3)), dims=("y", "x"), coords=dict(y=[55.02, 55.01], x=[9., 9.01, 9.02])).rio.write_crs(4326)
    fitted = np.array([[True, False, True], [False, False, True]])
    assert not fixes_cells(rule)
    # A fit on any cells goes with a record of the rule.
    check_frozen_support(rule, template, fitted)
    check_frozen_support(rule, template, ~fitted)
    gssm = dict(spatial_support=dict(cells=[dict(longitude=9., latitude=55.02), dict(longitude=9.02, latitude=55.01)]))
    assert fixes_cells(gssm)
    check_frozen_support(gssm, template, np.array([[True, False, False], [False, False, True]]))
    for other in (fitted, np.array([[True, False, False], [False, False, False]])):
        with pytest.raises(ValueError, match="Calibration support differs from the frozen GSSM reference artifact"):
            check_frozen_support(gssm, template, other)


def test_the_prepared_cells_stand_as_they_are_under_a_record_of_the_rule(tmp_path):
    record = written(tmp_path, aridity_reference(.3, site="farm", source=STATED))
    support = xr.DataArray(np.array([[1, 0], [1, 1]], dtype="uint8"), dims=("y", "x"), coords=dict(y=[55.02, 55.01], x=[9., 9.01]),
                           name="development_support").rio.write_crs(4326)
    support.to_netcdf(tmp_path / "development_support.nc")
    before = sha256(tmp_path / "development_support.nc")
    assert freeze_prepared_support(tmp_path, record) == tmp_path / "development_support.nc"
    assert sha256(tmp_path / "development_support.nc") == before and sorted(path.name for path in tmp_path.iterdir()) == [
        "development_support.nc", "reference.json"]


def test_a_record_of_gssm1km_still_fixes_the_prepared_cells(tmp_path):
    """The other kind of record: the prepared cells become the squares that gave its factor."""
    from pysweb.swb.references import derive_reference
    from tests.swb.test_references import inputs

    gssm, mask, hydraulics = inputs()
    # The record rests on 3 of the 4 squares.
    mask.values[1, 1] = False
    record = derive_reference(gssm, mask, hydraulics, site="fixture", sources=["synthetic"], hydraulic_provenance="native fixture")
    assert fixes_cells(record) and len(record["spatial_support"]["cells"]) == 3
    path = written(tmp_path, record)
    support = xr.ones_like(mask, dtype="uint8").rename("development_support")
    support.to_netcdf(tmp_path / "development_support.nc")
    assert freeze_prepared_support(tmp_path, path) == tmp_path / "development_support.nc"
    with xr.open_dataset(tmp_path / "development_support.nc") as ds:
        np.testing.assert_array_equal(ds.development_support.values, [[1, 1], [1, 0]])
        assert ds.development_support.attrs["reference_artifact_id"] == record["artifact_id"]
    # A prepared cell that the record needs and the forcing lacks stops the stage.
    lacking = support.copy()
    lacking.values[0, 0] = 0
    (tmp_path / "development_support.nc").unlink()
    lacking.to_netcdf(tmp_path / "development_support.nc")
    with pytest.raises(ValueError, match="A frozen GSSM reference cell has incomplete development forcing or invalid soil"):
        freeze_prepared_support(tmp_path, path)


def test_a_run_on_files_takes_the_factor_of_a_record_of_the_rule(tmp_path):
    """Under a demand that dries the column: half the wilting point in a dry climate, the wilting point in a wetter one."""
    runner = import_module("pysweb.swb.run")
    _, _, arguments = demo_inputs(tmp_path)
    for key in ("et", "transpiration"):
        with xr.open_dataset(arguments[key]) as ds:
            strong = (ds * 40.).load()
        strong.to_netcdf(tmp_path / f"{key}_strong.nc")
        arguments[key] = str(tmp_path / f"{key}_strong.nc")
    records = {label: aridity_reference(index, site="demo", source=STATED) for label, index in (("dry", .3), ("between", .45), ("wetter", .8))}
    results = {label: runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / label),
                                              reference_file=str(written(tmp_path, record, f"{label}.json")))
               for label, record in records.items()}
    results["no record"] = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "plain"))
    results["wilting point"] = runner.run_swb_workflow(**arguments, output_dir=str(tmp_path / "base"), extraction_threshold="wilting-point")
    opened = {label: xr.open_dataset(path).load() for label, path in results.items()}
    for label, factor in (("dry", .5), ("between", .75), ("wetter", 1.)):
        assert opened[label].attrs["dry_reference_factor"] == pytest.approx(factor, abs=1e-12)
        assert opened[label].attrs["reference_artifact_id"] == records[label]["artifact_id"]
        assert opened[label].attrs["wet_reference_factor"] == 1. and "extraction_threshold" not in opened[label].attrs
    # A dry climate gives the run of the package without a record, and a wetter one the run on the wilting point.
    assert opened["no record"].attrs["reference_artifact_id"] == "half-wilting-point-v1"
    for name in opened["dry"].data_vars:
        np.testing.assert_array_equal(opened["dry"][name].values, opened["no record"][name].values, err_msg=name)
        np.testing.assert_array_equal(opened["wetter"][name].values, opened["wilting point"][name].values, err_msg=name)
    # The lower the bound, the more water the roots take from the drying column.
    taken = {label: float(opened[label].actual_transpiration.sum()) for label in ("dry", "between", "wetter")}
    assert taken["dry"] > taken["between"] > taken["wetter"]
