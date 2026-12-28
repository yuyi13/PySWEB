"""
Script: test_references.py
Objective: Verify temporal-before-spatial GSSM quantiles, support integrity and artifact identity.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-18
Last updated: 2026-12-09
Inputs: Synthetic geographic cells with anticorrelated temporal moisture extremes.
Outputs: Exact reference order, coverage and tamper-rejection assertions.
Usage: python -m pytest tests/swb/test_references.py
Dependencies: numpy, pandas, xarray, pytest, pysweb
"""
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import rioxarray
from pysweb.swb.references import derive_reference, frozen_mask
from pysweb.swb.formulation import load_reference


def inputs():
    coords = dict(y=[1.5, .5], x=[.5, 1.5])
    mask = xr.DataArray(np.ones((2, 2), dtype=bool), dims=("y", "x"), coords=coords).rio.write_crs(4326)
    dates = pd.date_range("2011-01-01", "2020-12-31")
    data = np.zeros((len(dates), 2, 2))
    data[::2, :, 0] = .4
    data[1::2, :, 1] = .4
    gssm = xr.DataArray(data, dims=("time", "y", "x"), coords={**coords, "time": dates}, attrs=dict(units="m3 m-3")).rio.write_crs(4326)
    hyd = {key: mask.astype(float)*value for key, value in
           dict(wilting_point=.1, porosity=.5, field_capacity=.3, b_coefficient=4., conductivity_sat=20.).items()}
    return gssm, mask, hyd


def test_quantiles_precede_spatial_averaging_and_hash_binds_support(tmp_path):
    gssm, mask, hyd = inputs()
    result = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="native fixture")
    assert result["area_mean_gssm_p01"] == 0
    assert result["area_mean_gssm_p99"] == pytest.approx(.4)
    assert float(gssm.mean(("y", "x")).quantile(.01)) == pytest.approx(.2)
    assert result["hydraulic_support"]["means"]["wilting_point"] == pytest.approx(.1)
    np.testing.assert_array_equal(frozen_mask(mask, result), mask)
    path = tmp_path/"reference.json"
    path.write_text(json.dumps(result))
    assert load_reference(path)["artifact_id"] == result["artifact_id"]
    result["dry_reference_factor"] = .1
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="modified"):
        load_reference(path)


def test_missing_soil_or_incomplete_reference_cannot_shrink_frozen_support():
    gssm, mask, hyd = inputs()
    hyd["wilting_point"].values[0, 0] = np.nan
    with pytest.raises(ValueError, match="Missing native hydraulic"):
        derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")

    gssm, mask, hyd = inputs()
    gssm.values[:40, 0, 0] = np.nan
    with pytest.raises(ValueError, match="99%"):
        derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")


@pytest.mark.parametrize("previous", ["swb-conservative-2p-v1", "swb-daily-conservative-2p-v2",
                                      "swb-daily-depth-extraction-2p-v3",
                                      "swb-implicit-depth-extraction-2p-v4"])
def test_daily_model_reuses_unchanged_observation_reference(tmp_path, previous):
    from pysweb.swb.formulation import canonical_id
    gssm, mask, hyd = inputs()
    record = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"],
                              hydraulic_provenance="fixture")
    record["formulation_version"] = previous
    record["artifact_id"] = canonical_id(record)
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(record))
    assert load_reference(path) == record
    record["formulation_version"] = "unknown-model"
    record["artifact_id"] = canonical_id(record)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="formulation version"):
        load_reference(path)


def test_available_cells_keep_identical_gssm_and_hydraulic_footprints(tmp_path):
    gssm, mask, hyd = inputs()
    gssm.values[:, 0, 0] = np.nan
    # This hydraulic pixel must not contribute after its GSSM cell is excluded.
    hyd["wilting_point"].values[0, 0] = .45
    result = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"],
        hydraulic_provenance="fixture", coverage_policy=dict(
            minimum_valid_fraction=.99, minimum_area_fraction=.5))
    selection = result["support_selection"]
    assert selection["candidate_cell_count"] == 4
    assert selection["retained_cell_count"] == 3
    assert selection["retained_area_fraction"] == pytest.approx(.75, abs=1e-4)
    assert selection["candidate_cells"][0]["valid_days"] == 0
    assert not selection["candidate_cells"][0]["retained"]
    assert result["hydraulic_support"]["means"]["wilting_point"] == pytest.approx(.1)
    assert result["hydraulic_support"]["area_m2"] == pytest.approx(selection["retained_area_m2"])
    expected = mask.copy()
    expected.values[0, 0] = False
    np.testing.assert_array_equal(frozen_mask(mask, result), expected)
    path = tmp_path/"reference.json"
    path.write_text(json.dumps(result))
    assert load_reference(path) == result
    assert result["schema_version"] == "gssm-native-p01-p99-support-v2"


def test_sparse_and_empty_support_still_fail():
    gssm, mask, hyd = inputs()
    gssm.values[:, 0, :] = np.nan
    gssm.values[:, 1, 0] = np.nan
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture",
        coverage_policy=dict(minimum_valid_fraction=.99, minimum_area_fraction=.5))
    with pytest.raises(ValueError, match="Retained GSSM area fraction"):
        derive_reference(gssm, mask, hyd, **options)
    gssm.values[:] = np.nan
    with pytest.raises(ValueError, match="No GSSM cells"):
        derive_reference(gssm, mask, hyd, **options)


def test_retained_cells_still_need_99_percent_of_ten_year_calendar():
    gssm, mask, hyd = inputs()
    gssm.values[:36, 0, 0] = np.nan
    gssm.values[:37, 0, 1] = np.nan
    result = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"],
        hydraulic_provenance="fixture", coverage_policy=dict(
            minimum_valid_fraction=.99, minimum_area_fraction=.5))
    candidates = result["support_selection"]["candidate_cells"]
    assert result["climatology"]["expected_days"] == 3653
    assert candidates[0]["retained"] and candidates[0]["valid_days"] == 3617
    assert not candidates[1]["retained"] and candidates[1]["valid_days"] == 3616


def test_all_valid_support_preserves_numerics_but_binds_new_policy():
    gssm, mask, hyd = inputs()
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    strict = derive_reference(gssm, mask, hyd, **options)
    available = derive_reference(gssm, mask, hyd, **options, coverage_policy=dict(
        minimum_valid_fraction=.99, minimum_area_fraction=.5))
    assert strict["schema_version"] == "gssm-native-p01-p99-v1"
    assert "support_selection" not in strict
    for key in ("dry_reference_factor", "wet_reference_factor", "area_mean_gssm_p01",
                "area_mean_gssm_p99", "spatial_support", "hydraulic_support"):
        assert strict[key] == available[key]
    assert strict["artifact_id"] != available["artifact_id"]


@pytest.mark.parametrize("policy", [
    {}, {"minimum_valid_fraction": .99},
    {"minimum_valid_fraction": 0, "minimum_area_fraction": .5},
    {"minimum_valid_fraction": .99, "minimum_area_fraction": 1.1},
    {"minimum_valid_fraction": True, "minimum_area_fraction": .5},
    {"minimum_valid_fraction": float("nan"), "minimum_area_fraction": .5},
])
def test_invalid_coverage_policy_rejected(policy):
    gssm, mask, hyd = inputs()
    with pytest.raises(ValueError):
        derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"],
            hydraulic_provenance="fixture", coverage_policy=policy)


SOIL_POLICY = dict(minimum_valid_fraction=.99, minimum_area_fraction=.5, exclude_cells_without_hydraulics=True)


def test_cells_without_native_hydraulics_are_excluded_with_identical_support(tmp_path):
    gssm, mask, hyd = inputs()
    # One native soil pixel has no estimate (no soil data, or outside the pedotransfer domain).
    for key in hyd:
        hyd[key].values[1, 1] = np.nan
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="Missing native hydraulic"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=dict(
            minimum_valid_fraction=.99, minimum_area_fraction=.5))
    result = derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    selection = result["support_selection"]
    assert selection["policy_version"] == "available-native-cells-v2"
    assert selection["exclude_cells_without_hydraulics"] is True
    assert selection["cells_without_hydraulics"] == 1
    assert selection["retained_cell_count"] == 3
    assert [c["reason"] for c in selection["candidate_cells"]] == ["retained"]*3 + ["missing_native_hydraulics"]
    assert result["hydraulic_support"]["area_m2"] == pytest.approx(selection["retained_area_m2"])
    assert result["hydraulic_support"]["means"]["porosity"] == pytest.approx(.5)
    # GSSM quantiles use the same three cells: the excluded cell is wet on odd days only.
    assert len(result["spatial_support"]["cells"]) == 3
    expected = mask.copy()
    expected.values[1, 1] = False
    np.testing.assert_array_equal(frozen_mask(mask, result), expected)
    path = tmp_path/"reference.json"
    path.write_text(json.dumps(result))
    assert load_reference(path) == result


def test_soil_rule_keeps_the_minimum_area_and_temporal_reasons():
    gssm, mask, hyd = inputs()
    gssm.values[:, 0, 0] = np.nan
    hyd["porosity"].values[0, 0] = np.nan      # already excluded on temporal coverage
    hyd["porosity"].values[1, 1] = np.nan
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    result = derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    reasons = [c["reason"] for c in result["support_selection"]["candidate_cells"]]
    assert reasons == ["insufficient_temporal_coverage", "retained", "retained", "missing_native_hydraulics"]
    assert result["support_selection"]["retained_area_fraction"] == pytest.approx(.5, abs=1e-3)
    hyd["porosity"].values[1, 0] = np.nan
    with pytest.raises(ValueError, match="Retained GSSM area fraction"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    hyd["porosity"].values[:] = np.nan
    with pytest.raises(ValueError, match="No GSSM cells have complete native hydraulic estimates"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)


def test_soil_rule_still_rejects_finite_invalid_hydraulics_and_bad_flags():
    gssm, mask, hyd = inputs()
    hyd["porosity"].values[1, 1] = 1.4          # a value, not a gap: this signals a data fault
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="Invalid hydraulic fields"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    gssm, mask, hyd = inputs()
    for flag in ("yes", 1, None):
        with pytest.raises(ValueError):
            derive_reference(gssm, mask, hyd, **options, coverage_policy={**SOIL_POLICY, "exclude_cells_without_hydraulics": flag})
    with pytest.raises(ValueError):
        derive_reference(gssm, mask, hyd, **options, coverage_policy={**SOIL_POLICY, "unknown_option": True})


def test_soil_rule_without_gaps_matches_available_cells_numerics():
    gssm, mask, hyd = inputs()
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    v1 = derive_reference(gssm, mask, hyd, **options, coverage_policy=dict(minimum_valid_fraction=.99, minimum_area_fraction=.5))
    v2 = derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    for key in ("dry_reference_factor", "wet_reference_factor", "spatial_support", "hydraulic_support"):
        assert v1[key] == v2[key]
    assert v1["support_selection"]["policy_version"] == "available-native-cells-v1"
    assert v1["artifact_id"] != v2["artifact_id"]


TOLERANT_POLICY = {**SOIL_POLICY, "partial_hydraulic_area_tolerance": .9}


def fine_inputs():
    """Four GSSM cells over a 0.25 degree soil grid, so that one soil pixel is a small share of a cell."""
    gssm, mask, _ = inputs()
    centres = np.arange(.125, 2, .25)
    coords = dict(y=centres[::-1], x=centres)
    template = xr.DataArray(np.ones((8, 8)), dims=("y", "x"), coords=coords).rio.write_crs(4326)
    hyd = {key: template*value for key, value in
           dict(wilting_point=.1, porosity=.5, field_capacity=.3, b_coefficient=4., conductivity_sat=20.).items()}
    return gssm, mask, hyd


def test_tolerance_step_is_unused_when_the_strict_rule_retains_enough_area():
    gssm, mask, hyd = fine_inputs()
    for key in hyd:
        hyd[key].values[0, 0] = np.nan           # one of the sixteen soil pixels of the north-west cell
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    strict = derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    tolerant = derive_reference(gssm, mask, hyd, **options, coverage_policy=TOLERANT_POLICY)
    # Three of four cells pass the strict rule, so the second step does not run
    # and the artifact is the strict one, byte for byte.
    assert strict["support_selection"]["retained_cell_count"] == 3
    assert tolerant == strict
    assert tolerant["support_selection"]["policy_version"] == "available-native-cells-v2"


def test_tolerance_step_retains_cells_with_estimates_on_the_tolerated_area(tmp_path):
    gssm, mask, hyd = fine_inputs()
    hyd["porosity"].values[:4, :4] = .6          # the north-west cell differs, to expose the weighting
    for key in hyd:
        hyd[key].values[0, 0] = np.nan           # north-west cell: 1 of 16 soil pixels without estimates
        hyd[key].values[0, 4] = np.nan           # north-east cell: 1 of 16
        hyd[key].values[4:6, 0:2] = np.nan       # south-west cell: 4 of 16
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="Retained GSSM area fraction"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=SOIL_POLICY)
    result = derive_reference(gssm, mask, hyd, **options, coverage_policy=TOLERANT_POLICY)
    selection = result["support_selection"]
    assert selection["policy_version"] == "available-native-cells-v3"
    assert selection["partial_hydraulic_area_tolerance"] == .9
    assert selection["cells_with_partial_hydraulics"] == 2
    assert selection["cells_without_hydraulics"] == 1
    assert [c["reason"] for c in selection["candidate_cells"]] == [
        "retained_partial_native_hydraulics", "retained_partial_native_hydraulics",
        "missing_native_hydraulics", "retained"]
    shares = [c["hydraulic_area_fraction"] for c in selection["candidate_cells"]]
    assert shares[3] == pytest.approx(1) and shares[2] == pytest.approx(.75, abs=1e-3)
    assert shares[0] == pytest.approx(15/16, abs=2e-3) and shares[1] == pytest.approx(15/16, abs=2e-3)
    assert selection["strict_retained_area_fraction"] < .5 <= selection["retained_area_fraction"]
    # Hydraulic means integrate over the area that has estimates.
    support = result["hydraulic_support"]
    pixel = _pixel_areas(hyd["porosity"])
    estimated = np.isfinite(hyd["porosity"].values)
    estimated[4:, :4] = False                    # the excluded south-west cell
    expected = float(np.sum(hyd["porosity"].values[estimated]*pixel[estimated])/pixel[estimated].sum())
    assert support["means"]["porosity"] == pytest.approx(expected, rel=1e-9)
    assert support["means"]["wilting_point"] == pytest.approx(.1)
    assert support["area_m2"] == pytest.approx(pixel[estimated].sum(), rel=1e-9)
    assert support["area_without_estimates_m2"] == pytest.approx(pixel[0, 0]+pixel[0, 4], rel=1e-6)
    assert 0 < support["area_fraction_without_estimates"] < .1
    # The GSSM footprint is the three complete cells, each with its full area.
    assert len(result["spatial_support"]["cells"]) == 3
    assert result["spatial_support"]["area_m2"] == pytest.approx(selection["retained_area_m2"])
    expected_mask = mask.copy()
    expected_mask.values[1, 0] = False
    np.testing.assert_array_equal(frozen_mask(mask, result), expected_mask)
    path = tmp_path/"reference.json"
    path.write_text(json.dumps(result))
    assert load_reference(path) == result


def _pixel_areas(field):
    from pysweb.swb.references import _area, _rectangles
    return _area(*_rectangles(field))


def test_tolerance_step_still_stops_below_the_minimum_area_and_on_invalid_values():
    gssm, mask, hyd = fine_inputs()
    for key in hyd:
        hyd[key].values[:2, :] = np.nan           # both northern cells: half of the area without estimates
        hyd[key].values[4:6, 0:2] = np.nan        # south-west cell: a quarter
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="Retained GSSM area fraction"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=TOLERANT_POLICY)
    gssm, mask, hyd = fine_inputs()
    for key in hyd:
        hyd[key].values[0, 0] = np.nan
        hyd[key].values[0, 4] = np.nan
        hyd[key].values[4:6, 0:2] = np.nan
    hyd["porosity"].values[7, 7] = 1.4            # a finite value outside physical bounds is a data fault
    with pytest.raises(ValueError, match="Invalid hydraulic fields"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=TOLERANT_POLICY)


@pytest.mark.parametrize("value", [0, 1, 1.2, -.1, True, "0.9", float("nan"), None])
def test_invalid_tolerance_rejected(value):
    gssm, mask, hyd = fine_inputs()
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="partial_hydraulic_area_tolerance"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy={**SOIL_POLICY, "partial_hydraulic_area_tolerance": value})


def test_tolerance_requires_the_soil_rule():
    gssm, mask, hyd = fine_inputs()
    options = dict(site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    with pytest.raises(ValueError, match="requires exclude_cells_without_hydraulics"):
        derive_reference(gssm, mask, hyd, **options, coverage_policy=dict(
            minimum_valid_fraction=.99, minimum_area_fraction=.5, partial_hydraulic_area_tolerance=.9))


def test_reference_years_are_those_of_the_station_workflow_unless_named(tmp_path):
    """The station workflow takes 2011 to 2020; a run may name other years within the record of the product."""
    from pysweb.swb.references import FULL_CLIMATOLOGY, STATION_CLIMATOLOGY
    assert STATION_CLIMATOLOGY == ("2011-01-01", "2020-12-31") and FULL_CLIMATOLOGY == ("2000-03-05", "2020-12-31")
    gssm, mask, hyd = inputs()
    record = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture")
    assert (record["climatology"]["start"], record["climatology"]["end"], record["climatology"]["expected_days"]) == ("2011-01-01", "2020-12-31", 3653)
    named = derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture",
                             climatology=STATION_CLIMATOLOGY)
    assert named == record
    # A value of a day outside the named years is no part of the climatology.
    with pytest.raises(ValueError, match="outside the reference climatology 2012-01-01 to 2020-12-31"):
        derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture",
                         climatology=("2012-01-01", "2020-12-31"))
    # Years before the product begins are refused.
    with pytest.raises(ValueError, match="within the record of GSSM1km, 2000-03-05 to 2020-12-31"):
        derive_reference(gssm, mask, hyd, site="fixture", sources=["synthetic"], hydraulic_provenance="fixture",
                         climatology=("1999-01-01", "2020-12-31"))

