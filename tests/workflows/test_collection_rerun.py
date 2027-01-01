"""
Script: test_collection_rerun.py
Objective: Verify the rerun of a released run from its files. With the settings of the files it gives back the files; with another dry bound or site calibration, of two bounds or of six values, it gives the run of `pysweb swb-run` on the same inputs; files that do not belong together, wrong settings and unfinished work are found, and no file is then left.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-29
Last updated: 2027-01-01
Inputs: Synthetic forcing and soil on a small grid. `pysweb swb-run` computes the runs, and this script packs them the way a SWEB data collection does.
Outputs: Test assertions.
Usage: python -m pytest tests/workflows/test_collection_rerun.py
Dependencies: numpy, pandas, xarray, rioxarray, netCDF4, pytest; numba for one test; pysweb
"""

import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import threading

import netCDF4
import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from pysweb import cli, collection_rerun
from pysweb.io import collection
from pysweb.swb.formulation import EXTRACTION_PROFILE, FORMULATION_VERSION, REFERENCE_VERSION, canonical_id
from pysweb.swb.run import run_swb_workflow

SITE = "TEST_Site"
START = pd.Timestamp("2019-12-20")
# The output starts 20 days after the balance, and the forcing goes on for 5 days after the output.
DAYS, FIRST, MORE = 100, 20, 5
GRID, BLOCK = (7, 6), 4
BOTTOMS = np.array([50., 150., 300., 600., 1000.])
NO_FORCING, RAIN_ONLY, SOIL_GAP, SOIL_REFUSED = (0, 0), (6, 5), (3, 3), (5, 1)
EMPTY = (NO_FORCING, SOIL_GAP, SOIL_REFUSED)
STEPS = dict(precipitation=1000, requested_et=1000, ndvi=10000, rzsm=10000, rzsm_end=10000, valid_forcing=1,
             actual_et=1000, actual_transpiration=1000, drainage=1000, overflow=1000)
TYPES = dict(precipitation="i4", requested_et="i2", ndvi="i2", rzsm="i2", rzsm_end="i2", valid_forcing="u1",
             actual_et="i2", actual_transpiration="i2", drainage="i4", overflow="i4")
FILL = dict(i2=-32768, i4=-2147483648, u1=255)
STATES = ("rzsm", "rzsm_end", "valid_forcing")
FLUXES = ("actual_et", "actual_transpiration", "drainage", "overflow")
SOIL = ("porosity", "wilting_point", "available_water_capacity", "b_coefficient", "conductivity_sat")
KINDS = ("soil_moisture", "water_fluxes", "forcing", "soil_layers")
TEXTS = dict(source="PySWEB; inputs: Landsat; an aridity map", acknowledgement="The dry bound uses an aridity map.")
FIT_TEXT = "The site factors were fitted to station records of 2016-2020; the later years are independent of the fit."


def whole_forcing():
    """Daily forcing as the files store it. Every square has a series of its own, with dry weeks and 2 floods."""
    rng = np.random.default_rng(11)
    shape = (DAYS + MORE, *GRID)
    rain = np.where(rng.random(shape) < .15, rng.integers(200, 25000, shape), 0)
    rain[[8, 9, 40]] = rng.integers(90000, 160000, (3, *GRID))
    rain[60:] = 0
    et = rng.integers(3500, 9000, shape)
    ndvi = rng.integers(800, 9900, shape)
    forcing = dict(precipitation=rain, requested_et=et, ndvi=ndvi)
    for name, values in forcing.items():
        values[50:53] = FILL[TYPES[name]]
        values[(slice(None), *NO_FORCING)] = FILL[TYPES[name]]
    rain[30, 1, 1] = FILL["i4"]
    et[31, 1, 2] = ndvi[32, 2, 5] = FILL["i2"]
    et[(slice(None), *RAIN_ONLY)] = ndvi[(slice(None), *RAIN_ONLY)] = FILL["i2"]
    return {name: values.astype(TYPES[name]) for name, values in forcing.items()}


def mapped_soil():
    column = dict(porosity=[.46, .45, .44, .43, .42], wilting_point=[.11, .12, .14, .15, .16],
                  available_water_capacity=[.17, .16, .15, .14, .13], b_coefficient=[4.2, 4.6, 5.3, 6.1, 6.8],
                  conductivity_sat=[14., 11., 8., 5., 3.])
    spread = 1. + .004 * np.arange(GRID[0] * GRID[1]).reshape(GRID)
    soil = {name: (np.array(values)[:, None, None] * spread).astype("f4") for name, values in column.items()}
    soil["conductivity_sat"][(3, *SOIL_GAP)] = np.nan
    soil["available_water_capacity"][(1, *SOIL_REFUSED)] = .6
    return soil


def values_of(name, whole):
    return np.where(whole == FILL[TYPES[name]], np.nan, whole / STEPS[name])


def whole_of(name, values):
    whole = np.rint(values * STEPS[name])
    return np.where(np.isnan(whole), FILL[TYPES[name]], whole).astype(TYPES[name])


def simulate(folder, forcing, soil, **options):
    """The run of `pysweb swb-run` on the values of the stored forcing, in the stored numbers of the files."""
    folder.mkdir(parents=True)
    days = pd.date_range(START, periods=DAYS)
    place = dict(lat=-33. - .001 * np.arange(GRID[0]), lon=150. + .001 * np.arange(GRID[1]))
    rain, et, ndvi = (values_of(name, forcing[name][:DAYS]) for name in ("precipitation", "requested_et", "ndvi"))
    daily = dict(precipitation=rain, effective_precipitation=rain, et=et, E_t=et * np.minimum(np.maximum(1.26 * ndvi - .18, 0), 1))
    for name, values in daily.items():
        xr.DataArray(values, dims=("time", "lat", "lon"), coords=dict(time=days, **place), name=name).rio.write_crs(
            "EPSG:4326").to_netcdf(folder / f"{name}.nc")
    for name, values in soil.items():
        xr.DataArray(values, dims=("layer", "lat", "lon"), coords=dict(layer=np.arange(1, 6), **place), name=name,
                     attrs=dict(layer_bottoms_mm=BOTTOMS)).rio.write_crs("EPSG:4326").to_netcdf(folder / f"soil_{name}.nc")
    path = run_swb_workflow(precip=str(folder / "precipitation.nc"), effective_precip=str(folder / "effective_precipitation.nc"),
                            et=str(folder / "et.nc"), transpiration=str(folder / "E_t.nc"), soil_dir=str(folder),
                            output_dir=str(folder / "run"), dtype="float64", **options)
    with xr.open_dataset(path) as run:
        found = dict(rzsm=np.stack([run[f"rzsm_layer_{k}"].values for k in range(1, 6)], axis=1)[FIRST:],
                     rzsm_end=np.stack([run[f"final_sm_layer_{k}"].values for k in range(1, 6)]),
                     valid_forcing=run.valid_forcing_fraction.values[FIRST:], **{name: run[name].values[FIRST:] for name in FLUXES})
    return {name: whole_of(name, values) for name, values in found.items()}


def header_of(record, *, mode="default", variant=None, base=None, fit=None):
    """The header of an output file of a collection, with the settings of the run."""
    kind = f" (model paper, {variant} variant, {mode} mode)" if variant else ""
    header = dict(
        Conventions="CF-1.10, ACDD-1.3", title=f"SWEB daily soil water around {SITE}{kind}", keywords="soil", product_version="1.0.0",
        source="PySWEB; inputs: Landsat; GSSM1km surface soil moisture", dry_bound="GSSM1km-adjusted in the upper 30 cm",
        site=SITE, mode=mode, station_row=np.int32(3), grid_crs="EPSG:32611", run_start=f"{START:%Y-%m-%d}",
        time_coverage_start=f"{START + pd.Timedelta(days=FIRST):%Y-%m-%d}T00:00:00Z",
        sweb_formulation_version=FORMULATION_VERSION, sweb_code_sha256="c" * 64, sweb_root_beta=.96,
        sweb_max_root_depth_mm=1000., sweb_tau_days=5., sweb_diffusivity_factor=1500., sweb_drainage_slope=.5,
        sweb_drainage_upper_limit=25., sweb_dry_reference_factor=record["dry_reference_factor"], sweb_wet_reference_factor=1.,
        sweb_extraction_threshold_profile=EXTRACTION_PROFILE,
        sweb_effective_rainfall_method="Precomputed from preprocessing: none: equal to the daily precipitation",
        sweb_reference_artifact_id="a" * 64,
        sha256_of_source_SWEB_RZSM="d" * 64, acknowledgement="Landsat courtesy of USGS. The dry bound uses GSSM1km.",
        date_created="2026-12-22", history="2026-12-22T23:46:24Z: written by another program")
    if variant:
        header["variant"] = variant
    if base == "wilting-point":
        header.update(sweb_dry_reference_factor=1., sweb_extraction_threshold=base, dry_bound="wilting point",
                      source="PySWEB; inputs: Landsat", acknowledgement="Landsat courtesy of USGS.")
        del header["sweb_reference_artifact_id"]
    if fit:
        header.update({f"sweb_{key}": fit[key] for key in ("porosity_factor", "extraction_threshold_factor", "diffusivity_scale")},
                      sweb_site_calibration_id=fit["artifact_id"], sweb_site_calibration_period="2016-01-01 to 2020-12-31",
                      sweb_site_calibration_targets="station", comment=FIT_TEXT)
    return header


def write(path, header, variables, days=None):
    """One file of a collection. `variables` gives the dimensions and the stored numbers of every variable."""
    with netCDF4.Dataset(path, "w") as data:
        data.set_auto_maskandscale(False)
        data.setncatts(header)
        sizes = dict(time=None if days is None else len(days), layer=len(BOTTOMS), y=GRID[0], x=GRID[1])
        for name, size in sizes.items():
            if name != "time" or size:
                data.createDimension(name, size)
        fixed = dict(y=6254000. - 30. * np.arange(GRID[0]), x=334000. + 30. * np.arange(GRID[1]))
        for name, values in fixed.items():
            data.createVariable(name, "f8", (name,))[:] = values
        data.createVariable("layer_bottom", "f8", ("layer",))[:] = BOTTOMS
        data.createVariable("spatial_ref", "i4", ()).crs_wkt = "WGS 84 / UTM zone 11N"
        if days is not None:
            time = data.createVariable("time", "i4", ("time",))
            time.setncatts(dict(units="days since 1970-01-01", calendar="standard"))
            time[:] = (days - pd.Timestamp("1970-01-01")).days
            cold = data.createVariable("cold_season", "u1", ("time",), fill_value=255)
            cold[:] = np.arange(len(days)) % 7 == 0
        if days is not None and "rzsm" not in variables:
            # Fluxes and forcing hold for a day, so their files state its bounds.
            data.createDimension("nv", 2)
            data.createVariable("time_bnds", "i4", ("time", "nv"))[:] = time[:][:, None] + np.arange(2)
        for name, (dims, whole) in variables.items():
            blocks = [32 if d == "time" else 1 if d == "layer" else BLOCK for d in dims]
            # One soil property marks its gap with a fill value, the others would with NaN.
            fill = -9999. if name == "soil_conductivity_sat" else FILL.get(TYPES.get(name))
            variable = data.createVariable(name, whole.dtype, dims, zlib=True, complevel=5, shuffle=True, chunksizes=blocks, fill_value=fill)
            variable.set_auto_maskandscale(False)
            if name in STEPS and STEPS[name] > 1:
                variable.setncatts(dict(scale_factor=1 / STEPS[name], add_offset=0.))
            variable.long_name = f"stored {name}"
            variable[:] = np.where(np.isnan(whole), fill, whole) if whole.dtype == "f4" and fill else whole


def write_run(folder, header, output, forcing, soil):
    folder.mkdir(parents=True)
    label = "".join(f"_{part}" for part in (header.get("variant"), header["mode"] if "variant" in header else None) if part)
    names = dict(soil_moisture=f"SWEB_{SITE}{label}_soil_moisture.nc", water_fluxes=f"SWEB_{SITE}{label}_water_fluxes.nc",
                 forcing=f"SWEB_{SITE}_forcing.nc", soil_layers=f"SWEB_{SITE}_soil_layers.nc")
    files = {kind: folder / name for kind, name in names.items()}
    daily, layered = ("time", "y", "x"), ("layer", "y", "x")
    days = pd.date_range(START, periods=DAYS + MORE)
    dims = dict(rzsm=("time", "layer", "y", "x"), rzsm_end=layered)
    write(files["soil_moisture"], header, {name: (dims.get(name, daily), output[name]) for name in STATES}, days[FIRST:DAYS])
    fluxes = dict(header, title=header["title"].replace("soil water", "water fluxes"), history="2026-12-23T01:02:03Z: written after the states")
    write(files["water_fluxes"], fluxes, {name: (daily, output[name]) for name in FLUXES}, days[FIRST:DAYS])
    plain = {key: header[key] for key in ("Conventions", "site", "grid_crs")}
    write(files["forcing"], plain, {name: (daily, values) for name, values in forcing.items()}, days)
    write(files["soil_layers"], plain, {f"soil_{name}": (layered, values) for name, values in soil.items()})
    return files


def dry_bound(folder, index, site=SITE):
    """A record of the aridity rule, written by the command."""
    assert cli.main(["dry-bound", "--name", site, "--aridity-index", str(index), "--output-dir", str(folder)]) in (None, 0)
    return folder / "reference.json"


def site_fit(path, reference=None, **changes):
    """A site calibration record, as a fit under the reference record `reference` writes it."""
    content = dict(schema_version="site-storage-bounds-v2", formulation_version=FORMULATION_VERSION, site=SITE, porosity_factor=.97,
                   extraction_threshold_factor=.8, diffusivity_scale="retention-curve", extraction_threshold_base="reference",
                   fitted_on=["2016-01-01", "2020-12-31"], observations=["station", "network"],
                   precipitation=dict(product="GSMaP", effective_rainfall="none"))
    if reference is not None:
        content["reference"] = dict(artifact_id=reference)
    content.update(changes)
    content["artifact_id"] = canonical_id(content)
    path.write_text(json.dumps(content))
    return path


SIX = dict(root_beta=.93, supply_tau_days=7, diff_factor=2300., drainage_slope=.2)


def six_fit(path, reference=None, **changes):
    """A six-value site calibration record: the two factors, and the 4 further values of SIX."""
    return site_fit(path, reference, **{**dict(schema_version="site-parameters-v3", diffusivity_scale="fixed", **SIX), **changes})


def texts_file(folder, **more):
    """The texts for the headers under the rule."""
    path = folder / "texts.json"
    path.write_text(json.dumps(dict(TEXTS, **more)))
    return path


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    """The 80 days of the output and the squares of a trial take several turns, as those of a released run do."""
    monkeypatch.setattr(collection_rerun, "BLOCK_DAYS", 32)
    monkeypatch.setattr(collection_rerun, "BLOCK_SQUARES", 5)
    monkeypatch.setattr(collection, "READ_BACK", 32)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The present files of 5 kinds of runs: 2 of the data paper, one with other settings, and 3 of the model paper."""
    base = tmp_path_factory.mktemp("collection")
    forcing, soil = whole_forcing(), mapped_soil()
    # A dry factor of 0.65, which the headers ascribe to GSSM1km as the present files do.
    reference = dry_bound(base / "present", .43)
    record = json.loads(reference.read_text())
    fit = site_fit(base / "fit.json", "a" * 64)
    wet_fit = site_fit(base / "wet_fit.json", extraction_threshold_base="wilting-point", porosity_factor=1.08)
    other = dict(diff_factor=900., root_beta=.95, max_root_depth=800., drainage_slope=.4, drainage_upper_limit=1.)
    kinds = dict(
        default=(dict(), dict(reference_file=str(reference))),
        other_settings=(dict(), dict(reference_file=str(reference), **other)),
        labelled=(dict(variant="GSSM"), dict(reference_file=str(reference))),
        calibrated=(dict(variant="GSSM", mode="calibrated", fit=json.loads(fit.read_text())),
                    dict(reference_file=str(reference), site_calibration_file=str(fit))),
        wilting=(dict(variant="WP", mode="calibrated", base="wilting-point", fit=json.loads(wet_fit.read_text())),
                 dict(site_calibration_file=str(wet_fit))))
    made = {}
    for kind, (told, options) in kinds.items():
        output = made["default"]["output"] if kind == "labelled" else simulate(base / kind, forcing, soil, **options)
        header = header_of(record, **told)
        if kind == "other_settings":
            header.update(sweb_diffusivity_factor=900., sweb_root_beta=.95, sweb_max_root_depth_mm=800., sweb_drainage_slope=.4,
                          sweb_drainage_upper_limit=1.)
        made[kind] = dict(header=header, output=output, files=write_run(base / "files" / kind, header, output, forcing, soil))
    return dict(made, forcing=forcing, soil=soil, texts=base / "texts.json")


def call(files, output, *options):
    """The command as a user gives it; its exit status."""
    arguments = [part for kind in KINDS for part in (f"--{kind.replace('_', '-')}", str(files[kind]))]
    try:
        return cli.main(["collection-rerun", *arguments, "--output-dir", str(output), "--solver-backend", "reference", *map(str, options)])
    except SystemExit as stopped:
        return stopped.code


def stored(path):
    """Header and variables of a file as they are stored: attributes, type, dimensions, storage and numbers."""
    with netCDF4.Dataset(path) as data:
        data.set_auto_maskandscale(False)
        variables = {name: (str(v.dtype), v.dimensions, v.chunking(), v.filters(), {key: v.getncattr(key) for key in v.ncattrs()}, v[...])
                     for name, v in data.variables.items()}
        return {key: data.getncattr(key) for key in data.ncattrs()}, variables


def assert_output(folder, files, expected):
    """The new files hold the expected numbers in the form of the present files."""
    for kind, names in (("soil_moisture", STATES), ("water_fluxes", FLUXES)):
        new, old = stored(next(folder.glob(f"*_{kind}.nc")))[1], stored(files[kind])[1]
        assert list(new) == list(old)
        for name, (*form, values) in new.items():
            *old_form, present = old[name]
            assert str(form) == str(old_form), name
            np.testing.assert_array_equal(values, expected[name] if name in names else present, err_msg=name)


def report_of(folder, ending="rerun"):
    return json.loads(next(folder.glob(f"*_{ending}.json")).read_text())


def changed(files, folder, kind, change):
    """Copies of the files with a change in one of them."""
    folder.mkdir(parents=True)
    copies = {name: Path(shutil.copy(path, folder)) for name, path in files.items()}
    with netCDF4.Dataset(copies[kind], "a") as data:
        data.set_auto_maskandscale(False)
        change(data)
    return copies


# The settings of the files give back the files.

@pytest.mark.parametrize("kind", ["default", "other_settings", "calibrated", "wilting"])
def test_the_settings_of_the_files_give_back_the_files(runs, tmp_path, kind):
    files, output = runs[kind]["files"], runs[kind]["output"]
    # The runs hold what the test is about: a dry upper soil, drainage, overflow and squares without a solution.
    assert (output["drainage"] > 0).any() and (output["overflow"] > 0).any()
    empty = np.argwhere((output["rzsm_end"] == FILL["i2"]).all(axis=0))
    assert {tuple(int(k) for k in place) for place in empty} == set(EMPTY)
    assert (output["valid_forcing"][:, 6, 5] == 0).all() and (output["rzsm"][:, :, 6, 5] > 0).all()
    assert call(files, tmp_path / "new") == 0
    assert_output(tmp_path / "new", files, output)
    report = report_of(tmp_path / "new")
    assert report["passed"] and report["problems"] == [] and report["settings_unchanged"] and "trial" not in report
    # Of the 42 squares, one has no forcing, one a gap in its soil, and the solver refuses the soil of a third.
    assert report["squares_solved"] == 39 and report["squares_without_soil_or_forcing"] == 2 and report["squares_refused_by_the_solver"] == 1
    assert len(report["examples_of_refusals"]) == 1
    assert report["examples_of_refusals"][0].startswith("row 5, column 1: Invalid physical hydraulic inputs")
    assert (report["first_day"], report["first_written_day"], report["last_day"]) == ("2019-12-20", "2020-01-09", "2020-03-28")
    assert set(report["change"]) == {*(f"rzsm_layer_{k}" for k in range(1, 6)), "valid_forcing", *FLUXES}
    for name, row in report["change"].items():
        assert row["largest_difference"] == row["mean_difference"] == row["missing_in_one_of_the_two"] == 0, name
    # 80 days and the state after the last day at 39 squares.
    assert report["change"]["rzsm_layer_1"]["values"] == 81 * 39 and report["change"]["valid_forcing"]["values"] == 80 * 42
    assert 0 < report["water_balance"]["largest_daily_error_mm"] < report["water_balance"]["limit_mm"] < .11
    # The header is the present one apart from the record of this run.
    for kind_of_file in ("soil_moisture", "water_fluxes"):
        old, new = stored(files[kind_of_file])[0], stored(tmp_path / "new" / files[kind_of_file].name)[0]
        moved = {key for key in {*old, *new} if str(old.get(key)) != str(new.get(key))}
        assert moved == {"sweb_code_sha256", "sha256_of_source_SWEB_RZSM", "date_created", "history",
                         *(f"sha256_of_source_{name}" for name in KINDS)}
        assert new["history"].startswith(old["history"] + "\n") and new["history"].endswith("collection-rerun, settings unchanged")
    assert {path.name for path in (tmp_path / "new").iterdir()} == {
        files["soil_moisture"].name, files["water_fluxes"].name, files["soil_moisture"].name.replace("_soil_moisture.nc", "_rerun.json")}


def test_the_compiled_solver_gives_back_the_files(runs, tmp_path):
    pytest.importorskip("numba")
    files = runs["calibrated"]["files"]
    report = collection_rerun.rerun(**files, output_dir=tmp_path / "new")
    assert report["passed"] and report["solver_backend"] == "numba"
    assert max(row["largest_difference"] for name, row in report["change"].items() if name.startswith("rzsm")) <= 1.0001e-4


def test_a_check_writes_the_report_alone(runs, tmp_path):
    files = runs["default"]["files"]
    assert call(files, tmp_path / "all", "--check-only") == 0
    assert [path.name for path in (tmp_path / "all").iterdir()] == [f"SWEB_{SITE}_check.json"]
    report = report_of(tmp_path / "all", "check")
    # Every square with forcing and complete soil is tried: also the one that the solver refuses.
    assert report["passed"] and report["trial"]["squares"] == 40 and "change" not in report and "outputs" not in report
    assert report["trial"]["differences"]["rzsm_layer_3"]["values"] == 81 * 39
    assert call(files, tmp_path / "some", "--check-only", "--check-squares", 3) == 0
    assert report_of(tmp_path / "some", "check")["trial"]["squares"] == 3 * 4


def test_the_squares_of_a_trial_lie_across_the_whole_part(runs, tmp_path):
    # Of the 14 squares with a solution in the first part, (0, 1) is the first, (0, 2) the second and (3, 2) the last.
    for (row, column), status in {(0, 1): 1, (0, 2): 0, (3, 2): 1}.items():
        def wrong(data):
            data["rzsm"][:, 0, row, column] = data["rzsm"][:, 0, row, column] + 20

        folder = tmp_path / f"{row}_{column}"
        files = changed(runs["default"]["files"], folder / "files", "soil_moisture", wrong)
        assert call(files, folder / "new", "--check-only", "--check-squares", 2) == status, (row, column)


# Another dry bound gives the run of `pysweb swb-run` under that bound.

def test_a_record_of_the_aridity_rule_gives_the_run_of_the_grid_runner(runs, tmp_path):
    files, texts = runs["default"]["files"], texts_file(tmp_path)
    reference = dry_bound(tmp_path / "bound", .47)
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], reference_file=str(reference))
    assert (expected["rzsm"] != runs["default"]["output"]["rzsm"]).mean() > .2
    options = ("--reference-file", reference, "--attributes", texts)
    assert call(files, tmp_path / "one", *options) == 0
    assert_output(tmp_path / "one", files, expected)
    # Worker processes give the same files.
    assert call(files, tmp_path / "two", *options, "--workers", 2, "--check-squares", 5) == 0
    assert_output(tmp_path / "two", files, expected)
    record, report = json.loads(reference.read_text()), report_of(tmp_path / "one")
    assert record["dry_reference_factor"] == pytest.approx(.85) and not report["settings_unchanged"]
    assert report["settings"]["present"]["dry_reference_factor"] == pytest.approx(.65)
    assert report["settings"]["new"] == dict(report["settings"]["present"], dry_reference_factor=record["dry_reference_factor"])
    assert report["trial"]["squares"] == 40 and report_of(tmp_path / "two")["trial"]["squares"] == 5 * 4
    # The report states what the new bound changed: over the days of the output and the state after the last day.
    present = runs["default"]["output"]
    for layer in range(5):
        old, new = (np.concatenate([run["rzsm"][:, layer], run["rzsm_end"][None, layer]]) for run in (present, expected))
        old, new = (values[values != FILL["i2"]] / 1e4 for values in (old, new))
        row = report["change"][f"rzsm_layer_{layer + 1}"]
        assert row["present_mean"] == pytest.approx(old.mean()) and row["new_mean"] == pytest.approx(new.mean())
        assert row["mean_difference"] == pytest.approx((new - old).mean())
        assert row["root_mean_square_difference"] == pytest.approx(np.sqrt(((new - old) ** 2).mean()))
        assert row["largest_difference"] == pytest.approx(np.abs(new - old).max())
    for kind in ("soil_moisture", "water_fluxes"):
        header = stored(tmp_path / "one" / files[kind].name)[0]
        assert header["sweb_dry_reference_factor"] == record["dry_reference_factor"] and header["sweb_wet_reference_factor"] == 1.
        assert header["sweb_reference_artifact_id"] == record["artifact_id"] and header["sweb_aridity_index"] == .47
        assert header["dry_bound"] == "aridity rule in the upper 30 cm (aridity index 0.47)"
        assert header["source"] == TEXTS["source"] and header["acknowledgement"] == TEXTS["acknowledgement"]
        assert header["history"].endswith("collection-rerun, dry factor 0.85 (before: 0.65)")
        assert not [key for key, value in header.items() if "GSSM" in str(value)] and "sha256_of_source_SWEB_RZSM" not in header
        for name, path in files.items():
            assert header[f"sha256_of_source_{name}"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert header["sweb_code_sha256"] == report["software"]["code_sha256"]
        assert header["product_version"] == "1.0.0" and header["sweb_root_beta"] == .96
        # New attributes stand with their relatives, and the order of the others stays.
        order, before = list(header), list(stored(files[kind])[0])
        assert order[order.index("sweb_reference_artifact_id") + 1] == "sweb_aridity_index"
        assert [key for key in order if key in before] == [key for key in before if key in header]
        assert order[order.index("sweb_aridity_index") + 1:order.index("acknowledgement")] == [f"sha256_of_source_{name}" for name in KINDS]
    # The new files can be repeated from their own headers, and take another record of the rule without new texts.
    again = dict(files, **{kind: tmp_path / "one" / files[kind].name for kind in ("soil_moisture", "water_fluxes")})
    assert call(again, tmp_path / "again") == 0
    assert_output(tmp_path / "again", files, expected)
    assert call(again, tmp_path / "third", "--reference-file", dry_bound(tmp_path / "other", .3)) == 0


def test_a_record_with_the_present_factor_changes_the_header_alone(runs, tmp_path, capsys):
    """Many places keep their dry factor under the rule. Their whole grid is compared, and the header names the rule."""
    files, reference = runs["default"]["files"], dry_bound(tmp_path / "bound", .43)
    assert call(files, tmp_path / "new", "--reference-file", reference) == 2
    assert "would still name GSSM1km in source, acknowledgement" in " ".join(capsys.readouterr().err.split())
    assert call(files, tmp_path / "new", "--reference-file", reference, "--attributes", texts_file(tmp_path)) == 0
    assert "The new record holds the same factors" in capsys.readouterr().out
    assert_output(tmp_path / "new", files, runs["default"]["output"])
    report, header = report_of(tmp_path / "new"), stored(tmp_path / "new" / files["soil_moisture"].name)[0]
    assert report["passed"] and report["settings_unchanged"] and "trial" not in report
    assert report["change"]["rzsm_layer_1"]["values"] == 81 * 39
    record = json.loads(reference.read_text())["artifact_id"]
    assert header["sweb_reference_artifact_id"] == record and header["sweb_aridity_index"] == .43
    assert report["records"] == dict(present=dict(reference_artifact="a" * 64, site_calibration=None),
                                     new=dict(reference_artifact=record, site_calibration=None))
    assert header["dry_bound"] == "aridity rule in the upper 30 cm (aridity index 0.43)" and header["source"] == TEXTS["source"]
    assert header["history"].endswith("collection-rerun, dry factor 0.65 (before: 0.65)")
    # One value that differs anywhere on the grid stops the run.
    others = changed(files, tmp_path / "files", "soil_moisture", one_value_lost)
    assert call(others, tmp_path / "other", "--reference-file", reference, "--attributes", texts_file(tmp_path)) == 1
    assert [path.suffix for path in (tmp_path / "other").iterdir()] == [".json"]


def test_a_record_of_gssm1km_takes_the_place_of_the_rule(runs, tmp_path, capsys):
    """The way back: files under the rule, and a record derived from GSSM1km with the present dry factor."""
    files, texts = runs["default"]["files"], texts_file(tmp_path, source="PySWEB; inputs: Landsat; Global Aridity Index v3")
    assert call(files, tmp_path / "rule", "--reference-file", dry_bound(tmp_path / "bound", .47), "--attributes", texts) == 0
    under_rule = dict(files, **{kind: tmp_path / "rule" / files[kind].name for kind in ("soil_moisture", "water_fluxes")})
    record = dict(schema_version=REFERENCE_VERSION, formulation_version=FORMULATION_VERSION, site=SITE, wet_reference_factor=1.07,
                  dry_reference_factor=runs["default"]["header"]["sweb_dry_reference_factor"], sources=["GSSM1km"],
                  **{key: dict(stated=True) for key in ("climatology", "spatial_support", "hydraulic_support")})
    record["artifact_id"] = canonical_id(record)
    reference = tmp_path / "gssm.json"
    reference.write_text(json.dumps(record))
    assert call(under_rule, tmp_path / "back", "--reference-file", reference) == 2
    assert "would still name the aridity index in source, acknowledgement: give the new texts" in " ".join(capsys.readouterr().err.split())
    # A text that the user states is taken as it is, also where it names the former product.
    texts.write_text(json.dumps(dict(source="PySWEB; inputs: Landsat; GSSM1km surface soil moisture",
                                     acknowledgement="The aridity rule gave way to GSSM1km.")))
    assert call(under_rule, tmp_path / "back", "--reference-file", reference, "--attributes", texts) == 0
    assert_output(tmp_path / "back", files, runs["default"]["output"])
    header = stored(tmp_path / "back" / files["water_fluxes"].name)[0]
    assert header["dry_bound"] == "GSSM1km-adjusted in the upper 30 cm" and "sweb_aridity_index" not in header
    assert header["sweb_reference_artifact_id"] == record["artifact_id"] and header["sweb_wet_reference_factor"] == 1.07


def test_files_with_a_label_take_the_label_of_the_new_bound(runs, tmp_path, capsys):
    files, texts = runs["labelled"]["files"], texts_file(tmp_path, product_version="2.0.0", comment="new", keywords=None)
    options = ("--reference-file", dry_bound(tmp_path / "bound", .8), "--attributes", texts)
    assert call(files, tmp_path / "new", *options, "--variant", "ARIDITY") == 0
    assert sorted(path.name for path in (tmp_path / "new").iterdir()) == [
        f"SWEB_{SITE}_ARIDITY_default_{ending}" for ending in ("rerun.json", "soil_moisture.nc", "water_fluxes.nc")]
    header = stored(tmp_path / "new" / f"SWEB_{SITE}_ARIDITY_default_water_fluxes.nc")[0]
    assert header["variant"] == "ARIDITY" and header["title"].endswith("(model paper, ARIDITY variant, default mode)")
    # Texts are replaced, added and, with null, removed.
    assert header["product_version"] == "2.0.0" and header["comment"] == "new" and "keywords" not in header
    assert header["sweb_dry_reference_factor"] == 1.
    # From aridity 0.5 on, the bound is the wilting point: the run of the wilting-point base without a site fit.
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], extraction_threshold="wilting-point")
    for name in STATES:
        found = stored(tmp_path / "new" / f"SWEB_{SITE}_ARIDITY_default_soil_moisture.nc")[1][name][-1]
        np.testing.assert_array_equal(found, expected[name], err_msg=name)
    for wrong in ((), ("--variant", "GSSM"), ("--variant", "gssm"), ("--variant", "ARIDITY RULE"), ("--variant", "ARIDIT\u00c9")):
        assert call(files, tmp_path / "wrong", *options, *wrong) == 2
        assert "give the label of the new one with --variant" in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "wrong").exists()


def test_a_new_site_calibration_goes_in_with_its_dry_bound(runs, tmp_path, capsys):
    files, texts = runs["calibrated"]["files"], texts_file(tmp_path)
    reference = dry_bound(tmp_path / "bound", .47)
    fit = site_fit(tmp_path / "fit.json", json.loads(reference.read_text())["artifact_id"], porosity_factor=1.1,
                   extraction_threshold_factor=.9, fitted_on=["2017-01-01", "2021-12-31"])
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], reference_file=str(reference), site_calibration_file=str(fit))
    options = ("--reference-file", reference, "--variant", "ARIDITY", "--attributes", texts)
    # The present comment tells of a fit to 2016-2020.
    assert call(files, tmp_path / "new", *options, "--site-calibration-file", fit) == 2
    assert "would still name the former fit of the site in comment: give the new texts" in " ".join(capsys.readouterr().err.split())
    texts_file(tmp_path, comment="The site factors were fitted to station records of 2017-2021.")
    assert call(files, tmp_path / "new", *options, "--site-calibration-file", fit) == 0
    assert_output(tmp_path / "new", files, expected)
    header = stored(next((tmp_path / "new").glob("*_soil_moisture.nc")))[0]
    assert header["comment"] == "The site factors were fitted to station records of 2017-2021."
    report = report_of(tmp_path / "new")
    assert report["records"]["new"]["site_calibration"] == header["sweb_site_calibration_id"] != report["records"]["present"]["site_calibration"]
    assert report["rain_of_the_site_calibration"] == dict(product="GSMaP", effective_rainfall="none")
    assert (header["sweb_porosity_factor"], header["sweb_extraction_threshold_factor"], header["sweb_diffusivity_scale"]) == (1.1, .9, "retention-curve")
    assert header["sweb_site_calibration_id"] == json.loads(fit.read_text())["artifact_id"]
    assert header["sweb_site_calibration_period"] == "2017-01-01 to 2021-12-31"
    assert header["sweb_site_calibration_targets"] == "station; network"
    assert header["history"].endswith("dry factor 0.85 (before: 0.65), new site calibration")
    # Files of 2 bounds name no version of their record.
    assert "sweb_site_calibration_version" not in header
    # A record that states no period and no targets leaves none of the former fit behind.
    bare = site_fit(tmp_path / "bare.json", json.loads(reference.read_text())["artifact_id"], fitted_on=None, observations=None)
    with collection.RunFiles(**files) as opened:
        changes = collection_rerun.new_settings(opened, reference, bare)[1]
        assert "sweb_site_calibration_period" in opened.header and "sweb_site_calibration_targets" in opened.header
        assert not {"sweb_site_calibration_period", "sweb_site_calibration_targets"} & set(collection_rerun.new_header(opened.header, changes))
        # The texts on the fit stay true where the new fit has the period and the targets of the former one.
        changes = collection_rerun.new_settings(opened, reference, site_fit(
            tmp_path / "same.json", json.loads(reference.read_text())["artifact_id"], observations=["station"]))[1]
        assert collection_rerun.former_words(opened.header, changes, new_bound=False, new_fit=True) == {}


def test_a_new_site_calibration_from_the_wilting_point_needs_no_reference_record(runs, tmp_path):
    """Thresholds from the wilting point have no dry factor, so the fit names no record of one. The label stays."""
    files = runs["wilting"]["files"]
    fit = site_fit(tmp_path / "fit.json", extraction_threshold_base="wilting-point", porosity_factor=1.03, observations=["station"])
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], site_calibration_file=str(fit))
    assert (expected["rzsm"] != runs["wilting"]["output"]["rzsm"]).mean() > .2
    assert call(files, tmp_path / "new", "--site-calibration-file", fit) == 0
    assert_output(tmp_path / "new", files, expected)
    header = stored(tmp_path / "new" / files["soil_moisture"].name)[0]
    assert header["dry_bound"] == "wilting point" and header["comment"] == FIT_TEXT and "sweb_reference_artifact_id" not in header
    assert header["history"].endswith("collection-rerun, dry factor 1 (before: 1), new site calibration")


@pytest.mark.parametrize("text,stale", [
    ("Fitted to the records of the tower.", True), ("Calibration period 2016-2020.", True), ("Calibration period 2016\u20132020.", True),
    ("Records of 2016 to 2020.", True), ("Water balance of 2016-2025.", False), ("From GSSM1km.", False), (np.float64(2016.), False)])
def test_texts_on_a_former_fit_are_found(text, stale):
    present = dict(comment=text, history="fitted before", sweb_site_calibration_period="2016-01-01 to 2020-12-31")
    changes = dict(sweb_site_calibration_period="2016-01-01 to 2025-12-31", sweb_site_calibration_targets=None)
    words = collection_rerun.former_words(present, changes, new_bound=False, new_fit=True)
    if stale:
        with pytest.raises(ValueError, match="the former fit of the site in comment: give"):
            collection_rerun.new_header(present, changes, former=words)
    assert collection_rerun.new_header(present, changes, former=words, texts=dict(comment="fitted again"))["comment"] == "fitted again"
    assert stale or collection_rerun.new_header(present, changes, former=words)["comment"] == text


def test_the_former_product_is_found_in_every_spelling(runs, tmp_path, capsys):
    files = both("summary", "Soil water with a dry bound from gssm1km.")(tmp_path, runs["default"]["files"])
    options = ("--reference-file", dry_bound(tmp_path / "bound", .47), "--attributes", texts_file(tmp_path))
    assert call(files, tmp_path / "new", *options) == 2
    assert "would still name GSSM1km in summary: give the new texts" in " ".join(capsys.readouterr().err.split())


# Files that the settings do not give back are found, and nothing is written.

def shift_a_day(data):
    for name in ("precipitation", "requested_et", "ndvi"):
        data[name][1:] = data[name][:-1]


def swap_layers(data):
    values = data["soil_conductivity_sat"][:]
    data["soil_conductivity_sat"][:] = values[[1, 0, 2, 3, 4]]


def one_value_lost(data):
    data["rzsm"][40, 2, 5, 4] = FILL["i2"]


def one_day_held(data):
    data["valid_forcing"][3, 6, 0] = 0


def end_of_another_run(data):
    data["rzsm_end"][:, 4:, 4:] += 30


def drainage_of_another_run(data):
    data["drainage"][:] += 1


@pytest.mark.parametrize("kind,change,message", [
    ("forcing", shift_a_day, "of the values differ by more than one step"),
    ("soil_layers", swap_layers, "of the values differ by more than one step"),
    ("soil_moisture", one_value_lost, "rzsm_layer_3: 1 values are missing in one of the two only"),
    ("soil_moisture", one_day_held, "valid_forcing: the days with a solution differ"),
    ("soil_moisture", end_of_another_run, "rzsm_layer_1: "),
    ("water_fluxes", drainage_of_another_run, "drainage: "),
])
def test_files_that_the_settings_do_not_give_back_stop_the_run(runs, tmp_path, capsys, kind, change, message):
    files = changed(runs["default"]["files"], tmp_path / "files", kind, change)
    rule = ("--reference-file", dry_bound(tmp_path / "bound", .47), "--attributes", texts_file(tmp_path))
    for folder, options in (("same", ()), ("rule", rule), ("check", ("--check-only",))):
        assert call(files, tmp_path / folder, *options) == 1
        assert [path.suffix for path in (tmp_path / folder).iterdir()] == [".json"]
        report = json.loads(next((tmp_path / folder).iterdir()).read_text())
        assert not report["passed"] and "outputs" not in report and any(message in problem for problem in report["problems"])
        # Another dry bound does not go in before the settings of the files have given back the values.
        assert ("change" in report) == (folder == "same")
        assert message in capsys.readouterr().out


def test_files_without_a_square_to_compare_do_not_pass(runs, tmp_path):
    def no_soil(data):
        data["soil_porosity"][4] = np.nan

    files = changed(runs["default"]["files"], tmp_path / "files", "soil_layers", no_soil)
    rule = ("--reference-file", dry_bound(tmp_path / "bound", .47), "--attributes", texts_file(tmp_path))
    for folder, options in (("same", ()), ("rule", rule), ("check", ("--check-only",))):
        assert call(files, tmp_path / folder, *options) == 1
        assert "no square with values was compared" in json.loads(next((tmp_path / folder).glob("*.json")).read_text())["problems"]
        assert not list((tmp_path / folder).glob("*.nc*"))


@pytest.mark.parametrize("kind,setting,value", [
    ("default", "sweb_dry_reference_factor", .66), ("default", "sweb_root_beta", .955), ("default", "sweb_max_root_depth_mm", 800.),
    ("default", "sweb_tau_days", 4.), ("default", "sweb_diffusivity_factor", 1400.), ("default", "sweb_drainage_slope", .45),
    ("default", "sweb_drainage_upper_limit", 1.), ("calibrated", "sweb_porosity_factor", .98),
    ("calibrated", "sweb_extraction_threshold_factor", .82), ("calibrated", "sweb_diffusivity_scale", "fixed"),
])
def test_every_setting_of_the_header_reaches_the_solver(runs, tmp_path, kind, setting, value):
    """Files whose header states another value than their run had are not given back."""
    assert runs[kind]["header"][setting] != value
    files = both(setting, value)(tmp_path, runs[kind]["files"])
    assert call(files, tmp_path / "check", "--check-only") == 1
    assert "differ" in report_of(tmp_path / "check", "check")["problems"][1]


def test_rounding_passes_and_more_than_rounding_does_not():
    """The limits: one step anywhere, more at 1% of the values, a mean within 0.05 steps, validity and gaps exactly."""
    scales = {name: collection.Scale(steps, FILL[TYPES[name]], TYPES[name]) for name, steps in STEPS.items()}
    rng = np.random.default_rng(2)
    present = {name: rng.integers(1000, 3000, (400, *((5,) if name == "rzsm" else ()), 10)).astype(TYPES[name])
               for name in ("rzsm", *FLUXES)}
    present.update(rzsm_end=np.full((5, 10), 2000, "i2"), valid_forcing=np.ones((400, 10), "u1"))

    def problems(name, change):
        new = {key: values.copy() for key, values in present.items()}
        change(new[name])
        differences = collection_rerun.Differences(scales)
        differences.add(new, present)
        return differences.verdict()

    def plant(count, size):
        """Differences of `size` in both directions at `count` of the 4000 values of the second layer."""
        def change(values):
            layer = values[:, 1].reshape(-1) if values.ndim == 3 else values.reshape(-1)
            layer[:count] += np.where(np.arange(count) % 2, size, -size).astype(values.dtype)
            if values.ndim == 3:
                values[:, 1] = layer.reshape(400, 10)
        return change

    assert problems("rzsm", plant(4000, 1)) == [] and problems("rzsm", plant(40, 900)) == []
    assert problems("rzsm", plant(44, 2)) == ["rzsm_layer_2: 1.10% of the values differ by more than one step (at most 1%)"]
    assert problems("drainage", plant(44, 2)) == ["drainage: 1.10% of the values differ by more than one step (at most 1%)"]

    def drift(count):
        def change(values):
            values.reshape(-1)[:count] += 1
        return change

    assert problems("actual_et", drift(200)) == []
    assert problems("actual_et", drift(240)) == ["actual_et: the mean differs by 0.06 steps (at most 0.05)"]
    nothing = collection_rerun.Differences(scales)
    assert nothing.verdict() == ["no square with values was compared"] and nothing.problems() == []


def test_a_run_whose_water_does_not_balance_is_not_written(runs, tmp_path, monkeypatch):
    """A fault of the new run alone: the settings of the files still give back the files."""
    solve = collection_rerun.solve_squares

    def leaking(task):
        results, failures = solve(task)
        if task["settings"]["dry_reference_factor"] > .8 and results["drainage"].shape[1] == 2 and results["valid_forcing"][79, 1]:
            results["drainage"][79, 1] += 200
        return results, failures

    monkeypatch.setattr(collection_rerun, "solve_squares", leaking)
    assert call(runs["default"]["files"], tmp_path / "new", "--reference-file", dry_bound(tmp_path / "bound", .47),
                "--attributes", texts_file(tmp_path)) == 1
    report = report_of(tmp_path / "new")
    assert len(report["problems"]) == 1 and report["problems"][0].startswith("the daily water balance of the new files is open by 0.2")
    assert [path.suffix for path in (tmp_path / "new").iterdir()] == [".json"]


def test_a_square_that_loses_its_solution_stops_the_run(runs, tmp_path, monkeypatch, capsys):
    """Another dry bound changes values and leaves the squares and the days as they are."""
    files, folder, solve = runs["default"]["files"], tmp_path / "new", collection_rerun.solve_squares
    options = ("--reference-file", dry_bound(tmp_path / "bound", .47), "--attributes", texts_file(tmp_path))
    assert call(files, folder, *options) == 0
    finished = {path.name: path.read_bytes() for path in folder.glob("*.nc")}

    def losing(task):
        results, failures = solve(task)
        if task["settings"]["dry_reference_factor"] > .8 and results["drainage"].shape[1] == 2:
            for name, values in results.items():
                values[..., 0] = FILL[TYPES[name]] if name != "valid_forcing" else 0
        return results, failures

    monkeypatch.setattr(collection_rerun, "solve_squares", losing)
    assert call(files, folder, *options) == 1
    report = report_of(folder)
    # The narrow parts of the grid have 7 rows; the square of the first column loses its solution in each.
    assert f"rzsm_layer_2: {7 * 81} values are missing in one of the two only" in report["problems"]
    assert "valid_forcing: the days with a solution differ" in report["problems"]
    # The files of the earlier run stay, and the report and the closing message say so.
    assert {path.name: path.read_bytes() for path in folder.glob("*.nc")} == finished and "outputs" not in report
    assert report["files_of_an_earlier_run"] == [files["soil_moisture"].name, files["water_fluxes"].name]
    assert "The folder still holds files of an earlier run" in capsys.readouterr().out
    # These files may be replaced once the fault is gone.
    monkeypatch.setattr(collection_rerun, "solve_squares", solve)
    assert call(files, folder, *options) == 0 and "files_of_an_earlier_run" not in report_of(folder)


# Requests that do not fit the files are refused before any work.

def attribute(kind, name, value):
    def change(folder, files):
        return changed(files, folder / "files", kind, lambda data: data.setncattr(name, value))
    return change


def both(name, value):
    """An attribute of the 2 output files; None removes it."""
    def change(folder, files):
        copies = changed(files, folder / "files", "forcing", lambda data: None)
        for kind in ("soil_moisture", "water_fluxes"):
            with netCDF4.Dataset(copies[kind], "a") as data:
                data.delncattr(name) if value is None else data.setncattr(name, value)
        return copies
    return change


def coordinate(kind, name, change_of):
    def change(folder, files):
        def move(data):
            data[name][:] = change_of(data[name][:])
        return changed(files, folder / "files", kind, move)
    return change


def forcing_ends_early(folder, files):
    path = folder / "short.nc"
    daily = {name: (("time", "y", "x"), values[:DAYS - 1]) for name, values in whole_forcing().items()}
    write(path, dict(site=SITE, grid_crs="EPSG:32611"), daily, pd.date_range(START, periods=DAYS - 1))
    return dict(files, forcing=path)


def output_starts_early(folder, files):
    copies = changed(files, folder / "files", "forcing", lambda data: None)
    for kind in ("soil_moisture", "water_fluxes"):
        with netCDF4.Dataset(copies[kind], "a") as data:
            data["time"][:] = data["time"][:] - FIRST - 1
    return copies


@pytest.mark.parametrize("change,message", [
    (forcing_ends_early, "short.nc does not cover the days of the output"),
    (output_starts_early, "does not cover the days of the output"),
    (attribute("forcing", "site", "TEST_Other"), "belong to different sites"),
    (attribute("soil_layers", "grid_crs", "EPSG:32612"), "lie on different grids"),
    (coordinate("forcing", "y", lambda values: values + 30.), "lie on different grids"),
    (coordinate("water_fluxes", "x", lambda values: values + 30.), "lie on different grids"),
    (coordinate("soil_layers", "layer_bottom", lambda values: values * 2.), "have different layers"),
    (attribute("water_fluxes", "sweb_dry_reference_factor", .7), "come from different runs: sweb_dry_reference_factor differs"),
    (attribute("water_fluxes", "mode", "calibrated"), "come from different runs: mode differs"),
    (attribute("water_fluxes", "variant", "WP"), "come from different runs: variant differs"),
    (attribute("water_fluxes", "run_start", "2019-12-19"), "come from different runs: run_start differs"),
    (coordinate("water_fluxes", "time", lambda values: values + 1), "hold different days"),
    (coordinate("forcing", "time", lambda values: values + 1), "the balance needs its forcing from the first day"),
    (coordinate("forcing", "time", lambda values: values + (np.arange(len(values)) > 60)), "does not hold every day of its period once"),
    (both("run_start", "2019-12-21"), "the balance needs its forcing from the first day"),
    (both("sweb_formulation_version", "swb-implicit-depth-extraction-2p-v4"), "was computed with swb-implicit-depth-extraction-2p-v4"),
    (both("sweb_extraction_threshold_profile", "uniform"), "was computed with uniform"),
    (both("sweb_root_beta", None), "does not state sweb_root_beta"),
    (both("sweb_root_beta", np.nan), "no finite number"),
    (both("sweb_snow_factor", 2.), "does not know: sweb_snow_factor"),
    (both("sweb_effective_rainfall_method", "usda-scs"), "takes the daily precipitation as it is"),
    (both("sweb_extraction_threshold", "wilting-point"), "starts from the wilting point and still states a dry factor"),
    (both("sweb_extraction_threshold", "gssm"), "unknown base of the extraction threshold"),
    (both("sweb_porosity_factor", 3.), "porosity_factor must lie between"),
    (lambda folder, files: dict(files, forcing=files["soil_layers"]), "does not hold precipitation, requested_et, ndvi, time as a forcing file does"),
    (lambda folder, files: dict(files, soil_moisture=files["water_fluxes"]), "as a soil_moisture file does"),
    (lambda folder, files: dict(files, forcing=folder / "none.nc"), "cannot be read as a NetCDF file"),
])
def test_files_that_do_not_belong_together_are_refused(runs, tmp_path, capsys, change, message):
    files = change(tmp_path, runs["default"]["files"])
    assert call(files, tmp_path / "new") == 2
    assert message in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("kind,options,message", [
    ("default", ("--reference-file", "other site"), "belongs to TEST_Other and the files to TEST_Site"),
    ("default", ("--reference-file", "none.json"), "none.json does not exist"),
    ("default", ("--reference-file", "rule"), "would still name GSSM1km in source, acknowledgement"),
    ("default", ("--reference-file", "list"), "list.json does not hold a JSON object"),
    ("default", ("--reference-file", "no JSON"), "no.json cannot be read as JSON"),
    ("default", ("--reference-file", "rule", "--variant", "ARIDITY"), "--variant goes with a new dry bound"),
    ("default", ("--variant", "ARIDITY"), "--variant goes with a new dry bound"),
    ("default", ("--site-calibration-file", "fit"), "these hold the mode default"),
    ("default", ("--check-only", "--reference-file", "rule"), "--check-only tries the settings of the files"),
    ("default", ("--attributes", "forbidden"), "--attributes cannot set sweb_root_beta, site, dry_bound"),
    ("default", ("--attributes", "list"), "list.json does not hold a JSON object"),
    ("default", ("--attributes", "truth"), "a text, a number or null for an attribute, and source holds something else"),
    ("default", ("--attributes", "large number"), "a text, a number or null for an attribute, and version holds something else"),
    ("default", ("--attributes", "path in a name"), "names of letters, digits and underscores, and one is 'a/b'"),
    ("default", ("--workers", "0"), "start at 1"),
    ("wilting", ("--reference-file", "rule"), "take no dry bound"),
    ("wilting", ("--site-calibration-file", "fit"), "fitted on the reference base and the files start from the wilting-point base"),
    ("calibrated", ("--reference-file", "rule", "--variant", "ARIDITY"), "were fitted under their present dry bound"),
    ("calibrated", ("--reference-file", "rule", "--variant", "ARIDITY", "--site-calibration-file", "fit"), "under another reference record"),
    ("calibrated", ("--site-calibration-file", "fit for the rule"), "under another reference record"),
    ("calibrated", ("--site-calibration-file", "fit of another site"), "belongs to TEST_Other"),
    ("calibrated", ("--site-calibration-file", "fit with another rain"), "fitted with the rain rule usda-scs"),
    ("calibrated", ("--site-calibration-file", "fit with a rain product alone"), "fitted with the rain rule smith1992"),
    ("calibrated", ("--site-calibration-file", "fit with a rain text"), "precipitation and reference of a site calibration record are JSON objects"),
    ("calibrated", ("--site-calibration-file", "fit without a reference"), "does not name the reference record under which the site was fitted"),
    ("calibrated", ("--site-calibration-file", "list"), "list.json does not hold a JSON object"),
    ("default", ("--site-calibration-file", "six values"), "these hold the mode default"),
    ("calibrated", ("--site-calibration-file", "six values with half a day"), "supply_tau_days must be a whole number of days of 1 or more"),
    ("calibrated", ("--site-calibration-file", "six values with a curve"), "goes with the fixed scale"),
    ("calibrated", ("--site-calibration-file", "six values without a slope"), "as a number; without one: drainage_slope"),
    ("calibrated", ("--site-calibration-file", "two bounds with a slope"), "site-storage-bounds-v2 cannot state drainage_slope"),
    ("calibrated", ("--site-calibration-file", "six values for the rule"), "under another reference record"),
    ("calibrated", ("--site-calibration-file", "six values of another site"), "belongs to TEST_Other"),
    ("wilting", ("--site-calibration-file", "six values"), "fitted on the reference base and the files start from the wilting-point base"),
])
def test_requests_that_do_not_fit_the_files_are_refused(runs, tmp_path, capsys, kind, options, message):
    rule = dry_bound(tmp_path / "bound", .47)
    present = "a" * 64
    given = {
        "rule": rule, "other site": dry_bound(tmp_path / "other", .47, "TEST_Other"), "none.json": tmp_path / "none.json",
        "fit": site_fit(tmp_path / "fit.json", present),
        "fit for the rule": site_fit(tmp_path / "rule_fit.json", json.loads(rule.read_text())["artifact_id"]),
        "fit of another site": site_fit(tmp_path / "other_fit.json", present, site="TEST_Other"),
        "fit with another rain": site_fit(tmp_path / "rain_fit.json", present, precipitation=dict(effective_rainfall="usda-scs")),
        "fit with a rain product alone": site_fit(tmp_path / "product_fit.json", present, precipitation=dict(product="GSMaP")),
        "fit with a rain text": site_fit(tmp_path / "text_fit.json", present, precipitation="GSMaP"),
        "fit without a reference": site_fit(tmp_path / "bare_fit.json"),
        "six values": six_fit(tmp_path / "six.json", present),
        "six values with half a day": six_fit(tmp_path / "half.json", present, supply_tau_days=2.5),
        "six values with a curve": six_fit(tmp_path / "curve.json", present, diffusivity_scale="retention-curve"),
        "six values without a slope": six_fit(tmp_path / "slope.json", present, drainage_slope=None),
        "two bounds with a slope": site_fit(tmp_path / "stray.json", present, drainage_slope=0),
        "six values for the rule": six_fit(tmp_path / "rule_six.json", json.loads(rule.read_text())["artifact_id"]),
        "six values of another site": six_fit(tmp_path / "other_six.json", present, site="TEST_Other")}
    contents = {"forbidden": dict(sweb_root_beta=.95, site="other", source="fine", dry_bound="mine"), "list": ["source"],
                "truth": dict(source=True), "large number": dict(version=2 ** 70), "path in a name": {"a/b": "text"}}
    for name, content in contents.items():
        given[name] = tmp_path / f"{name.split()[0]}.json"
        given[name].write_text(json.dumps(content))
    given["no JSON"] = tmp_path / "no.json"
    given["no JSON"].write_text("source: Landsat")
    capsys.readouterr()
    assert call(runs[kind]["files"], tmp_path / "new", *(given.get(option, option) for option in options)) == 2
    assert message in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "new").exists()


def test_the_present_files_are_never_replaced(runs, tmp_path, capsys, monkeypatch):
    files = changed(runs["default"]["files"], tmp_path / "files", "forcing", lambda data: None)
    before = {kind: path.read_bytes() for kind, path in files.items()}
    (tmp_path / "link").symlink_to(tmp_path / "files")
    monkeypatch.chdir(tmp_path / "files")
    for given, folder in ((files, tmp_path / "files"), ({kind: path.name for kind, path in files.items()}, "."), (files, tmp_path / "link")):
        assert call(given, folder) == 2
        assert "would replace the present ones" in " ".join(capsys.readouterr().err.split())
        assert {kind: path.read_bytes() for kind, path in files.items()} == before and len(list((tmp_path / "files").iterdir())) == 4


    # A check replaces nothing, so its report may stand beside them.
    assert call(files, tmp_path / "files", "--check-only") == 0
    assert {kind: path.read_bytes() for kind, path in files.items()} == before
    assert {path.name for path in (tmp_path / "files").iterdir()} == {path.name for path in files.values()} | {f"SWEB_{SITE}_check.json"}


def test_a_released_file_under_another_name_is_not_replaced(runs, tmp_path, capsys):
    """On a disk that ignores the case of letters a folder has several spellings, and a file can have several names."""
    files = changed(runs["default"]["files"], tmp_path / "files", "forcing", lambda data: None)
    before = {kind: path.read_bytes() for kind, path in files.items()}
    (tmp_path / "linked").mkdir()
    os.link(files["water_fluxes"], tmp_path / "linked" / files["water_fluxes"].name)
    folders = [tmp_path / "linked"] + [folder for folder in (tmp_path / "FILES",) if folder.exists()]
    for folder in folders:
        assert call(files, folder) == 2
        assert "would replace the present ones" in " ".join(capsys.readouterr().err.split())
        assert {kind: path.read_bytes() for kind, path in files.items()} == before and not list(folder.glob("*.json"))


def test_only_files_of_an_earlier_run_are_replaced(runs, tmp_path, capsys):
    """Files of another variant, a folder and a broken link under the name of a new file stay, and so does another JSON file."""
    files, name = runs["labelled"]["files"], f"SWEB_{SITE}_ARIDITY_default_water_fluxes.nc"
    options = ("--reference-file", dry_bound(tmp_path / "bound", .47), "--variant", "ARIDITY", "--attributes", texts_file(tmp_path))

    def refused(folder, message):
        found = {path.name: path.read_bytes() if path.is_file() else None for path in folder.iterdir()}
        assert call(files, folder, *options) == 2 and message in " ".join(capsys.readouterr().err.split())
        assert {path.name: path.read_bytes() if path.is_file() else None for path in folder.iterdir()} == found

    places = {kind: tmp_path / kind for kind in ("file", "folder", "link", "report")}
    for place in places.values():
        place.mkdir()
    (places["file"] / name).write_bytes(b"released")
    (places["folder"] / name).mkdir()
    (places["link"] / name).symlink_to(tmp_path / "nowhere.nc")
    for kind in ("file", "folder", "link"):
        refused(places[kind], "no report beside it says that this command wrote it")
    report = places["report"] / f"SWEB_{SITE}_ARIDITY_default_rerun.json"
    for content, message in ((dict(site=SITE), "is no report of this command"), ("notes", "does not hold a JSON object")):
        report.write_text(json.dumps(content))
        refused(places["report"], message)
    # What this command wrote it may write again, also for another request.
    report.unlink()
    assert call(files, places["report"], *options) == 0
    other = ("--reference-file", dry_bound(tmp_path / "other", .44), *options[2:])
    assert call(files, places["report"], *other) == 0
    assert stored(places["report"] / name)[0]["sweb_aridity_index"] == .44


def test_places_and_names_that_cannot_hold_the_new_files_are_refused(runs, tmp_path, capsys):
    files, place = runs["default"]["files"], tmp_path / "place"
    place.write_text("a file")
    for folder in (place, place / "below"):
        assert call(files, folder) == 2
        assert "cannot be made" in " ".join(capsys.readouterr().err.split())
    assert place.read_text() == "a file"
    # Soil moisture and water fluxes of one name in 2 folders.
    copies = dict(files)
    for kind in ("soil_moisture", "water_fluxes"):
        (tmp_path / kind).mkdir()
        copies[kind] = Path(shutil.copy(files[kind], tmp_path / kind / ("run.nc" if kind == "soil_moisture" else "RUN.nc")))
    assert call(copies, tmp_path / "new") == 2
    assert "both have the file name run.nc" in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "new").exists()


def test_the_compiled_solver_is_refused_without_numba(runs, tmp_path, monkeypatch, capsys):
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: None if name == "numba" else find(name, *more))
    files = runs["default"]["files"]
    assert call(files, tmp_path / "new", "--solver-backend", "numba") == 2
    assert "numba needs pip install" in " ".join(capsys.readouterr().err.split()) and not (tmp_path / "new").exists()
    with pytest.raises(ValueError, match="The solver is reference"):
        collection_rerun.rerun(**files, output_dir=tmp_path / "new", solver_backend="fortran")
    assert collection_rerun.rerun(**files, output_dir=tmp_path / "new", check_only=True, check_squares=1)["solver_backend"] == "reference"
    assert "about 100 times slower" in capsys.readouterr().out


# Finished work is kept, and unfinished work leaves nothing behind.

def test_a_finished_run_is_left_as_it_is(runs, tmp_path, capsys, monkeypatch):
    files, folder = runs["default"]["files"], tmp_path / "new"
    assert call(files, folder, "--skip-existing") == 0
    before = {path.name: path.stat().st_mtime_ns for path in folder.iterdir()}
    solve = collection_rerun.solve_squares
    monkeypatch.setattr(collection_rerun, "solve_squares", lambda task: pytest.fail("a finished run was solved again"))
    assert call(files, folder, "--skip-existing") == 0
    assert {path.name: path.stat().st_mtime_ns for path in folder.iterdir()} == before
    assert "Finished before" in capsys.readouterr().out
    # Another request does not take the finished run for its own.
    assert call(files, folder, "--skip-existing", "--reference-file", dry_bound(tmp_path / "bound", .47),
                "--attributes", texts_file(tmp_path)) == 2
    assert "the report of a run with other inputs, settings or software" in " ".join(capsys.readouterr().err.split())
    # A file that was changed or lost is computed again.
    monkeypatch.setattr(collection_rerun, "solve_squares", solve)
    with netCDF4.Dataset(folder / files["soil_moisture"].name, "a") as data:
        data["rzsm"][3, 0, 1, 1] = 1234
    assert call(files, folder, "--skip-existing") == 0
    assert_output(folder, files, runs["default"]["output"])
    (folder / files["water_fluxes"].name).unlink()
    assert call(files, folder, "--skip-existing") == 0
    assert_output(folder, files, runs["default"]["output"])


def test_a_check_that_failed_is_made_again(runs, tmp_path, capsys):
    options = ("--check-only", "--check-squares", 1, "--skip-existing")
    files = changed(runs["default"]["files"], tmp_path / "files", "soil_layers", swap_layers)
    for kind, given, status, again in (("wrong", files, 1, False), ("right", runs["default"]["files"], 0, True)):
        assert call(given, tmp_path / kind, *options) == status and "Finished before" not in capsys.readouterr().out
        assert call(given, tmp_path / kind, *options) == status and ("Finished before" in capsys.readouterr().out) == again


def test_an_interrupted_run_leaves_no_file(runs, tmp_path, monkeypatch):
    files, folder, write_part, parts = runs["default"]["files"], tmp_path / "new", collection.NewFile.write, []

    def interrupted(self, rows, columns, values):
        parts.append((rows, columns))
        if len(parts) == 4:
            assert len(list(folder.glob("*.nc.part"))) == 2 and not list(folder.glob("*.nc"))
            raise KeyboardInterrupt
        write_part(self, rows, columns, values)

    monkeypatch.setattr(collection.NewFile, "write", interrupted)
    with pytest.raises(KeyboardInterrupt):
        call(files, folder)
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("workers", [1, 2])
def test_the_signal_of_a_batch_system_ends_a_run_in_order(runs, tmp_path, monkeypatch, workers):
    """After SIGTERM no worker goes on and no unfinished file stays, and the program has its former answer to the signal."""
    files, folder, seen = runs["default"]["files"], tmp_path / "new", []

    def signalled(self, rows, columns, values):
        seen.append((len(list(folder.glob("*.nc.part"))), len(multiprocessing.active_children())))
        signal.raise_signal(signal.SIGTERM)

    def signalled_again(self, abandon=collection.NewFile.abandon):
        signal.raise_signal(signal.SIGTERM)
        abandon(self)

    monkeypatch.setattr(collection.NewFile, "write", signalled)
    # A second signal does not disturb the end.
    monkeypatch.setattr(collection.NewFile, "abandon", signalled_again)
    before = signal.getsignal(signal.SIGTERM)
    assert call(files, folder, "--workers", workers) == 143
    assert seen == [(2, 0 if workers == 1 else 2)]
    assert list(folder.iterdir()) == [] and not multiprocessing.active_children()
    assert signal.getsignal(signal.SIGTERM) == before


def test_the_command_runs_outside_the_main_thread(runs, tmp_path):
    """Only the main thread of a program can answer signals."""
    status = []
    thread = threading.Thread(target=lambda: status.append(call(runs["default"]["files"], tmp_path / "new", "--check-only", "--check-squares", 1)))
    thread.start()
    thread.join()
    assert status == [0]


@pytest.mark.parametrize("renamed", [0, 1])
def test_a_run_that_stops_before_its_files_have_their_names_is_repeated(runs, tmp_path, monkeypatch, capsys, renamed):
    """The report comes first. It names files that are missing, so the run counts as unfinished, and the next one may go on."""
    files, folder, publish, done = runs["default"]["files"], tmp_path / "new", collection.NewFile.publish, []

    def stopped(self):
        if len(done) == renamed:
            raise KeyboardInterrupt
        done.append(publish(self))

    monkeypatch.setattr(collection.NewFile, "publish", stopped)
    with pytest.raises(KeyboardInterrupt):
        call(files, folder)
    names = [files[kind].name for kind in ("soil_moisture", "water_fluxes")]
    assert sorted(path.name for path in folder.iterdir()) == sorted([f"SWEB_{SITE}_rerun.json", *names[:renamed]])
    assert [row["name"] for row in report_of(folder)["outputs"]] == names
    monkeypatch.setattr(collection.NewFile, "publish", publish)
    assert call(files, folder, "--skip-existing") == 0
    assert "Finished before" not in capsys.readouterr().out
    assert_output(folder, files, runs["default"]["output"])
    for row in report_of(folder)["outputs"]:
        content = (folder / row["name"]).read_bytes()
        assert (hashlib.sha256(content).hexdigest(), len(content)) == (row["sha256"], row["size_bytes"])


def test_an_error_of_the_computation_is_no_refused_request(runs, tmp_path, monkeypatch):
    """Status 2 is for requests. A value that the files cannot store stops the run with an error, and no file stays."""
    def outside(task):
        raise ValueError("a value lies outside the range that int16 can store")

    monkeypatch.setattr(collection_rerun, "solve_squares", outside)
    with pytest.raises(RuntimeError, match="The run stopped: a value lies outside"):
        call(runs["default"]["files"], tmp_path / "new")
    assert list((tmp_path / "new").iterdir()) == []


@pytest.mark.parametrize("name", ["rzsm", "rzsm_end", "overflow", "time", "cold_season", "y", "layer_bottom", "time_bnds"])
def test_a_file_that_does_not_hold_what_was_written_is_not_published(runs, tmp_path, monkeypatch, name):
    files, folder, verify = runs["default"]["files"], tmp_path / "new", collection.NewFile.verify

    def damaged(self):
        if name in self.fresh:
            self.data[name][-1, ..., 6, 3] += 1
        elif name in self.data.variables and name not in (*STATES, *FLUXES):
            self.data[name][-1] = self.data[name][-1] + 1
        verify(self)

    monkeypatch.setattr(collection.NewFile, "verify", damaged)
    with pytest.raises(OSError, match=f"does not hold what was written into {name}$"):
        call(files, folder)
    assert list(folder.iterdir()) == []


# How numbers are stored.

def test_stored_numbers_and_values_convert_exactly(tmp_path):
    scale = collection.Scale(10000., -32768, "<i2")
    whole = np.arange(-32767, 32768, dtype="i2")
    np.testing.assert_array_equal(scale.encode(scale.decode(whole)), whole)
    assert np.isnan(scale.decode(np.array([-32768], "i2")))[0] and scale.encode(np.array([np.nan]))[0] == -32768
    for value in (3.2768, -3.2768, np.inf):
        with pytest.raises(ValueError, match="outside the range that int16 can store"):
            scale.encode(np.array([value]))
    with netCDF4.Dataset(tmp_path / "variables.nc", "w") as data:
        data.createDimension("x", 2)
        for name, kind, fill, attributes in (("good", "i4", -1, dict(scale_factor=.001)), ("plain", "u1", 255, {}),
                                             ("real", "f4", -1., dict(scale_factor=.001)), ("no_fill", "i4", None, dict(scale_factor=.001)),
                                             ("odd", "i4", -1, dict(scale_factor=.0003)), ("shifted", "i4", -1, dict(scale_factor=.001, add_offset=5.)),
                                             ("negative", "i4", -1, dict(scale_factor=-.001))):
            data.createVariable(name, kind, ("x",), fill_value=fill).setncatts(attributes)
        assert collection.Scale.of(data["good"]) == collection.Scale(1000., -1, "<i4")
        assert collection.Scale.of(data["plain"]) == collection.Scale(1., 255, "|u1")
        for name in ("real", "no_fill", "odd", "shifted", "negative"):
            with pytest.raises(ValueError, match=f"{name} is not stored as whole numbers"):
                collection.Scale.of(data[name])


# A site calibration of six values.

SIX_TEXT = "The six parameters of the site were fitted to station records of 2016-2025."
SIX_WORDS = ("porosity factor 1.1, threshold factor 0.9, root coefficient 0.93, supply timescale 7 days, "
             "diffusivity length 2300 mm, drainage slope 0.2")


@pytest.fixture(scope="module")
def six_run(runs, tmp_path_factory):
    """The calibrated files under a new dry bound and a six-value record, and the run of the grid runner with these options."""
    base = tmp_path_factory.mktemp("six")
    files = runs["calibrated"]["files"]
    reference = dry_bound(base / "bound", .47)
    fit = six_fit(base / "six.json", json.loads(reference.read_text())["artifact_id"], porosity_factor=1.1,
                  extraction_threshold_factor=.9, fitted_on=["2016-01-01", "2025-12-31"], observations=["station"])
    # The options of the grid runner, stated one by one: the record is not read on this side.
    expected = simulate(base / "independent", runs["forcing"], runs["soil"], reference_file=str(reference), porosity_factor=1.1,
                        extraction_threshold_factor=.9, **SIX)
    options = ("--reference-file", reference, "--variant", "ARIDITY", "--site-calibration-file", fit)
    return dict(base=base, files=files, reference=reference, fit=fit, expected=expected, options=options)


def test_six_values_go_in_with_their_dry_bound(runs, six_run, tmp_path, capsys):
    files, expected, options = six_run["files"], six_run["expected"], six_run["options"]
    # The six values are another run than the two factors of the present files under the new bound.
    two = simulate(tmp_path / "two", runs["forcing"], runs["soil"], reference_file=str(six_run["reference"]), porosity_factor=1.1,
                   extraction_threshold_factor=.9, diffusivity_scale="retention-curve")
    assert (expected["rzsm"] != two["rzsm"]).mean() > .5 and (expected["drainage"] != two["drainage"]).mean() > .2
    # The present comment tells of a fit to 2016-2020, and the new fit covers 2016 to 2025.
    assert call(files, tmp_path / "new", *options, "--attributes", texts_file(tmp_path)) == 2
    assert "would still name the former fit of the site in comment: give the new texts" in " ".join(capsys.readouterr().err.split())
    assert call(files, tmp_path / "new", *options, "--attributes", texts_file(tmp_path, comment=SIX_TEXT)) == 0
    told = capsys.readouterr().out
    assert_output(tmp_path / "new", files, expected)
    identity = json.loads(six_run["fit"].read_text())["artifact_id"]
    for kind in ("soil_moisture", "water_fluxes"):
        header = stored(next((tmp_path / "new").glob(f"*_{kind}.nc")))[0]
        found = {key: header[f"sweb_{name}"] for key, name in dict(
            root_beta="root_beta", supply_tau_days="tau_days", diff_factor="diffusivity_factor", drainage_slope="drainage_slope",
            porosity_factor="porosity_factor", extraction_threshold_factor="extraction_threshold_factor",
            diffusivity_scale="diffusivity_scale").items()}
        assert found == dict(SIX, supply_tau_days=7., porosity_factor=1.1, extraction_threshold_factor=.9, diffusivity_scale="fixed")
        assert all(type(value) is not bool for value in found.values())
        assert header["sweb_site_calibration_id"] == identity and header["comment"] == SIX_TEXT
        assert header["sweb_site_calibration_period"] == "2016-01-01 to 2025-12-31"
        assert header["sweb_site_calibration_targets"] == "station" and header["variant"] == "ARIDITY"
        assert header["history"].endswith(f"dry factor 0.85 (before: 0.65), new site calibration of six values: {SIX_WORDS}")
        # The files name the version of their record, by which a later run knows that they hold six values.
        assert header["sweb_site_calibration_version"] == "site-parameters-v3"
        assert {key for key in header if key.startswith("sweb_")} == {key for key in stored(files[kind])[0] if key.startswith("sweb_")} | {
            "sweb_aridity_index", "sweb_site_calibration_version"}
    report = report_of(tmp_path / "new")
    assert report["passed"] and not report["settings_unchanged"] and report["trial"]["squares"] > 0
    assert report["settings_changed"] == dict(
        root_beta=dict(before=.96, now=.93), supply_tau_days=dict(before=5., now=7.), diff_factor=dict(before=1500., now=2300.),
        drainage_slope=dict(before=.5, now=.2), dry_reference_factor=dict(before=.65, now=.85),
        porosity_factor=dict(before=.97, now=1.1), extraction_threshold_factor=dict(before=.8, now=.9),
        diffusivity_scale=dict(before="retention-curve", now="fixed"))
    assert report["settings"]["new"]["supply_tau_days"] == 7. and report["settings"]["present"]["supply_tau_days"] == 5.
    assert report["records"]["new"]["site_calibration"] == identity != report["records"]["present"]["site_calibration"]
    for line in ("root_beta: 0.96 before, 0.93 now", "supply_tau_days: 5.0 before, 7.0 now", "diff_factor: 1500.0 before, 2300.0 now",
                 "drainage_slope: 0.5 before, 0.2 now", "diffusivity_scale: retention-curve before, fixed now"):
        assert line in told, line


def test_files_of_six_values_are_given_back_from_their_headers(runs, six_run, tmp_path, capsys):
    """The headers of the new files state all that the run needs: computed again alone, they give the files back."""
    files, base = six_run["files"], six_run["base"]
    assert call(files, base / "new", *six_run["options"], "--attributes", texts_file(tmp_path, comment=SIX_TEXT)) == 0
    new = dict(files, **{kind: next((base / "new").glob(f"*_{kind}.nc")) for kind in ("soil_moisture", "water_fluxes")})
    assert call(new, tmp_path / "again") == 0
    assert_output(tmp_path / "again", new, six_run["expected"])
    report = report_of(tmp_path / "again")
    assert report["passed"] and report["settings_unchanged"] and report["settings_changed"] == {} and "trial" not in report
    assert all(row["largest_difference"] == 0 for row in report["change"].values())
    # The record of these files, given again, changes nothing, and a record with another value is another run.
    capsys.readouterr()
    assert call(new, tmp_path / "same", "--site-calibration-file", six_run["fit"]) == 0
    assert_output(tmp_path / "same", new, six_run["expected"])
    assert report_of(tmp_path / "same")["settings_unchanged"]
    assert "holds the same factors" not in capsys.readouterr().out
    # A record of 2 bounds would act beside the 4 further values of the former fit, so it is refused.
    identity = json.loads(six_run["reference"].read_text())["artifact_id"]
    assert call(new, tmp_path / "two", "--site-calibration-file", site_fit(tmp_path / "two.json", identity)) == 2
    assert "These files hold a site calibration of six values. A record of 2 bounds states no root coefficient" in " ".join(
        capsys.readouterr().err.split())
    assert not (tmp_path / "two").exists()
    # The version that the files name has to go with the rest of their header.
    for number, (name, value, message) in enumerate([
            ("sweb_site_calibration_version", "site-parameters-v4", "names a site calibration of six values"),
            ("sweb_diffusivity_scale", "retention-curve", "names a site calibration of six values"),
            ("sweb_site_calibration_id", None, "names a site calibration of six values"),
            ("sweb_tau_days", 2.5, "states a supply timescale that is no whole number of days of 1 or more (sweb_tau_days = 2.5)"),
            ("sweb_tau_days", 0., "states a supply timescale that is no whole number of days of 1 or more (sweb_tau_days = 0)"),
            ("sweb_tau_days", -5., "states a supply timescale that is no whole number of days")]):
        strange = both(name, value)(tmp_path / f"strange{number}", new)
        assert call(strange, tmp_path / f"refused{number}", "--check-only") == 2
        assert message in " ".join(capsys.readouterr().err.split()), name
        assert not (tmp_path / f"refused{number}").exists()
    for key, value in (("root_beta", .95), ("supply_tau_days", 2), ("diff_factor", 600.), ("drainage_slope", .45)):
        other = six_fit(tmp_path / f"{key}.json", json.loads(six_run["reference"].read_text())["artifact_id"], porosity_factor=1.1,
                        extraction_threshold_factor=.9, fitted_on=["2016-01-01", "2025-12-31"], observations=["station"], **{key: value})
        assert call(new, tmp_path / key, "--site-calibration-file", other) == 0
        report = report_of(tmp_path / key)
        assert report["settings_changed"] == {key: dict(before=float(SIX[key]), now=float(value))}, key
        wanted = simulate(tmp_path / f"{key}_independent", runs["forcing"], runs["soil"], reference_file=str(six_run["reference"]),
                          porosity_factor=1.1, extraction_threshold_factor=.9, **dict(SIX, **{key: value}))
        assert_output(tmp_path / key, new, wanted)
        assert (wanted["rzsm"] != six_run["expected"]["rzsm"]).mean() > .05, key


def test_a_record_may_close_the_drainage(runs, tmp_path):
    """A drainage slope of 0 is a value of the record: the header states it and no water leaves at the bottom."""
    files = runs["calibrated"]["files"]
    fit = six_fit(tmp_path / "closed.json", "a" * 64, drainage_slope=0, supply_tau_days=1, fitted_on=["2016-01-01", "2020-12-31"],
                  observations=["station"])
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], reference_file=str(dry_bound(tmp_path / "present", .43)),
                        porosity_factor=.97, extraction_threshold_factor=.8, **dict(SIX, drainage_slope=0., supply_tau_days=1))
    # The period and the targets are those of the present fit, so the present texts stay true.
    assert call(files, tmp_path / "new", "--site-calibration-file", fit) == 0
    assert_output(tmp_path / "new", files, expected)
    header, variables = stored(tmp_path / "new" / files["water_fluxes"].name)
    assert header["sweb_drainage_slope"] == 0. and header["sweb_tau_days"] == 1. and header["comment"] == FIT_TEXT
    assert header["history"].endswith("root coefficient 0.93, supply timescale 1 days, diffusivity length 2300 mm, drainage slope 0")
    drainage = variables["drainage"][-1]
    assert (drainage[drainage != FILL["i4"]] == 0).all() and (runs["calibrated"]["output"]["drainage"] > 0).any()
    report = report_of(tmp_path / "new")
    assert report["settings_changed"]["drainage_slope"] == dict(before=.5, now=0.)
    assert report["settings"]["new"]["drainage_slope"] == 0. and report["settings_changed"]["supply_tau_days"] == dict(before=5., now=1.)


def test_six_values_from_the_wilting_point_need_no_reference_record(runs, tmp_path):
    files = runs["wilting"]["files"]
    fit = six_fit(tmp_path / "six.json", extraction_threshold_base="wilting-point", porosity_factor=1.03, observations=["station"])
    expected = simulate(tmp_path / "independent", runs["forcing"], runs["soil"], extraction_threshold="wilting-point", porosity_factor=1.03,
                        extraction_threshold_factor=.8, **SIX)
    assert call(files, tmp_path / "new", "--site-calibration-file", fit) == 0
    assert_output(tmp_path / "new", files, expected)
    header = stored(tmp_path / "new" / files["soil_moisture"].name)[0]
    assert header["dry_bound"] == "wilting point" and "sweb_reference_artifact_id" not in header
    assert (header["sweb_root_beta"], header["sweb_tau_days"], header["sweb_diffusivity_factor"], header["sweb_drainage_slope"]) == (
        .93, 7., 2300., .2)
    assert header["history"].endswith("collection-rerun, dry factor 1 (before: 1), new site calibration of six values: porosity factor "
                                      "1.03, threshold factor 0.8, root coefficient 0.93, supply timescale 7 days, diffusivity length "
                                      "2300 mm, drainage slope 0.2")


def test_the_compiled_solver_takes_six_values(runs, six_run, tmp_path):
    pytest.importorskip("numba")
    arguments = [part for kind in KINDS for part in (f"--{kind.replace('_', '-')}", str(six_run["files"][kind]))]
    assert cli.main(["collection-rerun", *arguments, "--output-dir", str(tmp_path / "new"), "--solver-backend", "numba", "--workers", "2",
                     *map(str, six_run["options"]), "--attributes", str(texts_file(tmp_path, comment=SIX_TEXT))]) == 0
    assert_output(tmp_path / "new", six_run["files"], six_run["expected"])
