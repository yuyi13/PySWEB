"""
Script: collection_rerun.py
Objective: Compute the soil water balance of a released SWEB run again from the 4 files of the run (soil moisture, water fluxes, forcing, soil layers), with the settings in their headers or with another dry bound, and write new files of the same kind. The settings of the files are tried first: they have to give back the values of the files.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-29
Last updated: 2027-01-01
Inputs: The 4 files of one run of a SWEB data collection. Optional: a reference record with another dry bound (pysweb dry-bound), the site calibration record that belongs to it (two bounds, or six values), a label for the new variant and a JSON file with texts for the headers.
Outputs: A soil moisture file and a water flux file with new values, and a report (JSON) with the settings, the comparison with the present files, the error of the daily water balance and the checksums of inputs and outputs. With --check-only the report alone.
Usage: pysweb collection-rerun --soil-moisture FILE --water-fluxes FILE --forcing FILE --soil-layers FILE --output-dir FOLDER [--reference-file reference.json] [--workers 4]; from Python, pysweb.collection_rerun.rerun(...)
Dependencies: numpy, netCDF4; numba for the compiled solver (pysweb[speed]); pysweb
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import os
import signal
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pysweb.io.collection import ADJUSTMENTS, FLUXES, FORCING, KINDS, SETTINGS, SIX_VALUES, STATES, NewFile, RunFiles, attributes
from pysweb.io.provenance import atomic_json, input_manifest, sha256
from pysweb.swb.formulation import ARIDITY_REFERENCE_VERSION, SITE_PARAMETERS, load_reference, load_site_calibration, six_values

REPORT_VERSION = "collection-rerun-v1"
# Squares in every part of the grid on which the settings of the files are tried before other settings go in.
CHECK_SQUARES = 100
# What the rounding of the files explains. They hold rain and ET to 0.001 mm and NDVI to 0.0001, so a repeated run
# gives numbers within 1 step of the stored ones. After heavy rain on a wet soil the rounding can change the number
# of steps that the solver takes for a day, and the states then differ by more for a while: such values may make up
# 1% of a variable. The mean is the sharper test: in 10 released runs the rounding moved it by less than 0.005 steps,
# and in the 8 with a dry factor, a factor that was wrong by 0.0005 moved it by 0.12 steps or more.
WITHIN_STEPS = 1
SHARE_BEYOND = 0.01
MEAN_STEPS = 0.05
# Days that a comparison takes at a time (the files store 32 days in a piece), and squares of a trial in one task.
BLOCK_DAYS = 256
BLOCK_SQUARES = 16
# Attributes that follow from the run and are not for the user to state.
FIXED = ("Conventions", "site", "mode", "variant", "dry_bound", "run_start", "analysis_start", "history", "date_created", "grid_crs")
FIXED_BEGINNINGS = ("sweb_", "sha256_", "time_coverage", "geospatial_", "station_")
# How the history of a new file names the values of a six-value site calibration.
SIX_WORDS = dict(porosity_factor="porosity factor {:g}", extraction_threshold_factor="threshold factor {:g}",
                 root_beta="root coefficient {:g}", supply_tau_days="supply timescale {:g} days",
                 diff_factor="diffusivity length {:g} mm", drainage_slope="drainage slope {:g}")


def transpiration_share(ndvi):
    """Share of transpiration in the requested ET, as the retrieval of the ET forms it."""
    return np.clip(1.26 * ndvi - .18, 0., 1.)


def solve_squares(task):
    """Solve the balance of a set of squares from their stored forcing (time, square); give stored numbers back.

    The rules are those of `pysweb swb-run`: the balance starts at field capacity, a day without forcing holds the
    state, and a square without any forcing, with incomplete soil or without a solution stays empty.
    """
    if task["backend"] == "numba":
        from pysweb.swb.accelerated import soil_water_balance_1d as solve
    else:
        from pysweb.swb.solver import soil_water_balance_1d as solve
    scales, settings, bottoms, written = (task[key] for key in ("scales", "settings", "bottoms", "written"))
    rain, demand, ndvi = (scales[name].decode(task["forcing"][name]) for name in FORCING)
    transpiration = demand * transpiration_share(ndvi)
    length, layers, count = written.stop - written.start, len(bottoms), rain.shape[1]
    results = dict(rzsm=np.full((length, layers, count), np.nan), rzsm_end=np.full((layers, count), np.nan),
                   valid_forcing=np.zeros((length, count)), **{name: np.full((length, count), np.nan) for name in FLUXES})
    column = {key: value for key, value in settings.items() if key != "diff_factor"}
    column.update(layer_depth=bottoms, layer_thickness=np.diff(np.r_[0., bottoms]))
    failures = []
    for k in range(count):
        soil = {name: values[:, k] for name, values in task["soil"].items()}
        if (np.isnan([rain[:, k], demand[:, k], transpiration[:, k]]).all()
                or not all(np.isfinite(values).all() for values in soil.values())):
            continue
        try:
            states = solve(rain[:, k], demand[:, k], {**column, **soil}, task["days"], diff_factor=settings["diff_factor"],
                           transpiration_data=transpiration[:, k])
        except (ValueError, ArithmeticError) as error:
            failures.append((k, str(error)))
            continue
        results["rzsm"][..., k] = states.to_numpy()[written]
        results["rzsm_end"][:, k] = states.attrs["final_state"]
        results["valid_forcing"][:, k] = states.attrs["forcing_valid"][written]
        for name in FLUXES:
            results[name][:, k] = states.attrs["water_balance"][name][written]
    return {name: scales[name].encode(values) for name, values in results.items()}, failures


def in_order(pool, tasks, ahead):
    """Results of the tasks in their order. Few tasks are under way at a time, because each carries its forcing."""
    waiting = deque()
    for task in tasks:
        waiting.append(pool.submit(solve_squares, task))
        if len(waiting) >= ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


class Differences:
    """Differences of new from present stored numbers, gathered for every variable and layer over the grid."""

    def __init__(self, scales):
        self.scales, self.found = scales, {}

    def add(self, new, present):
        """Take in the same squares and days of both. A state after the last day counts as one more day."""
        for layer in range(present["rzsm"].shape[1]):
            name = f"rzsm_layer_{layer + 1}"
            self._gather(name, "rzsm", new["rzsm"][:, layer], present["rzsm"][:, layer])
            if "rzsm_end" in present:
                self._gather(name, "rzsm", new["rzsm_end"][layer], present["rzsm_end"][layer])
        for name in ("valid_forcing", *FLUXES):
            self._gather(name, name, new[name], present[name])

    def _gather(self, name, variable, new, present):
        if new.shape != present.shape:
            raise ValueError(f"{variable}: the new and the present values have different shapes")
        found = self.found.setdefault(name, dict(steps=self.scales[variable].steps, values=0, one_missing=0, beyond=0,
                                                 largest=0, total=0, squares=0, present=0))
        mine, theirs = (values != self.scales[variable].fill for values in (new, present))
        found["one_missing"] += int(np.count_nonzero(mine != theirs))
        both = mine & theirs
        old = present[both].astype(np.int64)
        gap = new[both].astype(np.int64) - old
        if gap.size:
            size = np.abs(gap)
            found["values"] += int(gap.size)
            found["beyond"] += int(np.count_nonzero(size > WITHIN_STEPS))
            found["largest"] = max(found["largest"], int(size.max()))
            found["total"] += int(gap.sum())
            found["squares"] += int((gap * gap).sum())
            found["present"] += int(old.sum())

    def summary(self):
        """The differences in the units of the files: m3 m-3 for soil moisture, mm per day for the fluxes."""
        rows = {}
        for name, found in self.found.items():
            count, steps = max(1, found["values"]), found["steps"]
            rows[name] = dict(
                values=found["values"], missing_in_one_of_the_two=found["one_missing"],
                share_beyond_one_step=found["beyond"] / count, largest_difference=found["largest"] / steps,
                mean_difference=found["total"] / count / steps,
                root_mean_square_difference=(found["squares"] / count) ** .5 / steps,
                present_mean=found["present"] / count / steps,
                new_mean=(found["present"] + found["total"]) / count / steps)
        return rows

    def gaps(self):
        """Values and days with a solution that only one of the two holds. No setting of a run changes these."""
        gaps = [f"{name}: {found['one_missing']} values are missing in one of the two only"
                for name, found in self.found.items() if found["one_missing"]]
        if self.found and self.found["valid_forcing"]["largest"]:
            gaps.append("valid_forcing: the days with a solution differ")
        return gaps

    def problems(self):
        """What the rounding of the files does not explain in what was compared so far."""
        problems = self.gaps()
        for name, found in self.found.items():
            count = max(1, found["values"])
            share, mean = found["beyond"] / count, abs(found["total"]) / count
            if name == "valid_forcing":
                continue
            if share > SHARE_BEYOND:
                problems.append(f"{name}: {share:.2%} of the values differ by more than one step (at most {SHARE_BEYOND:.0%})")
            elif mean > MEAN_STEPS:
                problems.append(f"{name}: the mean differs by {mean:.2f} steps (at most {MEAN_STEPS})")
        return problems

    def verdict(self):
        """The problems over the whole grid. With an empty list the files are given back."""
        compared = any(found["values"] for name, found in self.found.items() if name.startswith("rzsm"))
        return self.problems() if compared else ["no square with values was compared", *self.problems()]


def balance_error(files, rain, output):
    """Largest error of the daily water balance in the stored numbers of a part of the grid, in mm.

    On every day with a solution the storage changes by rain minus ET, drainage and overflow. The rounding of the
    stored numbers leaves an error of `balance_limit` at most.
    """
    thickness = np.diff(np.r_[0., files.layer_bottoms])
    length, largest = len(output["rzsm"]), 0.
    for start in range(0, length, BLOCK_DAYS):
        stop = min(start + BLOCK_DAYS, length)
        states = output["rzsm"][start:stop + 1]
        if stop == length:
            states = np.concatenate([states, output["rzsm_end"][None]])
        change = np.diff(np.tensordot(files.scales["rzsm"].decode(states), thickness, axes=(1, 0)), axis=0)
        gain = np.maximum(files.scales["precipitation"].decode(rain[start:stop]), 0.)
        for name in ("actual_et", "drainage", "overflow"):
            gain = gain - files.scales[name].decode(output[name][start:stop])
        error = np.abs(change - gain)[output["valid_forcing"][start:stop] == 1]
        if error.size:
            # A day with a solution and without a value makes the error infinite.
            largest = max(largest, float(np.nan_to_num(error, nan=np.inf).max()))
    return largest


def balance_limit(files):
    """What the rounding of 2 states and 3 fluxes can add up to in a day, in mm, with 1% for the solver."""
    fluxes = sum(.5 / files.scales[name].steps for name in ("actual_et", "drainage", "overflow"))
    return 1.01 * (float(files.layer_bottoms[-1]) / files.scales["rzsm"].steps + fluxes)


def read_object(path):
    """The JSON object in a file that the user gives."""
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} cannot be read as JSON: {error}") from error
    if not isinstance(content, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return content


def new_settings(files, reference_file=None, site_calibration_file=None):
    """Settings of the new run, the attributes that record where they come from, and the reference record.

    Without a record these are the settings of the files. A reference record brings its dry factor. The factors of
    a site calibration belong to the dry bound under which they were fitted, so calibrated files take a new dry
    bound only together with a calibration record of their own. A six-value record also sets the root coefficient,
    the supply timescale, the diffusivity length, which goes with the fixed scale, and the drainage slope.
    """
    settings, header, record = dict(files.settings), {}, None
    present_id = files.header.get("sweb_reference_artifact_id")
    if reference_file is not None:
        read_object(reference_file)
        record = load_reference(reference_file)
        if record.get("site") != files.site:
            raise ValueError(f"The reference record belongs to {record.get('site')} and the files to {files.site}")
        if files.threshold_base != "reference":
            raise ValueError("The thresholds of these files start from the wilting point, so they take no dry bound")
        if files.mode == "calibrated" and site_calibration_file is None and record["artifact_id"] != present_id:
            raise ValueError("The site factors of these files were fitted under their present dry bound. Fit the site "
                             "again under the new one and give the record with --site-calibration-file")
        settings.update({key: float(record[key]) for key in ("dry_reference_factor", "wet_reference_factor")})
        index = record["aridity"]["index"] if record["schema_version"] == ARIDITY_REFERENCE_VERSION else None
        header.update(sweb_reference_artifact_id=record["artifact_id"],
                      sweb_aridity_index=None if index is None else float(index),
                      dry_bound="GSSM1km-adjusted in the upper 30 cm" if index is None
                      else f"aridity rule in the upper 30 cm (aridity index {index:g})")
    if site_calibration_file is not None:
        if files.mode != "calibrated":
            raise ValueError(f"A site calibration record goes with files of the calibrated mode; these hold the mode {files.mode}")
        account = read_object(site_calibration_file)
        fit = load_site_calibration(site_calibration_file)
        rain, reference = account.get("precipitation"), account.get("reference")
        if not all(part is None or isinstance(part, dict) for part in (rain, reference)):
            raise ValueError("The parts precipitation and reference of a site calibration record are JSON objects")
        if fit["site"] != files.site:
            raise ValueError(f"The site calibration record belongs to {fit['site']} and the files to {files.site}")
        if SIX_VALUES in files.header and not six_values(fit):
            # The 2 factors of such a record would act beside the 4 further values of the former fit.
            raise ValueError("These files hold a site calibration of six values. A record of 2 bounds states no root coefficient, "
                             "supply timescale, diffusivity length and drainage slope, and the new run would keep those of the "
                             "former fit: give a six-value record")
        if fit["extraction_threshold_base"] != files.threshold_base:
            raise ValueError(f"The site was fitted on the {fit['extraction_threshold_base']} base and the files start from "
                             f"the {files.threshold_base} base")
        # As in the station workflow, a record that names its rain without a rule was fitted with the rule of the USDA.
        rainfall = "none" if rain is None else rain.get("effective_rainfall", "smith1992")
        if rainfall != "none":
            raise ValueError(f"The site was fitted with the rain rule {rainfall}; the files take the daily rain as it is")
        if files.threshold_base == "reference":
            fitted = (reference or {}).get("artifact_id")
            if fitted is None:
                raise ValueError("The site calibration record does not name the reference record under which the site was fitted")
            if fitted != (record["artifact_id"] if record else present_id):
                raise ValueError("The site was fitted under another reference record than the one of this run")
        settings.update({key: fit[key] for key in ADJUSTMENTS})
        if six_values(fit):
            settings.update({key: float(fit[key]) for key in SITE_PARAMETERS})
        period, targets = account.get("fitted_on"), account.get("observations")
        header.update({ADJUSTMENTS[key][0]: fit[key] for key in ADJUSTMENTS},
                      sweb_site_calibration_id=fit["artifact_id"],
                      **{SIX_VALUES: fit["schema_version"] if six_values(fit) else None},
                      sweb_site_calibration_period=" to ".join(map(str, period)) if period else None,
                      sweb_site_calibration_targets="; ".join(map(str, targets)) if targets else None)
    header.update({SETTINGS[key]: settings[key] for key in SETTINGS})
    return settings, header, record


def read_texts(path):
    """Attributes that the user states for the new files; what follows from the run is refused."""
    texts = read_object(path)
    for key, value in texts.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < 2 ** 63
        if not (value is None or isinstance(value, str) or number):
            raise ValueError(f"--attributes takes a text, a number or null for an attribute, and {key} holds something else")
        if not (key.isascii() and key.isidentifier()):
            raise ValueError(f"--attributes takes names of letters, digits and underscores, and one is {key!r}")
    fixed = [key for key in texts if key in FIXED or key.startswith(FIXED_BEGINNINGS)]
    if fixed:
        raise ValueError(f"--attributes cannot set {', '.join(fixed)}: these follow from the run")
    return texts


def former_words(header, changes, *, new_bound, new_fit):
    """Words, in small letters, by which a text of the present header tells of what the new run leaves: {meaning: words}."""
    words = {}
    if new_bound:
        words.update({"GSSM1km": ("gssm",)} if changes["sweb_aridity_index"] is not None else {"the aridity index": ("aridity",)})
    period, targets = "sweb_site_calibration_period", "sweb_site_calibration_targets"
    if new_fit and any(header.get(key) != changes[key] for key in (period, targets)):
        first, last = ([day[:4] for day in str(header.get(period)).split(" to ")] * 2)[:2]
        words["the former fit of the site"] = ("fitted", *(f"{first}{sign}{last}" for sign in ("-", "\u2013", " to ")))
    return words


def new_header(present, changes, *, variant=None, texts=None, former=None):
    """Header of a new file: the present one with what the new run changes.

    `changes` and then `texts` replace attributes, and remove them where they hold None. The label of a new variant
    replaces the old one in the texts. A text that still has one of the words of `former_words` would be wrong in the
    new file, so it is refused unless the user stated it.
    """
    header = {key: value for key, value in present.items() if not key.startswith("sha256_of_source_")}
    if variant is not None:
        old, new = f"{header['variant']} variant", f"{variant} variant"
        header = {key: value.replace(old, new) if isinstance(value, str) else value for key, value in header.items()}
        header["variant"] = variant
    for key, value in {**changes, **(texts or {})}.items():
        header.pop(key, None) if value is None else header.update({key: value})
    # A new attribute stands behind the last one of its family, such as sweb_ or sha256_.
    families = {key.split("_")[0]: place for place, key in enumerate(present)}
    places = {key: place for place, key in enumerate(present)}
    header = dict(sorted(header.items(), key=lambda item: places.get(item[0], families.get(item[0].split("_")[0], len(present)))))
    for meaning, words in (former or {}).items():
        stale = [key for key, value in header.items() if isinstance(value, str) and any(word in value.casefold() for word in words)
                 and key not in (texts or {}) and key != "history" and not key.startswith("sweb_")]
        if stale:
            raise ValueError(f"The new files would still name {meaning} in {', '.join(stale)}: give the new texts of these "
                             "attributes with --attributes")
    return header


def names_of_outputs(files, folder, variant, new_bound):
    """Where the new files go: under the names of the present ones, in which the label of a new dry bound replaces the old one."""
    names = {kind: files.paths[kind].name for kind in ("soil_moisture", "water_fluxes")}
    if new_bound and files.variant is not None:
        # The label names the dry bound, in the header and in the names of the files.
        if variant is None or not (variant.isascii() and variant.isidentifier()) or variant.casefold() == files.variant.casefold():
            raise ValueError(f"These files carry the label {files.variant} of their dry bound: give the label of the new one "
                             "with --variant, in letters, digits and underscores")
        names = {kind: name.replace(f"_{files.variant}_", f"_{variant}_") for kind, name in names.items()}
    elif variant is not None:
        raise ValueError("--variant goes with a new dry bound for files that carry the label of their dry bound")
    if len({name.casefold() for name in names.values()}) < 2:
        raise ValueError(f"The soil moisture and the water fluxes both have the file name {names['soil_moisture']}, and so would "
                         "the new files: rename one of them")
    return {kind: folder / name for kind, name in names.items()}


def report_of_an_earlier_run(path):
    """The report that stands under the name of the new one; empty without one. A file of another kind is left alone."""
    if not os.path.lexists(path):
        return {}
    report = read_object(path)
    if report.get("schema_version") != REPORT_VERSION:
        raise ValueError(f"{path} is no report of this command; choose another folder")
    return report


def refuse_to_replace(files, outputs, earlier):
    """A new file may replace one that an earlier run of this command wrote, as the report beside it tells, and no other."""
    ours = {row["name"] for row in earlier.get("outputs", [])} | set(earlier.get("files_of_an_earlier_run", []))
    present = [path.stat() for path in files.paths.values()]
    for path in outputs.values():
        # The same file can have several names: on a disk that ignores the case of letters, and through links.
        if path.exists() and any(os.path.samestat(path.stat(), other) for other in present):
            raise ValueError("The new files would replace the present ones; choose another folder")
        if os.path.lexists(path) and path.name not in ours:
            raise ValueError(f"{path} exists, and no report beside it says that this command wrote it; choose another folder")


def finished(report, fingerprint, outputs):
    """Whether an earlier run of the same request passed and its files are unchanged. A report of another request is refused."""
    if not report:
        return False
    if report.get("fingerprint") != fingerprint:
        raise ValueError("The folder holds the report of a run with other inputs, settings or software; choose another folder")
    stated = {row["name"]: row["sha256"] for row in report.get("outputs", [])}
    return (bool(report.get("passed")) and set(stated) == {path.name for path in outputs}
            and all(path.exists() and sha256(path) == stated[path.name] for path in outputs))


@contextmanager
def processes(number):
    """Processes that solve squares at the same time, or None with one worker. An error drops what still waits."""
    if number == 1:
        yield None
        return
    # Workers start afresh: a copy of this process would share its open files.
    pool = ProcessPoolExecutor(number, mp_context=multiprocessing.get_context("spawn"))
    try:
        yield pool
    finally:
        pool.shutdown(cancel_futures=True)


@contextmanager
def orderly_end():
    """The signal by which a batch system or `kill` ends a program (SIGTERM) works as Ctrl-C does: workers stop, unfinished files go."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def leave(number, frame):
        signal.signal(number, signal.SIG_IGN)
        raise SystemExit(128 + number)

    before = signal.signal(signal.SIGTERM, leave)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if before is None else before)


def rerun(*, soil_moisture, water_fluxes, forcing, soil_layers, output_dir, reference_file=None, site_calibration_file=None,
          variant=None, attributes_file=None, check_squares=CHECK_SQUARES, check_only=False, skip_existing=False,
          workers=1, solver_backend=None):
    """Compute the balance of a released run again and write its files; the report is returned.

    With the settings of the files, the new values have to be the present ones. With another dry bound or site
    calibration, the settings of the files are tried first, on `check_squares` squares in every part of the grid
    (85 x 85 squares in a collection of 30 m), and have to give back the values there. `passed` in the report tells
    the outcome; without it no file is written. `check_only` stops after this trial. A request that does not fit the
    files raises ValueError before anything is computed; an error during the computation raises another exception.
    """
    began, now = time.monotonic(), datetime.now(timezone.utc)
    if workers < 1 or check_squares < 1:
        raise ValueError("The numbers of workers and of squares to check start at 1")
    if check_only and any((reference_file, site_calibration_file, variant, attributes_file)):
        raise ValueError("--check-only tries the settings of the files and takes no other dry bound, calibration, variant or texts")
    compiled = importlib.util.find_spec("numba") is not None
    if solver_backend not in (None, "reference", "numba") or (solver_backend == "numba" and not compiled):
        raise ValueError("The solver is reference (interpreted) or numba (compiled), and numba needs pip install 'pysweb[speed]'")
    if solver_backend is None:
        solver_backend = "numba" if compiled else "reference"
        if not compiled:
            print("numba is not installed. The interpreted solver is about 100 times slower: pip install 'pysweb[speed]'", flush=True)
    records = [Path(path) for path in (reference_file, site_calibration_file, attributes_file) if path is not None]
    for path in records:
        if not path.is_file():
            raise ValueError(f"{path} does not exist")
    folder = Path(output_dir).expanduser().resolve()
    with RunFiles(soil_moisture=soil_moisture, water_fluxes=water_fluxes, forcing=forcing, soil_layers=soil_layers) as files:
        settings, changes, record = new_settings(files, reference_file, site_calibration_file)
        same = settings == files.settings
        new_bound = record is not None and record["artifact_id"] != files.header.get("sweb_reference_artifact_id")
        outputs = names_of_outputs(files, folder, variant, new_bound)
        stem = outputs["soil_moisture"].name.removesuffix(".nc").removesuffix("_soil_moisture")
        report_path = folder / f"{stem}_{'check' if check_only else 'rerun'}.json"
        earlier = report_of_an_earlier_run(report_path)
        if not check_only:
            refuse_to_replace(files, outputs, earlier)
        texts = read_texts(attributes_file) if attributes_file is not None else None
        tried = check_squares if check_only or not same else None
        manifest = input_manifest(dict(settings=settings, variant=variant, texts=texts, check_only=check_only, check_squares=tried,
                                       solver_backend=solver_backend), [*files.paths.values(), *records])
        if skip_existing and finished(earlier, manifest["fingerprint"], [] if check_only else outputs.values()):
            print(f"Finished before: {report_path}", flush=True)
            return earlier
        checksums = {row["path"]: row["sha256"] for row in manifest["inputs"]}
        changes.update({f"sha256_of_source_{kind}": checksums[str(files.paths[kind].resolve())] for kind in KINDS},
                       sweb_code_sha256=manifest["software"]["code_sha256"], date_created=f"{now:%Y-%m-%d}")
        told = []
        if new_bound or not same:
            told.append(f"dry factor {settings['dry_reference_factor']:g} (before: {files.settings['dry_reference_factor']:g})")
        if site_calibration_file is not None and six_values(load_site_calibration(site_calibration_file)):
            told.append("new site calibration of six values: " + ", ".join(words.format(settings[key]) for key, words in SIX_WORDS.items()))
        elif site_calibration_file is not None:
            told.append("new site calibration")
        # What the new run changes in the settings of the files.
        moved = {key: dict(before=files.settings[key], now=value) for key, value in settings.items() if files.settings[key] != value}
        done = (f"{now:%Y-%m-%dT%H:%M:%SZ}: soil water balance computed again from the files of the run with pysweb collection-rerun, "
                + (", ".join(told) or "settings unchanged"))
        former = former_words(files.header, changes, new_bound=new_bound, new_fit=site_calibration_file is not None)
        headers = {}
        for kind in outputs:
            present = attributes(files.data[kind])
            history = "\n".join(filter(None, (present.get("history"), done)))
            headers[kind] = new_header(present, dict(changes, history=history), variant=variant, texts=texts, former=former)
        report = dict(
            schema_version=REPORT_VERSION, fingerprint=manifest["fingerprint"], site=files.site, mode=files.mode,
            variant=variant or files.variant, created=f"{now:%Y-%m-%dT%H:%M:%SZ}", solver_backend=solver_backend,
            settings=dict(present=files.settings, new=settings), settings_unchanged=same, settings_changed=moved,
            records={when: {name: held.get(f"sweb_{name}_id") for name in ("reference_artifact", "site_calibration")}
                     for when, held in (("present", files.header), ("new", {**files.header, **changes}))},
            rain_of_the_site_calibration=None if site_calibration_file is None else read_object(site_calibration_file).get("precipitation"),
            grid=list(files.shape),
            first_day=str(files.days[0].date()), first_written_day=str(files.days[files.written][0].date()),
            last_day=str(files.days[-1].date()), software=manifest["software"], inputs=manifest["inputs"],
            limits=dict(within_steps=WITHIN_STEPS, share_beyond=SHARE_BEYOND, mean_steps=MEAN_STEPS))
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(f"The folder {folder} cannot be made: {error}") from error
        new_files = {}
        try:
            with processes(workers) as pool:
                def solve(chosen, forcing, soil, groups):
                    """Solve groups of squares, each given by row and column numbers; one result for every group, in order."""
                    shared = dict(backend=solver_backend, scales=files.scales, settings=chosen, bottoms=files.layer_bottoms,
                                  days=files.days, written=files.written)
                    tasks = (dict(shared, forcing={name: values[:, rows, columns] for name, values in forcing.items()},
                                  soil={name: values[:, rows, columns] for name, values in soil.items()}) for rows, columns in groups)
                    return map(solve_squares, tasks) if pool is None else in_order(pool, tasks, 2 * workers)

                if not check_only:
                    for kind, path in outputs.items():
                        fresh = STATES if kind == "soil_moisture" else FLUXES
                        new_files[kind] = NewFile(files.data[kind], path, headers[kind], fresh)
                problems = _go_through(files, solve, settings, tried, new_files, report)
            if not problems and new_files:
                for new in new_files.values():
                    new.verify()
                report["outputs"] = [dict(name=new.path.name, sha256=sha256(new.part), size_bytes=new.part.stat().st_size)
                                     for new in new_files.values()]
            elif new_files:
                report["files_of_an_earlier_run"] = [path.name for path in outputs.values() if path.exists()]
            report.update(problems=problems, passed=not problems, seconds=round(time.monotonic() - began, 1))
            # The report goes ahead of the final names. A run that is stopped in between leaves a report whose files are
            # missing or have other checksums, and the next run may replace them.
            atomic_json(report_path, report)
            if not problems:
                for new in new_files.values():
                    new.publish()
        except ValueError as error:
            raise RuntimeError(f"The run stopped: {error}") from error
        finally:
            for new in new_files.values():
                new.abandon()
    print(f"Wrote {report_path}", flush=True)
    return report


def _go_through(files, solve, settings, tried, new_files, report):
    """Go through the parts of the grid: try the settings of the files, solve, compare and write. Returns the problems."""
    complete = np.all([np.isfinite(values).all(axis=0) for values in files.soil.values()], axis=0)
    trial, change = Differences(files.scales), Differences(files.scales)
    squares, solved, failures, error, limit = 0, 0, [], 0., balance_limit(files)
    parts, length = files.tiles(), files.written.stop - files.written.start

    def compare(differences, found, chosen):
        """Compare what was solved at the chosen squares of this part with the files, some days at a time."""
        for start in range(0, length, BLOCK_DAYS):
            days = slice(start, min(start + BLOCK_DAYS, length))
            present = files.output(rows, columns, days)
            differences.add({name: found[name] if name == "rzsm_end" else found[name][days] for name in present},
                            {name: values[(..., *chosen)] for name, values in present.items()})

    for number, (rows, columns) in enumerate(parts, 1):
        began = time.monotonic()
        forcing = files.forcing(rows, columns)
        soil = {name: values[:, rows, columns] for name, values in files.soil.items()}
        height, width = rows.stop - rows.start, columns.stop - columns.start
        if tried:
            known = np.any([(values != files.scales[name].fill).any(axis=0) for name, values in forcing.items()], axis=0)
            places = np.flatnonzero(complete[rows, columns] & known)
            # Squares at even distances in the list of those that can be solved.
            places = places[np.unique(np.linspace(0, len(places) - 1, min(tried, len(places))).round().astype(int))]
            chosen = np.unravel_index(places, (height, width))
            groups = [tuple(axis[k:k + BLOCK_SQUARES] for axis in chosen) for k in range(0, len(places), BLOCK_SQUARES)]
            found = [part for part, _ in solve(files.settings, forcing, soil, groups)]
            if found:
                compare(trial, {name: np.concatenate([part[name] for part in found], axis=-1) for name in found[0]}, chosen)
            squares += len(places)
            report["trial"] = dict(squares=squares, differences=trial.summary())
            if trial.problems():
                return ["The settings of the files do not give back the files", *trial.problems()]
        if new_files:
            found = {}
            groups = [(np.full(width, row), np.arange(width)) for row in range(height)]
            for row, (part, failed) in enumerate(solve(settings, forcing, soil, groups)):
                for name, values in part.items():
                    if name not in found:
                        found[name] = np.empty((*values.shape[:-1], height, width), values.dtype)
                    found[name][..., row, :] = values
                failures += [f"row {rows.start + row}, column {columns.start + k}: {reason}" for k, reason in failed]
            solved += int((found["rzsm_end"] != files.scales["rzsm_end"].fill).all(axis=0).sum())
            compare(change, found, (slice(None), slice(None)))
            error = max(error, balance_error(files, forcing["precipitation"][files.written], found))
            for new in new_files.values():
                new.write(rows, columns, found)
        # The next part needs this memory while it reads its forcing.
        forcing = found = None
        print(f"Part {number} of {len(parts)}: {time.monotonic() - began:.0f} s", flush=True)
    if not new_files:
        return trial.verdict()
    report.update(squares_solved=solved, squares_without_soil_or_forcing=complete.size - solved - len(failures),
                  squares_refused_by_the_solver=len(failures), examples_of_refusals=failures[:20],
                  water_balance=dict(largest_daily_error_mm=error if np.isfinite(error) else None, limit_mm=limit),
                  change=change.summary())
    # With the settings of the files the whole grid has to agree, otherwise the squares that were tried. Other settings
    # change the values and leave their gaps: a square that had a solution keeps one.
    problems = [*trial.verdict(), *change.gaps()] if tried else change.verdict()
    if error > limit:
        problems.append(f"the daily water balance of the new files is open by {error:.3f} mm (at most {limit:.3f} mm)")
    return problems


def describe(report):
    """The outcome of a run in a few lines."""
    if not report["passed"]:
        left = report.get("files_of_an_earlier_run")
        return ["Not passed; no new file was written.", *report["problems"],
                *([f"The folder still holds files of an earlier run: {', '.join(left)}"] if left else [])]
    trial = report["trial"]["differences"] if "trial" in report else report["change"]
    states = [row for name, row in trial.items() if name.startswith("rzsm")]
    where = f"{report['trial']['squares']} squares" if "trial" in report else "all squares"
    lines = [f"The settings of the files give back the files on {where}: soil moisture differs by more than one step at "
             f"{max(row['share_beyond_one_step'] for row in states):.3%} of the values at most, by {max(row['largest_difference'] for row in states):.4f} m3 m-3 at most"]
    if report["records"]["new"] != report["records"]["present"] and report["settings_unchanged"]:
        lines.append("The new record holds the same factors: the values stay as they were and the headers name the new record")
    if not report["settings_unchanged"]:
        lines += [f"{name}: {row['before']} before, {row['now']} now" for name, row in report.get("settings_changed", {}).items()]
        lines += [f"{name}: mean {row['present_mean']:.4f} before, {row['new_mean']:.4f} now" for name, row in report["change"].items()
                  if name != "valid_forcing"]
    return lines


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pysweb collection-rerun",
        description="Compute the soil water balance of a released SWEB run again from its 4 files, with the settings in "
                    "their headers or with another dry bound, and write new files of the same kind.",
        epilog="Exit status: 0 for a run that passed; 1 when a check fails or an error stops the run, and no new file "
               "is then written; 2 for a request that does not fit the files.")
    for kind, text in zip(KINDS, ("soil moisture of the run; its header holds the settings", "water fluxes of the run",
                                  "forcing of the run: daily rain, requested ET and NDVI", "soil layers of the site")):
        parser.add_argument(f"--{kind.replace('_', '-')}", required=True, metavar="FILE", help=text)
    parser.add_argument("--output-dir", required=True, metavar="FOLDER", help="folder for the new files and the report")
    parser.add_argument("--reference-file", metavar="FILE", help="record of another dry bound, as `pysweb dry-bound` writes it")
    parser.add_argument("--site-calibration-file", metavar="FILE",
                        help="site calibration record, for files of the calibrated mode: two bounds, or six values (version 3)")
    parser.add_argument("--variant", metavar="LABEL", help="label of the new dry bound, for files that carry one in their names")
    parser.add_argument("--attributes", metavar="FILE", dest="attributes_file",
                        help="JSON object with new texts for the headers, such as source and acknowledgement")
    parser.add_argument("--check-squares", type=int, default=CHECK_SQUARES, metavar="N",
                        help="squares in every part of the grid on which the settings of the files are tried before others go in "
                             "(default: %(default)s)")
    parser.add_argument("--check-only", action="store_true", help="stop after this trial and write only the report")
    parser.add_argument("--skip-existing", action="store_true", help="leave a finished run of the same request as it is")
    parser.add_argument("--workers", type=int, default=1, metavar="N", help="processes that solve squares at the same time")
    parser.add_argument("--solver-backend", choices=["reference", "numba"],
                        help="interpreted or compiled solver (default: the compiled one when numba is installed)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with orderly_end():
            report = rerun(**vars(args))
    except ValueError as error:
        parser.error(str(error))
    print("\n".join(describe(report)))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
