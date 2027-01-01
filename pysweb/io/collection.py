"""
Script: collection.py
Objective: Read the 4 files of one run of a SWEB data collection (soil moisture, water fluxes, forcing, soil layers) with the settings of the run from their headers, and write new files of the same kind.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-29
Last updated: 2027-01-01
Inputs: NetCDF files of one site on one grid. Daily fields are stored as whole numbers with a scale factor; the settings of the run are the sweb_* attributes.
Outputs: The settings, the days and the soil of the run, and the stored whole numbers of any part of the grid; new files with the dimensions, variables and storage of the files that they replace.
Usage: from pysweb.io.collection import RunFiles, NewFile; pysweb collection-rerun uses both
Dependencies: numpy, pandas, netCDF4; pysweb
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from pysweb.swb.formulation import (EXTRACTION_PROFILE, EXTRACTION_THRESHOLD_OPTIONS, FORMULATION_VERSION,
                                    SITE_PARAMETERS_VERSION, supply_timescale, validate_column_options)

KINDS = ("soil_moisture", "water_fluxes", "forcing", "soil_layers")
FORCING = ("precipitation", "requested_et", "ndvi")
FLUXES = ("actual_et", "actual_transpiration", "drainage", "overflow")
# States at the start of every day, the state after the last day, and the days with a solution.
STATES = ("rzsm", "rzsm_end", "valid_forcing")
# Soil properties of the solver, and the variables that hold them.
SOIL = {
    "porosity": "soil_porosity",
    "wilting_point": "soil_wilting_point",
    "available_water_capacity": "soil_available_water_capacity",
    "b_coefficient": "soil_b_coefficient",
    "conductivity_sat": "soil_conductivity_sat",
}
# Settings of the solver, and the attributes that hold them.
SETTINGS = {
    "root_beta": "sweb_root_beta",
    "max_root_depth": "sweb_max_root_depth_mm",
    "supply_tau_days": "sweb_tau_days",
    "diff_factor": "sweb_diffusivity_factor",
    "drainage_slope": "sweb_drainage_slope",
    "drainage_upper_limit": "sweb_drainage_upper_limit",
    "dry_reference_factor": "sweb_dry_reference_factor",
    "wet_reference_factor": "sweb_wet_reference_factor",
}
# Adjustments of a site calibration. A file without them holds the column as mapped.
ADJUSTMENTS = {
    "porosity_factor": ("sweb_porosity_factor", 1.),
    "extraction_threshold_factor": ("sweb_extraction_threshold_factor", 1.),
    "diffusivity_scale": ("sweb_diffusivity_scale", "fixed"),
}
# Attributes in which a file and this package have to agree.
SHARED = {"sweb_formulation_version": FORMULATION_VERSION, "sweb_extraction_threshold_profile": EXTRACTION_PROFILE}
# Attributes that tell where the settings come from. Any other sweb_* attribute is a setting that this module does
# not know, and a run that leaves it out would be another run.
ORIGINS = ("sweb_code_sha256", "sweb_extraction_threshold", "sweb_effective_rainfall_method",
           "sweb_reference_artifact_id", "sweb_aridity_index", "sweb_site_calibration_id",
           "sweb_site_calibration_period", "sweb_site_calibration_targets", "sweb_site_calibration_version")
# Files whose site calibration holds six values name the version of its record; other files state no version.
SIX_VALUES = "sweb_site_calibration_version"
# Rain enters the balance as it is; under another rule the rain of the balance is no variable of the files.
DAILY_RAIN = "none: equal to the daily precipitation"
# Days that are read at a time when a new file is checked.
READ_BACK = 256


@dataclass(frozen=True)
class Scale:
    """How a variable stores its values: whole numbers of 1/steps of the unit, and one number for no value."""

    steps: float
    fill: int
    dtype: str

    @classmethod
    def of(cls, variable):
        kind = np.dtype(variable.dtype)
        step = float(getattr(variable, "scale_factor", 1.))
        steps = float(np.rint(1. / step)) if step > 0 else 0.
        if (kind.kind not in "iu" or not hasattr(variable, "_FillValue") or steps < 1
                or abs(steps * step - 1.) > 1e-9 or float(getattr(variable, "add_offset", 0.)) != 0.):
            raise ValueError(f"{variable.name} is not stored as whole numbers with a scale factor and a fill value")
        return cls(steps, int(variable.getncattr("_FillValue")), kind.str)

    def decode(self, whole):
        """Values in their unit; no value is NaN."""
        whole = np.asarray(whole)
        return np.where(whole == self.fill, np.nan, whole / self.steps)

    def encode(self, values):
        """The nearest whole numbers; NaN is the fill value. A value outside the range of the type is refused."""
        whole = np.rint(np.asarray(values, dtype=float) * self.steps)
        missing = np.isnan(whole)
        whole[missing] = self.fill
        limits = np.iinfo(self.dtype)
        if np.any(((whole < limits.min) | (whole > limits.max) | (whole == self.fill)) & ~missing):
            raise ValueError(f"a value lies outside the range that {np.dtype(self.dtype).name} can store")
        return whole.astype(self.dtype)


def attributes(item):
    """The attributes of a file or a variable, in their order."""
    return {name: item.getncattr(name) for name in item.ncattrs()}


def _days(dataset, path):
    """The days of a file: every day once, without a gap."""
    time = dataset["time"]
    stamps = netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "standard"),
                              only_use_cftime_datetimes=False, only_use_python_datetimes=True)
    days = pd.DatetimeIndex(np.atleast_1d(stamps))
    if not len(days) or not days.equals(pd.date_range(days[0].normalize(), periods=len(days))):
        raise ValueError(f"{path.name} does not hold every day of its period once")
    return days


class RunFiles:
    """The 4 files of one run, opened for reading and checked against each other and against this package.

    `settings` holds what the solver needs beside the soil, `days` the days of the balance from the start of the
    run to the last day of the output, `written` the part of these days that the output holds, `soil` the mapped
    properties (layer, y, x) and `layer_bottoms` the depths of the layers in mm.
    """

    def __init__(self, *, soil_moisture, water_fluxes, forcing, soil_layers):
        self.paths = dict(zip(KINDS, (Path(p) for p in (soil_moisture, water_fluxes, forcing, soil_layers))))
        self.data = {}
        try:
            for kind, path in self.paths.items():
                try:
                    self.data[kind] = netCDF4.Dataset(path)
                except OSError as error:
                    raise ValueError(f"{path} cannot be read as a NetCDF file: {error}") from error
                self.data[kind].set_auto_maskandscale(False)
            self._read()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def close(self):
        while self.data:
            self.data.popitem()[1].close()

    def _read(self):
        daily, layered = ("time", "y", "x"), ("layer", "y", "x")
        wanted = dict(
            soil_moisture=dict(rzsm=("time", "layer", "y", "x"), rzsm_end=layered, valid_forcing=daily, layer_bottom=("layer",)),
            water_fluxes=dict.fromkeys(FLUXES, daily), forcing=dict.fromkeys(FORCING, daily),
            soil_layers=dict(dict.fromkeys(SOIL.values(), layered), layer_bottom=("layer",)))
        for kind, fields in wanted.items():
            fields.update({axis: (axis,) for axis in (("y", "x") if kind == "soil_layers" else ("time", "y", "x"))})
            stored = self.data[kind].variables
            missing = [name for name, dims in fields.items() if name not in stored or stored[name].dimensions != dims]
            if missing:
                raise ValueError(f"{self.paths[kind].name} does not hold {', '.join(missing)} as a {kind} file does")
        self.header = attributes(self.data["soil_moisture"])
        self._agree()
        self.site, self.mode = str(self.header["site"]), str(self.header.get("mode", "default"))
        self.variant = self.header.get("variant")
        self.settings, self.threshold_base = read_settings(self.header, self.paths["soil_moisture"].name)
        self.scales = {name: Scale.of(self.data[kind][name])
                       for kind, wanted in (("soil_moisture", STATES), ("water_fluxes", FLUXES), ("forcing", FORCING))
                       for name in wanted}
        self.layer_bottoms = np.asarray(self.data["soil_layers"]["layer_bottom"][:], dtype=float)
        self.soil = {}
        for name, stored in SOIL.items():
            variable = self.data["soil_layers"][stored]
            values = np.asarray(variable[:], dtype=float)
            fill = getattr(variable, "_FillValue", np.nan)
            self.soil[name] = np.where(values == fill, np.nan, values)
        self.shape = self.soil["porosity"].shape[1:]
        self._calendar()

    def _agree(self):
        """One site, one grid, one run."""
        reference, name = self.data["soil_moisture"], self.paths["soil_moisture"].name
        for kind in KINDS[1:]:
            other, path = self.data[kind], self.paths[kind]
            if not self.header.get("site") or getattr(other, "site", None) != self.header["site"]:
                raise ValueError(f"{path.name} and {name} belong to different sites")
            if (getattr(other, "grid_crs", None) != self.header.get("grid_crs")
                    or not all(np.array_equal(other[axis][:], reference[axis][:]) for axis in ("y", "x"))):
                raise ValueError(f"{path.name} and {name} lie on different grids")
        if not np.array_equal(self.data["soil_layers"]["layer_bottom"][:], reference["layer_bottom"][:]):
            raise ValueError(f"{self.paths['soil_layers'].name} and {name} have different layers")
        fluxes = attributes(self.data["water_fluxes"])
        for key in sorted({*self.header, *fluxes}):
            if key.startswith("sweb_") or key in ("mode", "variant", "run_start"):
                if str(self.header.get(key)) != str(fluxes.get(key)):
                    raise ValueError(f"{self.paths['water_fluxes'].name} and {name} come from different runs: {key} differs")

    def _calendar(self):
        """The balance starts on the first day of the run and ends with the last day of the output."""
        output, forcing = (_days(self.data[kind], self.paths[kind]) for kind in ("soil_moisture", "forcing"))
        if not output.equals(_days(self.data["water_fluxes"], self.paths["water_fluxes"])):
            raise ValueError("The soil moisture and the water fluxes hold different days")
        start = pd.Timestamp(str(self.header.get("run_start")))
        if pd.isna(start) or forcing[0] != start:
            raise ValueError(f"{self.paths['forcing'].name} starts on {forcing[0].date()} and the run on "
                             f"{self.header.get('run_start')}: the balance needs its forcing from the first day")
        if output[0] < start or output[-1] > forcing[-1]:
            raise ValueError(f"{self.paths['forcing'].name} does not cover the days of the output")
        self.days = forcing[:(output[-1] - start).days + 1]
        self.written = slice((output[0] - start).days, len(self.days))

    def tiles(self):
        """Parts of the grid that the files store together, as slices of rows and columns."""
        blocks = self.data["soil_moisture"]["rzsm"].chunking()
        rows, columns = self.shape
        height, width = (rows, columns) if isinstance(blocks, str) else blocks[-2:]
        return [(slice(row, min(row + height, rows)), slice(column, min(column + width, columns)))
                for row in range(0, rows, height) for column in range(0, columns, width)]

    def forcing(self, rows, columns):
        """The stored forcing of a part of the grid on the days of the balance (time, y, x)."""
        return {name: self.data["forcing"][name][:len(self.days), rows, columns] for name in FORCING}

    def output(self, rows, columns, days):
        """The stored output of a part of the grid on some days of the output, given as a slice from its first day.

        The state after the last day comes with the last day.
        """
        names = dict.fromkeys(("rzsm", "valid_forcing"), "soil_moisture") | dict.fromkeys(FLUXES, "water_fluxes")
        output = {name: self.data[kind][name][days, ..., rows, columns] for name, kind in names.items()}
        if days.stop == self.written.stop - self.written.start:
            output["rzsm_end"] = self.data["soil_moisture"]["rzsm_end"][:, rows, columns]
        return output


def read_settings(header, name="The file"):
    """Settings of the solver in the header of an output file, and the base of its extraction thresholds.

    The header has to state every setting. A formulation that this package does not hold, a rule of rain other
    than the daily rain, and a setting that this module does not know are refused.
    """
    missing = [key for key in (*SETTINGS.values(), *SHARED) if key not in header]
    if missing:
        raise ValueError(f"{name} does not state {', '.join(missing)}")
    known = {*SETTINGS.values(), *(key for key, _ in ADJUSTMENTS.values()), *SHARED, *ORIGINS}
    unknown = sorted(key for key in header if key.startswith("sweb_") and key not in known)
    if unknown:
        raise ValueError(f"{name} states settings that this version of PySWEB does not know: {', '.join(unknown)}")
    for key, expected in SHARED.items():
        if header[key] != expected:
            raise ValueError(f"{name} was computed with {header[key]} ({key}); this version of PySWEB holds {expected}")
    if not str(header.get("sweb_effective_rainfall_method", "")).endswith(DAILY_RAIN):
        raise ValueError(f"{name} does not state that its balance takes the daily precipitation as it is")
    base = header.get("sweb_extraction_threshold", EXTRACTION_THRESHOLD_OPTIONS[0])
    if base not in EXTRACTION_THRESHOLD_OPTIONS:
        raise ValueError(f"{name} states an unknown base of the extraction threshold: {base}")
    settings = {key: float(header[stored]) for key, stored in SETTINGS.items()}
    settings.update({key: type(neutral)(header.get(stored, neutral)) for key, (stored, neutral) in ADJUSTMENTS.items()})
    if not all(np.isfinite(value) for value in settings.values() if isinstance(value, float)):
        raise ValueError(f"{name} states a setting that is no finite number")
    try:
        supply_timescale(settings["supply_tau_days"])
    except ValueError:
        raise ValueError(f"{name} states a supply timescale that is no whole number of days of 1 or more "
                         f"({SETTINGS['supply_tau_days']} = {settings['supply_tau_days']:g})") from None
    if SIX_VALUES in header and (header[SIX_VALUES] != SITE_PARAMETERS_VERSION or settings["diffusivity_scale"] != "fixed"
                                 or "sweb_site_calibration_id" not in header):
        raise ValueError(f"{name} names a site calibration of six values ({SIX_VALUES} = {header[SIX_VALUES]}) that does not "
                         f"go with the rest of its header: this version of PySWEB knows {SITE_PARAMETERS_VERSION}, with the "
                         "fixed diffusivity scale and the identity of the record")
    validate_column_options(*(settings[key] for key in ADJUSTMENTS))
    if base == "wilting-point" and settings["dry_reference_factor"] != 1.:
        raise ValueError(f"{name} starts from the wilting point and still states a dry factor")
    return settings, base


class NewFile:
    """A new file with the dimensions, variables and storage of `template`, and with a header of its own.

    Every variable is copied except those named in `fresh`, whose stored numbers `write` receives for one part of
    the grid after the other. The file carries the ending `.part` until `publish`; `verify` reads it again first and
    compares every variable with what was written.
    """

    def __init__(self, template, path, header, fresh):
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.fresh, self.digests, self.copied = tuple(fresh), {}, {}
        self.data = netCDF4.Dataset(self.part, "w", format="NETCDF4")
        try:
            self.data.setncatts(header)
            for name, dimension in template.dimensions.items():
                self.data.createDimension(name, None if dimension.isunlimited() else len(dimension))
            for name, old in template.variables.items():
                described = attributes(old)
                blocks, filters = old.chunking(), old.filters() or {}
                stored = {} if isinstance(blocks, str) else dict(
                    chunksizes=blocks, zlib=bool(filters.get("zlib")), complevel=filters.get("complevel") or 4,
                    shuffle=bool(filters.get("shuffle")), fletcher32=bool(filters.get("fletcher32")))
                new = self.data.createVariable(name, old.dtype, old.dimensions,
                                               fill_value=described.pop("_FillValue", None), **stored)
                # A new variable scales what it is given, whatever the file was told before.
                new.set_auto_maskandscale(False)
                new.setncatts(described)
                if name not in fresh:
                    self.copied[name] = old[...]
                    new[...] = self.copied[name]
        except BaseException:
            self.abandon()
            raise

    def write(self, rows, columns, values):
        """Write the stored numbers of one part of the grid; `values` holds them by the name of the variable."""
        for name in self.fresh:
            whole = np.ascontiguousarray(values[name])
            self.data[name][..., rows, columns] = whole
            self.digests[name, rows.start, rows.stop, columns.start, columns.stop] = hashlib.blake2b(whole).digest()

    def verify(self):
        """Close the file, read it again and compare every variable with what was written."""
        self.data.close()
        with netCDF4.Dataset(self.part) as data:
            data.set_auto_maskandscale(False)
            for name, written in self.copied.items():
                stored = data[name][...]
                if not np.array_equal(stored, written, equal_nan=np.asarray(written).dtype.kind == "f"):
                    raise OSError(f"{self.part} does not hold what was written into {name}")
            for (name, top, bottom, left, right), digest in self.digests.items():
                stored = hashlib.blake2b()
                for start in range(0, len(data[name]), READ_BACK):
                    stored.update(np.ascontiguousarray(data[name][start:start + READ_BACK, ..., top:bottom, left:right]))
                if stored.digest() != digest:
                    raise OSError(f"{self.part} does not hold what was written into {name}")

    def publish(self):
        os.replace(self.part, self.path)

    def abandon(self):
        """Close and remove an unfinished file."""
        try:
            if self.data.isopen():
                self.data.close()
        finally:
            self.part.unlink(missing_ok=True)
