#!/usr/bin/env python3
"""
Script: gsmap.py
Objective: Write daily precipitation of GSMaP (version 8, hourly rates adjusted to daily gauge analyses) from Earth Engine as a meteorology stack file that can take the place of the ERA5-Land precipitation file of a site.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-19
Last updated: 2026-12-19
Inputs: Geographic extent, first and last day, Earth Engine project, output folder.
Outputs: precipitation_daily_START_END.nc (variable precipitation, mm per day, on the native 0.1 degree cells that touch the extent) and a JSON record beside it.
Usage: python -m pysweb.met.gsmap --extent W S E N --start 2014-01-01 --end 2025-12-31 --output-dir DIR --gee-project PROJECT
Dependencies: numpy, pandas, xarray, rioxarray; earthengine-api for the download.
Notes: Earth Engine sums the hourly rates (mm per hour) and counts the valid hours of every UTC day, which is the day of the ERA5-Land daily aggregates. The daily total is the mean rate of the valid hours times 24, and a day with fewer than MINIMUM_HOURS valid hours is missing. The product covers 60 S to 60 N and starts in January 1998.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

COLLECTION = "JAXA/GPM_L3/GSMaP/v8/operational"
BAND = "hourlyPrecipRateGC"
# Name of the product in configurations and records.
PRODUCT = "gsmap-v8-gauge-adjusted"
# Native grid of the collection: 0.1 degree cells from 180 W and 90 N.
STEP = 0.1
ORIGIN = (-180.0, 90.0)
LATITUDE_LIMIT = 60.0
FIRST_DAY = "1998-01-01"
# A day needs this many valid hourly rates.
MINIMUM_HOURS = 20
MISSING = -9999.0


def native_window(extent):
    """Native cells that touch the extent: column and row of the first cell, counts, and the cell centres."""
    west, south, east, north = (float(value) for value in extent)
    if not (west < east and south < north):
        raise ValueError("extent must be west, south, east, north with positive size")
    if south < -LATITUDE_LIMIT or north > LATITUDE_LIMIT:
        raise ValueError("GSMaP covers 60 S to 60 N")
    if west < -180. or east > 180.:
        raise ValueError("extent must lie between 180 W and 180 E")
    # A small tolerance keeps an extent that ends on a cell edge from taking one more cell.
    column = int(np.floor((west - ORIGIN[0]) / STEP + 1e-9))
    row = int(np.floor((ORIGIN[1] - north) / STEP + 1e-9))
    columns = int(np.ceil((east - ORIGIN[0]) / STEP - 1e-9)) - column
    rows = int(np.ceil((ORIGIN[1] - south) / STEP - 1e-9)) - row
    longitudes = ORIGIN[0] + (column + np.arange(columns) + .5) * STEP
    latitudes = ORIGIN[1] - (row + np.arange(rows) + .5) * STEP
    return column, row, columns, rows, np.round(latitudes, 6), np.round(longitudes, 6)


def daily_from_counts(total, count, minimum_hours=MINIMUM_HOURS):
    """Daily precipitation (mm) from the sum of valid hourly rates and the number of valid hours."""
    total, count = np.asarray(total, float), np.asarray(count, float)
    valid = (count >= minimum_hours) & (total >= 0)
    return np.where(valid, total / np.maximum(count, 1.) * 24., np.nan)


def _month(start, days, window, attempts=4):
    """Sum of rates and count of valid hours for every UTC day of one month on the native cells."""
    import ee
    column, row, columns, rows = window
    empty = ee.Image.constant(0).rename(BAND).toFloat().updateMask(0)

    def day(offset):
        first = ee.Date(start).advance(offset, "day")
        hours = (ee.ImageCollection(COLLECTION).filterDate(first, first.advance(1, "day")).select(BAND)
                 .map(lambda image: image.toFloat().updateMask(image.gte(0))))
        # The empty image keeps the band present on a day without any hourly image.
        hours = hours.merge(ee.ImageCollection([empty]))
        return hours.sum().rename("p").addBands(hours.count().rename("n")).toFloat()

    stack = ee.ImageCollection(ee.List.sequence(0, days - 1).map(day)).toBands().unmask(MISSING)
    request = dict(expression=stack, fileFormat="NUMPY_NDARRAY",
                   grid=dict(dimensions=dict(width=columns, height=rows), crsCode="EPSG:4326",
                             affineTransform=dict(scaleX=STEP, shearX=0, translateX=ORIGIN[0] + column * STEP,
                                                  shearY=0, scaleY=-STEP, translateY=ORIGIN[1] - row * STEP)))
    for attempt in range(attempts):
        try:
            data = ee.data.computePixels(request)
            total = np.stack([data[f"{k}_p"] for k in range(days)]).astype(float)
            count = np.stack([data[f"{k}_n"] for k in range(days)]).astype(float)
            return total, np.where(count < 0, 0., count)
        except Exception:  # Earth Engine reports quota and transport faults as plain exceptions
            if attempt == attempts - 1:
                raise
            time.sleep(20 * (attempt + 1))


def write_stack(path, values, dates, latitudes, longitudes, attributes):
    """A meteorology stack file in the layout of the ERA5-Land precipitation file."""
    import rioxarray  # noqa: F401  (registers the rio accessor)
    import xarray as xr
    from rasterio.transform import from_origin
    from pysweb.io.provenance import atomic_netcdf
    field = xr.DataArray(np.asarray(values, "float32"), dims=("time", "lat", "lon"),
                         coords=dict(time=pd.DatetimeIndex(dates), lat=latitudes, lon=longitudes), name="precipitation",
                         attrs={"long_name": "Daily precipitation", "units": "mm day-1", **attributes})
    transform = from_origin(float(longitudes[0]) - STEP / 2, float(latitudes[0]) + STEP / 2, STEP, STEP)
    field = (field.rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs("EPSG:4326")
             .rio.write_transform(transform).rio.write_coordinate_system())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_netcdf(field.to_dataset(name="precipitation"), path)
    return path


def daily_precipitation(extent, start, end, output_dir, gee_project, *, workers=4, minimum_hours=MINIMUM_HOURS,
                        initialise=True):
    """Download and write the daily precipitation file of an extent; returns its path."""
    # Whole UTC days: a time of day in start or end is dropped.
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if first < pd.Timestamp(FIRST_DAY) or last < first:
        raise ValueError(f"GSMaP daily precipitation needs {FIRST_DAY} <= start <= end")
    column, row, columns, rows, latitudes, longitudes = native_window(extent)
    if initialise:
        import ee
        ee.Initialize(project=gee_project)
    dates = pd.date_range(first, last)
    months = pd.date_range(first.replace(day=1), last, freq="MS")
    spans = []
    for begin in months:
        begin_day = max(begin, first)
        stop = min(begin + pd.offsets.MonthBegin(1), last + pd.Timedelta(days=1))
        spans.append((begin_day.strftime("%Y-%m-%d"), (stop - begin_day).days))
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        parts = list(pool.map(lambda span: _month(span[0], span[1], (column, row, columns, rows)), spans))
    total = np.concatenate([part[0] for part in parts])
    count = np.concatenate([part[1] for part in parts])
    if total.shape != (len(dates), rows, columns):
        raise ValueError("Downloaded GSMaP block differs from the requested days and cells")
    daily = daily_from_counts(total, count, minimum_hours)
    path = Path(output_dir) / f"precipitation_daily_{first:%Y-%m-%d}_{last:%Y-%m-%d}.nc"
    attributes = dict(product=PRODUCT, source_collection=COLLECTION, source_band=BAND,
                      aggregation="UTC-day mean of the valid hourly rates times 24 hours",
                      minimum_valid_hours=int(minimum_hours))
    write_stack(path, daily, dates, latitudes, longitudes, attributes)
    record = dict(product=PRODUCT, collection=COLLECTION, band=BAND, extent=[float(v) for v in extent],
                  start=str(first.date()), end=str(last.date()), cells=[int(rows), int(columns)],
                  minimum_valid_hours=int(minimum_hours), missing_cell_days=int(np.isnan(daily).sum()),
                  days_with_missing_cells=int(np.isnan(daily).any(axis=(1, 2)).sum()),
                  cell_days_below_24_hours=int(((count < 24) & (count >= minimum_hours)).sum()),
                  mean_annual_total_mm=float(np.nanmean(daily) * 365.25))
    Path(str(path) + ".record.json").write_text(json.dumps(record, indent=1) + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Daily GSMaP gauge-adjusted precipitation for a site extent.")
    parser.add_argument("--extent", nargs=4, type=float, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gee-project", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    print(daily_precipitation(args.extent, args.start, args.end, args.output_dir, args.gee_project, workers=args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
