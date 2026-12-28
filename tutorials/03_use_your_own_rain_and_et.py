#!/usr/bin/env python3
"""
Script: 03_use_your_own_rain_and_et.py
Objective: Tutorial 3: give the model your own daily rain and evapotranspiration, and choose how much of the rain enters the soil.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic daily rain and evapotranspiration and a synthetic soil, written by tutorial_data.py.
Outputs: In the output folder: 03_forcing/ (inputs, prepared inputs and results of 2 runs) and, with matplotlib, 03_use_your_own_rain_and_et.png.
Usage: python tutorials/03_use_your_own_rain_and_et.py [--output-dir DIR] [--workers N] [--quick]
Dependencies: pysweb; matplotlib for the figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tutorial_data
import tutorial_figures
import xarray as xr

import pysweb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    parser.add_argument("--quick", action="store_true", help="two months in place of a year, for the tests")
    args = parser.parse_args()
    start, end = tutorial_data.period(args.quick)
    folder = args.output_dir / "03_forcing"

    # Step 1: the files. Rain is one NetCDF with a daily variable in mm per day;
    # ET is one NetCDF with the requested ET and its transpiration share.
    tutorial_data.write_forcing(folder / "inputs", start, end)
    soil = dict(soil_file=str(tutorial_data.write_soil_netcdf(folder / "inputs" / "soil.nc")))
    for name in ("rain.nc", "et.nc"):
        with xr.open_dataset(folder / "inputs" / name) as dataset:
            variables = {
                variable: dataset[variable].attrs.get("units") for variable in dataset.data_vars
                if variable != "spatial_ref"
            }
            print(f"{name}: {variables}, {dataset.sizes['time']} days, grid {dataset.sizes['lat']} x {dataset.sizes['lon']}")

    # Step 2: rain has to cover whole calendar months, because the reduction of
    # the rain is calculated from monthly totals. A file that starts on
    # 10 January is refused.
    tutorial_data.write_forcing(folder / "partial_month", "2024-01-10", "2024-02-29")
    try:
        pysweb.swb.preprocess(
            start_date="2024-01-10",
            end_date="2024-02-29",
            extent=tutorial_data.EXTENT,
            sm_res=tutorial_data.RESOLUTION,
            rain_file=str(folder / "partial_month" / "rain.nc"),
            rain_var="precipitation",
            et_file=str(folder / "partial_month" / "et.nc"),
            et_var="ET",
            transpiration_var="E_t",
            soil_source="custom",
            skip_reference_ssm=True,
            output_dir=str(folder / "partial_month_prepared"),
            **soil,
        )
    except ValueError as error:
        print(f"Refused, as expected: {str(error)[:76]} ...")
    else:
        raise AssertionError("A rain file that starts within a month should be refused.")

    # Step 3: how much of the rain enters the soil. `smith1992` (the default)
    # reduces the rain of wet months; `none` lets all of it enter.
    outputs = {
        option: tutorial_data.run_case(
            folder, f"rain_{option}", start, end, soil=soil, effective_rainfall=option, workers=args.workers
        )
        for option in ("smith1992", "none")
    }
    frames = {option: tutorial_figures.daily_means(output) for option, output in outputs.items()}
    print(f"{'Option':10s} {'Rain':>7s} {'Enters':>7s} {'Realised ET':>12s} {'Unmet':>7s} {'Drainage':>9s}")
    for option, frame in frames.items():
        unmet = (frame["unmet_evaporation"] + frame["unmet_transpiration"]).sum()
        print(
            f"{option:10s} {frame['precipitation'].sum():7.1f} {frame['infiltration'].sum():7.1f} "
            f"{frame['actual_et'].sum():12.1f} {unmet:7.1f} {frame['drainage'].sum():9.1f}"
        )
    assert frames["none"]["infiltration"].sum() > frames["smith1992"]["infiltration"].sum()

    if tutorial_figures.matplotlib_is_available():
        figure = tutorial_figures.draw_rain_options(
            frames, args.output_dir / "03_use_your_own_rain_and_et.png", tutorial_data.LAYER_BOTTOMS_MM
        )
        print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
