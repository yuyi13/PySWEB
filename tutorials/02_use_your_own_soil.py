#!/usr/bin/env python3
"""
Script: 02_use_your_own_soil.py
Objective: Tutorial 2: give the model your own soil as a NetCDF, as GeoTIFFs or as a profile table, and compare two soils.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic daily rain and evapotranspiration, and two synthetic soils (a loam and a sandy loam), written by tutorial_data.py.
Outputs: In the output folder: 02_soil/ (inputs, the soil in 3 file forms, prepared inputs and results of 4 runs) and, with matplotlib, 02_use_your_own_soil.png.
Usage: python tutorials/02_use_your_own_soil.py [--output-dir DIR] [--workers N] [--quick]
Dependencies: pysweb; matplotlib for the figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tutorial_data
import tutorial_figures
import xarray as xr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    parser.add_argument("--quick", action="store_true", help="two months in place of a year, for the tests")
    args = parser.parse_args()
    start, end = tutorial_data.period(args.quick)
    folder = args.output_dir / "02_soil"
    tutorial_data.write_forcing(folder / "inputs", start, end)

    # Step 1: one soil in three file forms. Each holds the same 5 properties of
    # the same 5 layers.
    netcdf = tutorial_data.write_soil_netcdf(folder / "soil" / "loam.nc")
    geotiffs = tutorial_data.write_soil_geotiffs(folder / "soil" / "loam_geotiff")
    table = tutorial_data.write_soil_profile(folder / "soil" / "loam_profile.csv")

    # Step 2: run the model with each form. A NetCDF and a profile table state
    # their layers themselves; GeoTIFFs need the layer bottoms.
    forms = {
        "netcdf": dict(soil_file=str(netcdf)),
        "geotiff": dict(soil_input_dir=str(geotiffs), soil_layer_bottoms_mm=tutorial_data.LAYER_BOTTOMS_MM),
        "profile": dict(soil_file=str(table)),
    }
    outputs = {
        name: tutorial_data.run_case(folder, f"loam_{name}", start, end, soil=soil, workers=args.workers)
        for name, soil in forms.items()
    }

    # The 3 forms give the same soil moisture.
    with xr.open_dataset(outputs["netcdf"]) as reference:
        layers = [name for name in reference.data_vars if name.startswith("rzsm_layer_")]
        for name in ("geotiff", "profile"):
            with xr.open_dataset(outputs[name]) as other:
                difference = max(float(np.abs(other[layer] - reference[layer]).max()) for layer in layers)
            print(f"Largest difference in soil moisture, {name} against NetCDF: {difference:.1e} m3 m-3")
            assert difference < 1e-6

    # Step 3: another soil. A sandy loam holds less water than the loam.
    sandy = tutorial_data.write_soil_profile(folder / "soil" / "sandy_loam_profile.csv", tutorial_data.SANDY_LOAM)
    outputs["sandy_loam"] = tutorial_data.run_case(
        folder, "sandy_loam", start, end, soil=dict(soil_file=str(sandy)), workers=args.workers
    )

    frames = {name: tutorial_figures.daily_means(outputs[key]) for name, key in
              (("Loam", "profile"), ("Sandy loam", "sandy_loam"))}
    print(f"{'Soil':12s} {'Realised ET':>12s} {'Unmet':>8s} {'Drainage':>9s} {'Storage, last day':>18s}")
    for name, frame in frames.items():
        unmet = (frame["unmet_evaporation"] + frame["unmet_transpiration"]).sum()
        stored = tutorial_figures.storage(frame, tutorial_data.LAYER_BOTTOMS_MM).iloc[-1]
        print(f"{name:12s} {frame['actual_et'].sum():12.1f} {unmet:8.1f} {frame['drainage'].sum():9.1f} {stored:18.1f}")

    if tutorial_figures.matplotlib_is_available():
        figure = tutorial_figures.draw_two_soils(
            frames, args.output_dir / "02_use_your_own_soil.png", tutorial_data.LAYER_BOTTOMS_MM
        )
        print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
