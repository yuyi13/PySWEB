#!/usr/bin/env python3
"""
Script: 01_run_the_model.py
Objective: Tutorial 1: run the soil water balance of SWEB for one synthetic year and read its water budget.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic daily rain and evapotranspiration and a synthetic five-layer soil, written by tutorial_data.py.
Outputs: In the output folder: 01_inputs/, 01_prepared/, 01_results/SWEB_RZSM_<start>_<end>.nc and, with matplotlib, 01_run_the_model.png.
Usage: python tutorials/01_run_the_model.py [--output-dir DIR] [--workers N] [--quick]
Dependencies: pysweb; matplotlib for the figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tutorial_data
import tutorial_figures

import pysweb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    parser.add_argument("--quick", action="store_true", help="two months in place of a year, for the tests")
    args = parser.parse_args()
    start, end = ("2024-01-01", "2024-02-29") if args.quick else ("2024-01-01", "2024-12-31")
    tag = f"{start.replace('-', '')}_{end.replace('-', '')}"
    inputs, prepared, results = (args.output_dir / name for name in ("01_inputs", "01_prepared", "01_results"))

    # Step 1: the inputs. Daily rain, the ET that the surface requests and its
    # transpiration share, in mm per day, and the hydraulic properties of 5 layers.
    tutorial_data.write_forcing(inputs, start, end)
    tutorial_data.write_soil_netcdf(inputs / "soil.nc")

    # Step 2: prepare. Rain, ET and soil are put on one grid and one calendar.
    pysweb.swb.preprocess(
        start_date=start,
        end_date=end,
        extent=tutorial_data.EXTENT,
        sm_res=tutorial_data.RESOLUTION,
        rain_file=str(inputs / "rain.nc"),
        rain_var="precipitation",
        et_file=str(inputs / "et.nc"),
        et_var="ET",
        transpiration_var="E_t",
        soil_source="custom",
        soil_file=str(inputs / "soil.nc"),
        skip_reference_ssm=True,
        output_dir=str(prepared),
        workers=args.workers,
    )

    # Step 3: run. Every column starts at field capacity and takes one step per day.
    output = pysweb.swb.run(
        precip=str(prepared / f"rain_daily_{tag}.nc"),
        effective_precip=str(prepared / f"effective_precip_daily_{tag}.nc"),
        et=str(prepared / f"et_daily_{tag}.nc"),
        transpiration=str(prepared / f"transpiration_daily_{tag}.nc"),
        soil_dir=str(prepared),
        output_dir=str(results),
        start_date=start,
        end_date=end,
        workers=args.workers,
    )

    # Step 4: read the water budget, as means over the grid in mm.
    daily = tutorial_figures.daily_means(Path(output))
    requested = daily["requested_evaporation"] + daily["requested_transpiration"]
    unmet = daily["unmet_evaporation"] + daily["unmet_transpiration"]
    budget = {
        "Rain": daily["precipitation"].sum(),
        "Rain entering the soil": daily["infiltration"].sum(),
        "Requested ET": requested.sum(),
        "Realised ET": daily["actual_et"].sum(),
        "Unmet demand": unmet.sum(),
        "Drainage below 1 m": daily["drainage"].sum(),
        "Overflow of a full column": daily["overflow"].sum(),
        "Change of storage": daily["storage_change"].sum(),
    }
    print(f"Output: {output}")
    print(f"Days: {len(daily)}; layers: {len(tutorial_data.LAYER_BOTTOMS_MM)}")
    for name, value in budget.items():
        print(f"{name:26s} {value:8.1f} mm")
    closure = (
        budget["Rain entering the soil"] - budget["Realised ET"] - budget["Drainage below 1 m"]
        - budget["Overflow of a full column"] - budget["Change of storage"]
    )
    print(f"{'Budget closure':26s} {closure:8.1e} mm")
    print(f"Largest daily residual:    {float(daily['balance_residual'].abs().max()):8.1e} mm")
    # The requested ET splits into the ET that the soil supplies (realised ET) and the unmet demand.
    assert abs(budget["Requested ET"] - budget["Realised ET"] - budget["Unmet demand"]) < 1e-2
    assert abs(closure) < 1e-2

    if tutorial_figures.matplotlib_is_available():
        figure = tutorial_figures.draw_water_balance(
            Path(output), args.output_dir / "01_run_the_model.png", tutorial_data.LAYER_BOTTOMS_MM
        )
        print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
