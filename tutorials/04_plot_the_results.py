#!/usr/bin/env python3
"""
Script: 04_plot_the_results.py
Objective: Tutorial 4: draw the output of a run with the two plotting commands of the package, and export the plotted values.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic daily rain and evapotranspiration and a synthetic soil, written by tutorial_data.py.
Outputs: In the output folder: 04_plots/ (inputs, prepared inputs and results), 04_heatmap.png, 04_heatmap.csv, 04_time_series.png and 04_time_series.csv.
Usage: python tutorials/04_plot_the_results.py [--output-dir DIR] [--workers N] [--quick]
Dependencies: pysweb with matplotlib (python -m pip install ".[plot]" in a clone of the repository).
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import pandas as pd
import tutorial_data
import tutorial_figures

from pysweb import cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    parser.add_argument("--quick", action="store_true", help="two months in place of a year, for the tests")
    args = parser.parse_args()
    start, end = tutorial_data.period(args.quick)
    folder = args.output_dir / "04_plots"

    # The run of tutorial 1.
    tutorial_data.write_forcing(folder / "inputs", start, end)
    soil = dict(soil_file=str(tutorial_data.write_soil_netcdf(folder / "inputs" / "soil.nc")))
    output = tutorial_data.run_case(folder, "run", start, end, soil=soil, workers=args.workers)
    if not tutorial_figures.matplotlib_is_available():
        print('The plots need matplotlib: python -m pip install ".[plot]" in a clone of the repository')
        return

    # Step 1: the heatmap. Each call below is the command line
    #   pysweb heatmap --sweb-path <output> --domain-mean --output <figure> --csv-out <table>
    heatmap, heatmap_table = args.output_dir / "04_heatmap.png", args.output_dir / "04_heatmap.csv"
    cli.main(
        [
            "heatmap",
            "--sweb-path", str(output),
            "--domain-mean",
            "--title", "Synthetic year",
            "--output", str(heatmap),
            "--csv-out", str(heatmap_table),
        ]
    )

    # Step 2: time series of chosen variables, here the surface layer, the
    # deepest layer and the realised ET.
    series, series_table = args.output_dir / "04_time_series.png", args.output_dir / "04_time_series.csv"
    cli.main(
        [
            "time-series",
            "--sweb-path", str(output),
            "--sweb-vars", "rzsm_layer_1", "rzsm_layer_5",
            "--title", "Synthetic year",
            "--output", str(series),
            "--csv-out", str(series_table),
        ]
    )

    # Step 3: the tables hold the plotted values, one row per day.
    for table in (heatmap_table, series_table):
        values = pd.read_csv(table)
        print(f"{table.name}: {len(values)} rows; columns:")
        print(textwrap.fill(", ".join(values.columns), width=88, initial_indent="  ", subsequent_indent="  "))
    assert heatmap.exists() and series.exists()


if __name__ == "__main__":
    main()
