#!/usr/bin/env python3
"""
Script: 06_time_series_at_a_point.py
Objective: Tutorial 6: write the daily series of a run at the place of a station or a probe as a table, for one point and for several named points, and plan a run at a point for a real place.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Synthetic daily rain and evapotranspiration and 2 synthetic soils, written by tutorial_data.py; the template pipeline/global/point.toml.
Outputs: In the output folder: 06_point/ (inputs, prepared inputs, results, the table of the probes and the plan of a run at a point), 06_probe.csv with its manifest, 06_probes/ (one table per named probe) and 06_time_series_at_a_point.png.
Usage: python tutorials/06_time_series_at_a_point.py [--output-dir DIR] [--workers N] [--quick]
Dependencies: pysweb; matplotlib for the figure (python -m pip install ".[plot]" in a clone of the repository).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import tutorial_data
import tutorial_figures

from pysweb import cli
from pysweb.point_series import write_point_series
from pysweb.workflow import load_config, run_config

TEMPLATE = Path(__file__).resolve().parents[1] / "pipeline" / "global" / "point.toml"
# Two probes in a field with 2 soils: loam in the west, sandy loam in the east.
PROBES = {"west_probe": (149.807, -30.268), "east_probe": (149.812, -30.271)}
SOILS = {"west_probe": "loam", "east_probe": "sandy loam"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    parser.add_argument("--quick", action="store_true", help="two months in place of a year, for the tests")
    args = parser.parse_args()
    start, end = tutorial_data.period(args.quick)
    folder = args.output_dir / "06_point"

    # Step 1: a run over the field. The western half is a loam, the eastern half a sandy loam.
    tutorial_data.write_forcing(folder / "inputs", start, end)
    soil = tutorial_data.write_soil_netcdf(folder / "soil.nc", tutorial_data.LOAM, east=tutorial_data.SANDY_LOAM)
    output = tutorial_data.run_case(folder, "field", start, end, soil={"soil_file": str(soil)}, workers=args.workers)

    # Step 2: the daily series at one probe. The table holds the values of the
    # square of the grid that holds the probe; nothing is interpolated.
    probe = args.output_dir / "06_probe.csv"
    write_point_series(output, PROBES["west_probe"], probe)
    table = pd.read_csv(probe, parse_dates=["date"])
    square = json.loads(Path(str(probe) + ".manifest.json").read_text(encoding="utf-8"))["square"]
    print(f"Table: {probe.name}, {len(table)} days and {len(table.columns) - 1} variables")
    print(f"Square: row {square['row']}, column {square['column']}, centre "
          f"{square['centre_longitude']:.3f} E {square['centre_latitude']:.3f} N, "
          f"{square['distance_of_the_point_from_the_centre_m']:.0f} m from the probe")

    # Step 3: several probes, named in a table. The command writes one table per probe.
    points = folder / "probes.csv"
    points.write_text("name,longitude,latitude\n" + "".join(
        f"{name},{longitude},{latitude}\n" for name, (longitude, latitude) in PROBES.items()), encoding="utf-8")
    assert cli.main(["point", "--input", str(output), "--points", str(points),
                     "--output-dir", str(args.output_dir / "06_probes")]) == 0
    tables = {name: pd.read_csv(args.output_dir / "06_probes" / f"{name}.csv", parse_dates=["date"]).set_index("date")
              for name in PROBES}
    print("Probe        Soil         Realised ET (mm)  Mean 5-15 cm (m3 m-3)  Driest 5-15 cm (m3 m-3)")
    for name, series in tables.items():
        print(f"{name:12s} {SOILS[name]:12s} {series['actual_et'].sum():16.1f} "
              f"{series['rzsm_layer_2'].mean():22.3f} {series['rzsm_layer_2'].min():24.3f}")
    # The 2 probes lie on different soils, and the first table is that of the western probe.
    assert tables["west_probe"]["rzsm_layer_2"].mean() > tables["east_probe"]["rzsm_layer_2"].mean()
    assert table["rzsm_layer_2"].equals(tables["west_probe"]["rzsm_layer_2"].reset_index(drop=True))

    # Step 4: a run at a point for a real place. The dry run reads the configuration,
    # checks every setting and returns the plan; it writes no file and contacts no server.
    longitude, latitude = 149.88, -30.26
    text, replaced = re.subn(r"(?m)^point = .*$", f"point = [{longitude}, {latitude}]    # Longitude and latitude of the probe.",
                             TEMPLATE.read_text(encoding="utf-8"))
    assert replaced == 1, "the template should hold one point"
    configuration = folder / "my_probe.toml"
    configuration.write_text(text, encoding="utf-8")
    settings = load_config(configuration)
    # The folder of the run may hold an earlier run of this configuration; the dry run leaves it as it is.
    run_directory = Path(settings["run"]["root"]) / settings["run"]["name"]
    existed = run_directory.exists()
    plan = run_config(settings, ["prepare", "ssebop", "preprocess", "run"], dry_run=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    size = plan["config"]["run"]["chip_size_m"]
    print(f"Configuration: {configuration.name}")
    print(f"Area of the run: {int(size / 30)} x {int(size / 30)} square of {size:g} m around the point")
    for product in plan["products"]:
        print(f"Product: {Path(product).name}")
    # The settings that the plan names: the rain product, the rain rule and the dry bound of the upper soil.
    chosen = plan["run_settings"]
    product = "GSMaP" if chosen["rain_product"].startswith("gsmap") else "ERA5-Land"
    print(f"Rain: {product}, all of it enters the soil" if chosen["effective_rainfall"] == "none"
          else f"Rain: {product}, reduced by the monthly rule of Smith (1992)")
    print(f"Dry bound: {chosen['dry_bound'].split('; record in')[0]}")
    assert Path(plan["run_directory"]) == run_directory and run_directory.exists() == existed, "a dry run writes nothing"

    if tutorial_figures.matplotlib_is_available():
        figure = tutorial_figures.draw_points(
            {f"{name.replace('_', ' ').capitalize()} ({SOILS[name]})": series for name, series in tables.items()},
            args.output_dir / "06_time_series_at_a_point.png", tutorial_data.LAYER_BOTTOMS_MM,
        )
        print(f"Figure: {figure}")


if __name__ == "__main__":
    main()
