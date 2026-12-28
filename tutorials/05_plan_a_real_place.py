#!/usr/bin/env python3
"""
Script: 05_plan_a_real_place.py
Objective: Tutorial 5: write the configuration of a run for a real place and check it with a dry run, which needs no account and downloads nothing.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: The configuration template pipeline/global/workflow.toml of the repository.
Outputs: In the output folder: 05_place/my_place.toml and 05_place/plan.json.
Usage: python tutorials/05_plan_a_real_place.py [--output-dir DIR] [--longitude X] [--latitude Y] [--quick]
Dependencies: pysweb
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pysweb.workflow import load_config, run_config

TEMPLATE = Path(__file__).resolve().parents[1] / "pipeline" / "global" / "workflow.toml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    # The default place is the Narrabri University Farm of The University of Sydney.
    parser.add_argument("--longitude", type=float, default=149.88, help="longitude of the centre, degrees east")
    parser.add_argument("--latitude", type=float, default=-30.26, help="latitude of the centre, degrees north")
    parser.add_argument("--workers", type=int, default=1, help="accepted for the tests; a dry run needs one process")
    parser.add_argument("--quick", action="store_true", help="accepted for the tests; a dry run is always quick")
    args = parser.parse_args()
    folder = args.output_dir / "05_place"
    folder.mkdir(parents=True, exist_ok=True)

    # Step 1: copy the template and set the place. The run covers a square of
    # 5.1 km around the centre.
    text = TEMPLATE.read_text(encoding="utf-8")
    text, replaced = re.subn(
        r"(?m)^center = .*$",
        f"center = [{args.longitude}, {args.latitude}]    # Longitude and latitude of the centre.",
        text,
    )
    assert replaced == 1, "the template should hold one centre"
    configuration = folder / "my_place.toml"
    configuration.write_text(text, encoding="utf-8")

    # Step 2: the dry run. It reads the configuration, checks every setting and
    # returns the plan; it writes no file and contacts no server.
    settings = load_config(configuration)
    # The folder of the run may hold an earlier run of this configuration; the dry run leaves it as it is.
    run_directory = Path(settings["run"]["root"]) / settings["run"]["name"]
    existed = run_directory.exists()
    plan = run_config(settings, ["prepare", "ssebop", "preprocess", "calibrate", "run"], dry_run=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    run = plan["config"]["run"]
    west, south, east, north = run["extent"]
    print(f"Configuration: {configuration}")
    print(f"Stages: {', '.join(plan['stages'])}")
    print(f"Period: {plan['analysis_window'][0]} to {plan['analysis_window'][1]}")
    print(f"Square: {run['chip_size_m'] / 1000:g} km, {int(run['chip_size_m'] / 30)} x {int(run['chip_size_m'] / 30)} squares of 30 m")
    print(f"Extent: {west:.4f} to {east:.4f} degrees east, {south:.4f} to {north:.4f} degrees north")
    print(f"Landsat missions: {', '.join(run['sensors'])}")
    print(f"Soil: {plan['config']['soil']['source']}")
    print(f"Initial state: {plan['initialization']['initial_state']}")
    print(f"Grid of the results: {plan['output_grid']}")
    for product in plan["products"]:
        print(f"Product: {Path(product).name}")
    # The settings that the plan names: the rain product, the rain rule and the dry bound of the upper soil.
    chosen = plan["run_settings"]
    rain = "GSMaP" if chosen["rain_product"].startswith("gsmap") else "ERA5-Land"
    print(f"Rain: {rain}, all of it enters the soil" if chosen["effective_rainfall"] == "none"
          else f"Rain: {rain}, reduced by the monthly rule of Smith (1992)")
    print(f"Dry bound: {chosen['dry_bound'].split('; record in')[0]}")
    assert Path(plan["run_directory"]) == run_directory and run_directory.exists() == existed, "a dry run writes nothing"


if __name__ == "__main__":
    main()
