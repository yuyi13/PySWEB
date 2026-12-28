"""
Script: cli.py
Objective: Dispatch installed PySWEB commands to their package entry points.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-09-12
Last updated: 2026-12-29
Inputs: Command name and arguments for the selected workflow, demo or plot.
Outputs: Command help or products from the selected package entry point.
Usage: pysweb --help
Dependencies: Python standard library
"""

from __future__ import annotations

import argparse
import importlib
import sys

# Command: module, function, and the line shown by `pysweb --help`.
COMMANDS = {
    "demo": ("pysweb.demo", "main", "Run the soil water balance on synthetic data, offline"),
    "workflow": ("pysweb.workflow", "main", "Run the configured stages for one place from a TOML file"),
    "ssebop-prepare": ("pysweb.ssebop.cli_prepare", "main", "Download Landsat, weather, elevation and land cover"),
    "ssebop-run": ("pysweb.ssebop.cli_run", "main", "Estimate daily ET and its components"),
    "swb-preprocess": ("pysweb.swb.preprocess", "main", "Align rain, ET and soil properties on the model grid"),
    "swb-calibrate": ("pysweb.swb.calibrate", "main", "Fit the domain parameters to reference surface soil moisture"),
    "swb-run": ("pysweb.swb.run", "main", "Simulate the layered soil water balance"),
    "site": ("pysweb.site_workflow", "main", "Run the restartable stages of one station from a site plan"),
    "site-catalogue": ("pysweb.site_catalogue", "main", "Merge the Landsat scene catalogues of one station"),
    "point": ("pysweb.point_series", "main", "Write the daily series of an output at a point as a table"),
    "dry-bound": ("pysweb.aridity_bound", "main", "Write the dry bound of a place from its aridity index"),
    "collection-rerun": ("pysweb.collection_rerun", "main", "Repeat a released run from its files, or give it another dry bound"),
    "time-series": ("pysweb.visualisation.plot_time_series", "main", "Plot time series of ET and soil moisture"),
    "heatmap": ("pysweb.visualisation.plot_heatmap", "main", "Plot daily soil moisture by depth with the water fluxes"),
}


def _command_list():
    width = max(len(name) for name in COMMANDS)
    return "\n".join(f"  {name.ljust(width)}  {entry[2]}" for name, entry in COMMANDS.items())


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="pysweb",
        description="PySWEB: the Sydney Soil Water-Energy Balance model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="commands:\n" + _command_list() + "\n\nEach command explains its options with `pysweb <command> --help`.",
    )
    parser.add_argument("command", choices=COMMANDS, metavar="command")
    parser.add_argument("--version", action="store_true", help="print the version of the package")
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return
    if args[0] == "--version":
        from pysweb import __version__

        print(f"pysweb {__version__}")
        return
    command = parser.parse_args(args[:1]).command
    module_name, function = COMMANDS[command][:2]
    # The help of a command then reads `usage: pysweb <command> ...`.
    program = sys.argv[0]
    sys.argv[0] = f"pysweb {command}"
    try:
        result = getattr(importlib.import_module(module_name), function)(args[1:])
    finally:
        sys.argv[0] = program
    # Only an exit status is passed on; some entry points return their output path.
    return result if isinstance(result, int) and not isinstance(result, bool) else None


if __name__ == "__main__":
    raise SystemExit(main())
