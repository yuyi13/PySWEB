"""
Script: __main__.py
Objective: Run the PySWEB command line as `python -m pysweb`, for an interpreter that has the package on its path without the installed command.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Command name and arguments, as for the `pysweb` command.
Outputs: Command help or products from the selected package entry point.
Usage: python -m pysweb --help
Dependencies: Python standard library
"""

from pysweb.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
