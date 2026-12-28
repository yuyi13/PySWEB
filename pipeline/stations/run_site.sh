#!/usr/bin/env bash
# Script: run_site.sh
# Objective: Run the stages of one station on this machine, with one thread per process and without a scheduler.
# Author: Yi Yu (with assistance from Codex and Claude)
# Created: 2026-10-23
# Last updated: 2026-12-28
# Inputs: SWEB_PYTHON (optional interpreter), and the site plan and stage arguments of `pysweb site`.
# Outputs: Site products and stage receipts.
# Usage: bash pipeline/stations/run_site.sh --plan site.json --stages all
# Requirements: Bash, a POSIX host and a Python interpreter with the dependencies of PySWEB.
set -euo pipefail
SWEB_REPOSITORY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
# The package of this checkout runs, whether or not PySWEB is installed and
# wherever the launcher is started: -P keeps the current folder, which may hold
# another copy of the package, off the search path.
export PYTHONPATH="${SWEB_REPOSITORY}${PYTHONPATH:+:${PYTHONPATH}}"
SWEB_PYTHON="${SWEB_PYTHON:-python3}"
# An interpreter older than Python 3.12 does not run PySWEB, and one older than 3.11 does not know -P and would
# answer with its usage text. Name the reason instead.
if ! "$SWEB_PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
  echo "PySWEB needs Python 3.12 or later; ${SWEB_PYTHON} is older or is not found. Set SWEB_PYTHON to such an interpreter." >&2
  exit 2
fi
exec "$SWEB_PYTHON" -P -m pysweb site "$@"
