#!/usr/bin/env python3
"""
Script: __init__.py
Objective: Expose the top-level pysweb package namespaces lazily, and the version of the package.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-28
Inputs: Package attribute access and submodule imports.
Outputs: Lazy access to pysweb subpackages; pysweb.__version__.
Usage: import pysweb
Dependencies: Python standard library
"""

from importlib import import_module

__all__ = ["dem", "io", "met", "ssebop", "soil", "swb", "visualisation"]

_SUBMODULES = {name: f"pysweb.{name}" for name in __all__}


def _installed_version():
    # The version is stated once, in pyproject.toml, and read from the installed
    # package. No module of the package holds it, so that a new version number
    # alone leaves the source identity unchanged that the receipts of a run record.
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pysweb")
    except PackageNotFoundError:
        return "0+source"


def __getattr__(name):
    if name in _SUBMODULES:
        module = import_module(_SUBMODULES[name])
        globals()[name] = module
        return module
    if name == "__version__":
        value = _installed_version()
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pysweb' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + __all__ + ["__version__"])
