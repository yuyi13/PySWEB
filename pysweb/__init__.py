#!/usr/bin/env python3
"""
Script: __init__.py
Objective: Expose the top-level pysweb package namespaces lazily, and the version of the package.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-29
Inputs: Package attribute access and submodule imports.
Outputs: Lazy access to pysweb subpackages; pysweb.__version__.
Usage: import pysweb
Dependencies: Python standard library
"""

from importlib import import_module

__all__ = ["dem", "io", "met", "ssebop", "soil", "swb", "visualisation"]

# Reached as attributes after `import pysweb`: the namespaces above, and the
# modules whose entry points the guides name (`pysweb.demo.run_demo()`).
_SUBMODULES = {
    name: f"pysweb.{name}" for name in (*__all__, "demo", "workflow", "site_workflow", "point_series", "gssm_bound",
                                        "aridity_bound", "collection_rerun")
}


def _version():
    # The version is stated once, in pyproject.toml. A source tree, be it a clone
    # or a frozen copy, reads the number from that file beside the package, so that
    # it belongs to the code that runs, whatever else is installed. An installed
    # package has no such file and reads the record of its installation. No module
    # of the package holds the number, so that a new version alone leaves unchanged
    # the source identity that the receipts of a run record.
    from pathlib import Path

    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if project_file.is_file():
        import tomllib

        try:
            project = tomllib.loads(project_file.read_text(encoding="utf-8")).get("project", {})
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            project = {}
        # A file that is no project file of this package, in whatever way, is left alone.
        if isinstance(project, dict) and project.get("name") == "pysweb" and project.get("version"):
            return str(project["version"])
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pysweb")
    except PackageNotFoundError:
        return "0+unknown"


def __getattr__(name):
    if name in _SUBMODULES:
        module = import_module(_SUBMODULES[name])
        globals()[name] = module
        return module
    if name == "__version__":
        value = _version()
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pysweb' has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_SUBMODULES, "__version__"})
