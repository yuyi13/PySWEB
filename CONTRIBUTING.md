# Contributing

Create changes on a feature branch (`feat/<topic>-<yyyymmdd>`). The model lives in `pysweb/`; tutorials, pipeline launchers and tests call the package and hold no calculation of their own.

## Where things live

| Part | Folder | Notes |
|---|---|---|
| The model | `pysweb/` | `ssebop` (ET module), `swb` (soil water balance), `soil`, `met` and `dem` (input readers), `io` (downloads, grids, files), `workflow*.py` (global workflow), `site_*.py` (station workflow), `visualisation` |
| Tutorials | `tutorials/` | A page and a script of one name each, and a row in `tutorials/README.md` |
| Pipeline | `pipeline/` | Guides, configurations and launchers; one folder per workflow |
| Tests | `tests/` | One folder per part of the package, and `cli`, `tutorials`, `workflows` and `layout` |
| Guides | `docs/` | Methods, inputs, outputs, and the records `migration.md` and `validation.md` |

## Check a change

Python 3.12 or later, from the repository root:

```bash
python -m pip install -e ".[dev,speed]"
python -m pytest -q
python -m build
pysweb demo --output-dir outputs/demo
```

The tests need no account and no network; run a new test file once with the network switched off. With `numba` installed (`speed`), the tests also run the compiled solver. The workflow `Tests` runs the same commands on Linux and macOS and then installs the built wheel and runs the demonstration outside the checkout.

## Rules that protect earlier results

- **Scientific identity.** The formulation of the soil water balance has a version in `pysweb/swb/formulation.py`. A change to the equations or to the integration takes a new version and a section in `docs/swb-formulation.md`, and calibrations of the earlier version are refused.
- **Source identity.** Receipts and manifests record a checksum of the package files. Every change to a file of `pysweb/` therefore makes the stages of an existing working folder run again.
- **`pysweb/site_sources.py` stays byte for byte.** The reuse of downloaded sources is keyed on the content of this one file, so an edit, a header line included, makes every station download its reference, weather and soil inputs again, and a new download can differ from the old one. Put new acquisition code in another module. A test holds the checksum of the file; change both only with a change of the acquisition itself.
- **Defaults.** A change of a default value, of a forcing treatment or of a threshold is a change of the model. Describe it in the change request and wait for the maintainer's decision.
- **No local paths.** No project code, storage path or account stands in the code or in the guides. They come from arguments, from the configuration or from the environment.

## Records of a change

- An entry in `CHANGELOG.md`.
- `docs/migration.md` when a path, a name, a configuration key, a default or an output changes, so that an earlier run can be carried forward.
- `docs/validation.md` for the evidence: test counts, and the checks with real data.
- The method guides (`docs/swb-formulation.md`, `docs/methods.md`) when the science changes.
- After a change to `README.md` or to one of its images, render `README.pdf` again.

## Conventions

- Every script starts with a header that names its objective, author, inputs, outputs, usage and dependencies.
- Tutorials and launchers write only to an `outputs/` folder, which Git ignores, or to a folder that the user names.
- A new tutorial uses the synthetic example of `tutorials/tutorial_data.py`, runs with `--quick` in the tests, and states on its page only numbers that a test compares with a run.
- Explain intended numerical differences and scientific assumptions in the change request.

## Release a version

1. Run the tests with the oldest versions that `pyproject.toml` names (`uv pip install --resolution lowest-direct -r pyproject.toml --extra dev --extra speed --extra plot --extra stations` in an empty environment), because a version on PyPI cannot be corrected afterwards. Set the version in `pyproject.toml` and in `CITATION.cff` (with `date-released`), and give the version its date in `CHANGELOG.md`. No module holds the version: a source tree reads it from `pyproject.toml`, and an installed package from the record of its installation.
2. Render `README.pdf` with the version, and commit.
3. When the workflow `Tests` has passed, tag the commit `v<version>` and publish the release on GitHub.
4. The workflow `Publish` builds the source distribution and the wheel and checks them with the demonstration. Started by hand on the tag with the destination `pypi`, it publishes them to PyPI through trusted publishing. A version number on PyPI can be used once. The upload needs no job on macOS, which GitHub does not always start.
