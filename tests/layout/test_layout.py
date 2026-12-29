"""
Script: test_layout.py
Objective: Check the layout of the repository: its folders and guides, the links between them, the public text, and the files that must not change.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-04-19
Last updated: 2026-12-29
Inputs: The files of the repository; no network.
Outputs: Pytest assertions.
Usage: python -m pytest tests/layout -v
Dependencies: pytest; Python standard library; PyYAML
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: Pages that a visitor reads. Their relative links have to resolve.
PAGES = [
    ROOT / "README.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "CHANGELOG.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "tutorials").glob("*.md")),
    *sorted((ROOT / "pipeline").rglob("*.md")),
]

#: Records of earlier changes. They may name paths that no longer exist.
RECORDS = {"CHANGELOG.md", "migration.md", "validation.md"}

#: Paths of the layout before 28 December 2026.
FORMER = ("workflows", "spec", "examples", "notebooks", "core", "docs/superpowers", "docs/assets/pysweb-logo.png")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def published_files() -> list[Path]:
    """The files that Git would publish: tracked, or new and not ignored.

    A local environment, caches and outputs of the machine are left out, so that
    the checks of public text judge the repository alone. Without Git, as in an
    exported copy, every file outside hidden, environment and build folders counts.
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, capture_output=True, check=True,
        ).stdout.decode("utf-8").split("\0")
        files = [ROOT / name for name in listed if name]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        skipped = {"venv", "env", "build", "dist", "outputs", "node_modules", "__pycache__"}
        files = [
            path
            for path in ROOT.rglob("*")
            if not any(
                part in skipped or part.endswith(".egg-info") or (part.startswith(".") and part != ".github")
                for part in path.relative_to(ROOT).parts[:-1]
            )
        ]
    return sorted(path for path in files if path.is_file())


def heading_anchors(page: Path) -> set[str]:
    """The anchors that GitHub gives the headings of a Markdown page."""
    anchors = set()
    for line in page.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^#{1,6}\s+(.*)$", line)
        if match:
            anchors.add(re.sub(r"[^\w\- ]", "", match.group(1).strip().lower()).replace(" ", "-"))
    return anchors


def test_the_folders_of_a_model_repository_and_their_guides_exist() -> None:
    expected = [
        # the model
        "pyproject.toml",
        "pysweb/__init__.py",
        "pysweb/__main__.py",
        "pysweb/cli.py",
        "pysweb/ssebop/api.py",
        "pysweb/swb/solver.py",
        "pysweb/soil/custom.py",
        # tutorials
        "tutorials/README.md",
        "tutorials/tutorial_data.py",
        "tutorials/tutorial_figures.py",
        # pipeline
        "pipeline/README.md",
        "pipeline/global/README.md",
        "pipeline/global/workflow.toml",
        "pipeline/global/point.toml",
        "pysweb/point_series.py",
        "pysweb/gssm_bound.py",
        "pysweb/aridity_bound.py",
        "pysweb/collection_rerun.py",
        "pysweb/io/collection.py",
        "tutorials/06_time_series_at_a_point.md",
        "tutorials/06_time_series_at_a_point.py",
        "docs/assets/figures/tutorial06_time_series_at_a_point.png",
        "pipeline/stations/README.md",
        "pipeline/stations/run_site.sh",
        "pipeline/stations/site-plan.example.json",
        "pipeline/stations/hpc/gadi/submit_sites.py",
        "pipeline/stations/hpc/gadi/verify_allocation.py",
        "pipeline/stations/hpc/gadi/execution.example.json",
        # guides and records
        "README.md",
        "README.pdf",
        "CHANGELOG.md",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "LICENSE",
        "docs/methods.md",
        "docs/swb-formulation.md",
        "docs/own-data.md",
        "docs/collection-rerun.md",
        "docs/migration.md",
        "docs/validation.md",
        "docs/pypi.md",
        "docs/assets/recap/readme-banner-light.svg",
        "docs/assets/recap/readme-banner-dark.svg",
        "docs/assets/recap/recap-model.svg",
        "docs/assets/recap/recap-pipeline.svg",
        ".github/workflows/tests.yml",
        ".github/workflows/publish.yaml",
    ]
    missing = [name for name in expected if not (ROOT / name).exists()]
    assert missing == []


def test_earlier_layouts_are_gone() -> None:
    assert [name for name in FORMER if (ROOT / name).exists()] == []


def test_relative_links_and_anchors_of_the_guides_resolve() -> None:
    broken = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset|href)="([^"]+)"', text)
        for target in targets:
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            name, _, fragment = target.partition("#")
            destination = page if not name else (page.parent / name).resolve()
            if not destination.exists():
                broken.append(f"{page.relative_to(ROOT)}: {target}")
            elif fragment and destination.suffix == ".md" and fragment not in heading_anchors(destination):
                broken.append(f"{page.relative_to(ROOT)}: {target} (no such heading)")
    assert broken == []


def test_guides_name_no_path_of_the_earlier_layout() -> None:
    pattern = re.compile(r"(?<![\w/.-])(workflows|spec|examples|notebooks)/[\w.-]+")
    found = []
    for page in PAGES:
        if page.name in RECORDS:
            continue
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1):
            for match in pattern.finditer(line):
                # GitHub Actions keeps its files in .github/workflows, and the
                # station guide names the adapter of an earlier source archive.
                if ".github/" + match.group(0) in line or "workflows/hpc/gadi/" in line:
                    continue
                found.append(f"{page.relative_to(ROOT)}:{number}: {match.group(0)}")
    assert found == []


def test_code_names_no_path_of_the_earlier_layout() -> None:
    # pysweb/site_sources.py keeps its header (see the next test), and the Gadi
    # adapter names the earlier adapter in the message of a job that stops.
    allowed = {"pysweb/site_sources.py", "pipeline/stations/hpc/gadi/submit_sites.py"}
    pattern = re.compile(r"(workflows/(run_site|evaluate_site|finalise_site|local|hpc|\d)|examples/|spec/|notebooks/)")
    files = [
        *(ROOT / "pysweb").rglob("*.py"),
        *(ROOT / "tutorials").glob("*.py"),
        *(ROOT / "pipeline").rglob("*.py"),
        *(ROOT / "pipeline").rglob("*.sh"),
        *(ROOT / "pipeline").rglob("*.toml"),
    ]
    found = [
        f"{path.relative_to(ROOT)}: {match.group(0)}"
        for path in files
        if path.relative_to(ROOT).as_posix() not in allowed
        for match in pattern.finditer(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_site_sources_is_unchanged_byte_for_byte() -> None:
    """The receipts of downloaded sources are keyed on the content of this file.

    `pysweb.site_sources.cached_step` stores the checksum of the file in every
    receipt of a downloaded source. After any edit, a header line included,
    every station downloads its reference, weather and soil inputs again, and a
    new download can differ from the earlier one. Change this checksum only
    together with a change of the acquisition itself.
    """
    assert sha256(ROOT / "pysweb" / "site_sources.py") == (
        "91293d2d8e003ed596f97ebc78b899feee73c7de9d797480ccdffeeaa852b838"
    )


def test_public_text_names_no_local_store_or_account() -> None:
    """No path of a private store, and no name of a compute project or an account.

    The names are held as digests, so that this file does not show them either:
    a word of 2 letters and 1 to 4 digits is compared by the start of its SHA-256.
    """
    import hashlib

    paths = re.compile(r"/g/data/|/scratch/[a-z]|/home/\d|/Users/")
    words = re.compile(r"\b[a-z]{2}\d{1,4}\b")
    named = {"660242df550f6bac", "6623fcea2a285901", "e3fb7ee680b3c830", "f518b5de32641365"}
    suffixes = {".py", ".md", ".toml", ".json", ".sh", ".yml", ".yaml", ".cff", ".in"}
    found = []
    for path in published_files():
        relative = path.relative_to(ROOT)
        if path.suffix not in suffixes:
            continue
        # This file holds the pattern of the paths itself; its words are judged as those of every file.
        own = path.resolve() == Path(__file__).resolve()
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if (not own and paths.search(line)) or any(
                    hashlib.sha256(word.encode()).hexdigest()[:16] in named for word in words.findall(line)):
                found.append(f"{relative}:{number}")
    assert found == []
    # The comparison works: a word of that shape that is no such name passes, and the digests are 4 different ones.
    assert len(named) == 4 and hashlib.sha256(b"ab12").hexdigest()[:16] not in named


def test_checks_of_public_text_read_the_repository_alone() -> None:
    """Ignored folders of the machine, such as a local environment or outputs, are not judged."""
    files = published_files()
    names = {str(path.relative_to(ROOT)) for path in files}
    assert {"README.md", "pyproject.toml", "pysweb/cli.py", "tests/layout/test_layout.py"} <= names
    ignored = {".venv", "venv", "outputs", "build", "dist", "__pycache__", ".pytest_cache", ".git"}
    for path in files:
        parts = path.relative_to(ROOT).parts[:-1]
        assert not ignored & set(parts), path
        assert not any(part.endswith(".egg-info") for part in parts), path


def test_examples_and_tests_name_no_real_earth_engine_project() -> None:
    """An Earth Engine project belongs to an account; public text names placeholders such as `test-project`."""
    assigned = re.compile(r"""gee_project["']?\s*[=:]\s*["']([^"']*)["']|--gee-project[= ]+["']?([^\s"'`]+)""")
    suffixes = {".py", ".md", ".toml", ".json", ".sh", ".yml", ".yaml"}
    found = []
    for path in published_files():
        relative = path.relative_to(ROOT)
        if path.suffix not in suffixes:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for match in assigned.finditer(line):
                value = (match.group(1) if match.group(1) is not None else match.group(2)).strip()
                if value and "project" not in value.lower() and value != "unused":
                    found.append(f"{relative}:{number}")
    assert found == []


def test_package_has_no_retired_core_imports() -> None:
    for path in (ROOT / "pysweb").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("core"), path
            elif isinstance(node, ast.Import):
                assert not any(n.name == "core" or n.name.startswith("core.") for n in node.names), path


def test_every_script_of_the_repository_has_a_header() -> None:
    fields = ("Script:", "Objective:", "Author:", "Created:", "Last updated:", "Inputs:", "Outputs:", "Usage:")
    scripts = [
        *(ROOT / "tutorials").glob("*.py"),
        *(ROOT / "pipeline").rglob("*.py"),
        *(ROOT / "pipeline").rglob("*.sh"),
        ROOT / "pysweb" / "cli.py",
        ROOT / "pysweb" / "__main__.py",
        ROOT / "pysweb" / "soil" / "custom.py",
    ]
    for path in scripts:
        head = path.read_text(encoding="utf-8")[:1500]
        assert [field for field in fields if field not in head] == [], path.relative_to(ROOT)


def test_example_plan_and_execution_settings_hold_the_fields_that_the_code_reads() -> None:
    plan = json.loads((ROOT / "pipeline/stations/site-plan.example.json").read_text(encoding="utf-8"))
    # Fields that pysweb.site_workflow and pysweb.site_evaluation read without a default.
    required = {
        "config", "destination", "retained_soil", "run_id", "scientific_baseline", "implementation_commit",
        "development_end", "observation_file", "observation_sha256", "observation_manifest",
        "observation_manifest_sha256", "observation_operator",
    }
    assert required <= set(plan)
    assert set(plan["observation_operator"]) >= {"source", "location", "utc_offset_hours"}
    assert plan["observation_operator"]["source"] in {"FLUXNET", "ISMN"}
    # Every field of the example is described in the guide of the station workflow.
    guide = (ROOT / "pipeline/stations/README.md").read_text(encoding="utf-8")
    assert [name for name in plan if f"`{name}`" not in guide] == []

    execution = json.loads((ROOT / "pipeline/stations/hpc/gadi/execution.example.json").read_text(encoding="utf-8"))
    assert {
        "project", "storage", "python", "modules", "resource_helper", "cohort", "site_plans", "operations", "logs",
        "ledger", "source_archive", "source_sha256", "implementation_commit", "resources",
    } <= set(execution)
    for stage in ("acquire", "compute"):
        assert set(execution["resources"][stage]) == {"queue", "ncpus", "mem_gib", "jobfs_gib", "walltime"}


def test_code_lines_of_the_front_page_and_the_new_guides_fit_the_page() -> None:
    """GitHub shows about 97 characters of a code line beside the About box and scrolls the rest."""
    limits = {ROOT / "README.md": 96}
    for page in [*sorted((ROOT / "tutorials").glob("*.md")), *sorted((ROOT / "pipeline").rglob("*.md"))]:
        limits[page] = 104
    too_long = []
    for page, limit in limits.items():
        inside = False
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1):
            if line.startswith("```"):
                inside = not inside
            elif inside and len(line) > limit:
                too_long.append(f"{page.relative_to(ROOT)}:{number} has {len(line)} characters")
    assert not too_long, too_long


def test_readme_cites_every_reference_and_lists_every_citation() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    body, references = text.split("\n## References\n", 1)
    references = references.split("\n## ", 1)[0]
    entries = [line[2:] for line in references.splitlines() if line.startswith("- ")]
    assert len(entries) >= 10
    for entry in entries:
        first_author = re.match(r"([^,]+),", entry).group(1)
        year = re.search(r"(?:,|\.) (\d{4}[a-z]?)\.", entry).group(1)
        assert re.search(rf"{re.escape(first_author)}[^()]*\(?{year}|{re.escape(first_author)}[^)]*{year}", body), entry[:60]
        # Harvard style: a journal article gives its volume in italics.
        if re.search(r"\*\d+\*\(", entry) is None and "*, *" in entry:
            assert re.search(r"\*, \*\d+\*", entry), entry[:60]


def test_package_metadata_agrees_with_the_citation_file() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf"^version: {re.escape(project['version'])}$", citation, re.MULTILINE)
    assert project["readme"]["file"] == "docs/pypi.md"
    assert project["scripts"]["pysweb"] == "pysweb.cli:main"
    # The page for PyPI holds no relative link or image, which PyPI cannot resolve.
    page = (ROOT / "docs" / "pypi.md").read_text(encoding="utf-8")
    assert [t for t in re.findall(r"\]\(([^)\s]+)\)", page) if not t.startswith("https://")] == []


def test_workflow_files_parse_and_an_upload_is_started_by_hand() -> None:
    yaml = pytest.importorskip("yaml")
    for name, jobs in {"tests.yml": {"test"}, "publish.yaml": {"build", "publish-testpypi", "publish-pypi"}}.items():
        workflow = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))
        assert set(workflow["jobs"]) == jobs
    # Uploads happen only in a run that was started by hand with a destination.
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "publish.yaml").read_text(encoding="utf-8"))["jobs"]
    by_hand = "github.event_name == 'workflow_dispatch' && inputs.publish == '{}'"
    for destination in ("testpypi", "pypi"):
        job = jobs[f"publish-{destination}"]
        assert (job["if"], job["needs"], job["environment"]) == (by_hand.format(destination), ["build"], destination)
    # The files for PyPI are built from the tag that carries the number of the version.
    comparison = next(step for step in jobs["build"]["steps"] if step.get("name") == "Compare the version with the tag")
    assert comparison["if"] == by_hand.format("pypi")
    assert comparison["run"].splitlines()[-1] == 'test "${GITHUB_REF}" = "refs/tags/v${version}"'


def test_badges_agree_with_the_package_and_the_citation_file() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    oldest = re.fullmatch(r">=(\d+\.\d+)", project["requires-python"]).group(1)
    assert f"img.shields.io/badge/python-{oldest}%2B-" in readme
    assert f"Programming Language :: Python :: {oldest}" in project["classifiers"]
    # The badge of the paper leads to the work that the citation file asks for.
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    doi = re.search(r'^  doi: "(.+)"$', citation, re.MULTILINE).group(1)
    assert re.search(rf'<a href="https://doi\.org/{re.escape(doi)}"><img alt="Conference paper: ', readme)
    # One order for the badges: what is published, the language, the package, the licence.
    order = ("article", "conference", "data", "code", "python", "package", "licence")
    labels = re.findall(r"img\.shields\.io/badge/([a-z]+)", readme)
    assert labels == sorted(labels, key=order.index)


def test_every_imported_package_is_a_named_dependency() -> None:
    """A package that comes along with another one today can stay away tomorrow."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    module_of = {"earthengine-api": "ee", "PyYAML": "yaml", "python-dateutil": "dateutil", "pillow": "PIL"}
    requirements = project["dependencies"] + [r for extra in ("speed", "plot", "stations") for r in project["optional-dependencies"][extra]]
    names = [re.match(r"[A-Za-z0-9_.-]+", requirement).group(0) for requirement in requirements]
    named = {module_of.get(name, name) for name in names}
    # These calls of xarray and pandas need a package that no file imports.
    needed_by_call = {"open_mfdataset": "dask", "read_parquet": "pyarrow"}
    imported = set()
    for file in sorted((ROOT / "pysweb").rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Attribute) and node.attr in needed_by_call:
                imported.add(needed_by_call[node.attr])
    imported -= set(sys.stdlib_module_names) | {"pysweb"}
    assert {"xarray", "dask", "pyarrow"} <= imported
    assert sorted(imported - named) == []


@pytest.mark.parametrize(
    "log, expected",
    [
        ("....F\nFAILED tests/a.py::test_one - assert 1 == 2\nERROR tests/b.py - ImportError\n1 failed, 4 passed\n",
         "::error title=pytest::FAILED tests/a.py::test_one - assert 1 == 2%0AERROR tests/b.py - ImportError%0A"),
        ("....\nFatal Python error: Segmentation fault\n", "Fatal Python error: Segmentation fault%0A"),
        (None, "The job failed before the tests started."),
    ],
)
def test_report_step_of_the_test_workflow_always_writes_an_annotation(tmp_path, log, expected) -> None:
    """The step runs as GitHub runs it, with a list of failed tests, after a crash, and without a log."""
    import shutil

    if shutil.which("bash") is None:
        pytest.skip("the step is a Bash script")
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    steps = [step for job in workflow["jobs"].values() for step in job["steps"] if step.get("name") == "Report the failed tests"]
    assert len(steps) == 1
    if log is not None:
        (tmp_path / "pytest.log").write_text(log, encoding="utf-8")
    script = tmp_path / "step.sh"
    script.write_text(steps[0]["run"], encoding="utf-8")

    completed = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        cwd=tmp_path, capture_output=True, encoding="utf-8",
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("::error title=pytest::")
    assert expected in completed.stdout

