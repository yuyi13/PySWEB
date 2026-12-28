"""
Script: test_tutorials.py
Objective: Run every tutorial script, check what it writes, and compare the numbers on the tutorial pages with a run of the full example.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: The tutorial scripts and pages, the synthetic example and temporary output folders; no network.
Outputs: Pytest assertions.
Usage: python -m pytest tests/tutorials -v
Dependencies: pytest, pandas, xarray, matplotlib; pysweb
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = ROOT / "tutorials"

#: Files that each tutorial writes in its output folder with `--quick`.
OUTPUTS = {
    "01_run_the_model": ["01_results/SWEB_RZSM_2024-01-01_2024-02-29.nc", "01_run_the_model.png"],
    "02_use_your_own_soil": [
        "02_soil/soil/loam.nc",
        "02_soil/soil/loam_geotiff/soil_porosity.tif",
        "02_soil/soil/loam_profile.csv",
        "02_soil/sandy_loam_results/SWEB_RZSM_2024-01-01_2024-02-29.nc",
        "02_use_your_own_soil.png",
    ],
    "03_use_your_own_rain_and_et": [
        "03_forcing/rain_smith1992_results/SWEB_RZSM_2024-01-01_2024-02-29.nc",
        "03_forcing/rain_none_results/SWEB_RZSM_2024-01-01_2024-02-29.nc",
        "03_use_your_own_rain_and_et.png",
    ],
    "04_plot_the_results": ["04_heatmap.png", "04_heatmap.csv", "04_time_series.png", "04_time_series.csv"],
    "05_plan_a_real_place": ["05_place/my_place.toml", "05_place/plan.json"],
    "06_time_series_at_a_point": [
        "06_point/field_results/SWEB_RZSM_2024-01-01_2024-02-29.nc",
        "06_probe.csv",
        "06_probe.csv.manifest.json",
        "06_probes/west_probe.csv",
        "06_probes/east_probe.csv",
        "06_point/my_probe.toml",
        "06_point/plan.json",
        "06_time_series_at_a_point.png",
    ],
}


def run(name: str, output_directory: Path, *options: str) -> str:
    environment = dict(os.environ)
    # The package of this repository is imported, whether or not PySWEB is installed.
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT), environment.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONUTF8"] = "1"
    completed = subprocess.run(
        [sys.executable, str(TUTORIALS / f"{name}.py"), "--output-dir", str(output_directory), *options],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    # The end of the error output names the cause in the test report.
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout


def state_of(folder: Path) -> dict:
    """The files of a folder with their times of change; an absent folder has none.

    A reader may have run a tutorial or a template in place before the tests, so the tests compare a folder
    with itself before and after, and do not ask it to be empty.
    """
    if not folder.exists():
        return {}
    return {str(path.relative_to(folder)): path.stat().st_mtime_ns for path in sorted(folder.rglob("*")) if path.is_file()}


def table_rows(page: str) -> list[list[str]]:
    """The cells of every Markdown table row of a page."""
    rows = []
    for line in (TUTORIALS / page).read_text(encoding="utf-8").splitlines():
        if line.startswith("|") and not set(line) <= set("|-: "):
            rows.append([cell.strip().strip("`") for cell in line.strip("|").split("|")])
    return rows


def number(text: str) -> float:
    return float(text.replace("\u2212", "-"))


def test_every_tutorial_has_a_page_and_a_script() -> None:
    index = (TUTORIALS / "README.md").read_text(encoding="utf-8")
    for name in OUTPUTS:
        for suffix in (".md", ".py"):
            assert (TUTORIALS / f"{name}{suffix}").exists(), f"{name}{suffix}"
            assert f"({name}{suffix})" in index, f"{name}{suffix} is not in tutorials/README.md"
    pages = sorted(path.stem for path in TUTORIALS.glob("[0-9][0-9]_*.md"))
    scripts = sorted(path.stem for path in TUTORIALS.glob("[0-9][0-9]_*.py"))
    assert pages == scripts == sorted(OUTPUTS)


@pytest.mark.parametrize("name", list(OUTPUTS))
def test_tutorial_runs_and_writes_its_outputs(name, tmp_path) -> None:
    before = state_of(TUTORIALS / "outputs")
    output = run(name, tmp_path, "--quick", "--workers", "1")

    assert output.strip()
    for expected in OUTPUTS[name]:
        assert (tmp_path / expected).exists(), expected
    # A tutorial writes only into the folder that it was given.
    assert state_of(TUTORIALS / "outputs") == before


def test_first_tutorial_output_holds_the_layers_and_the_budget(tmp_path) -> None:
    run("01_run_the_model", tmp_path, "--quick")

    with xr.open_dataset(tmp_path / "01_results" / "SWEB_RZSM_2024-01-01_2024-02-29.nc") as dataset:
        assert dataset.sizes["time"] == 60
        assert [name for name in dataset.data_vars if name.startswith("rzsm_layer_")] == [
            f"rzsm_layer_{layer}" for layer in range(1, 6)
        ]
        for name in ("infiltration", "actual_et", "unmet_evaporation", "unmet_transpiration", "drainage"):
            assert float(dataset[name].min()) >= 0.0, name
        assert float(abs(dataset["balance_residual"]).max()) < 1e-6
        assert float(dataset["valid_forcing_fraction"].min()) == 1.0


def test_plot_tutorial_tables_hold_one_row_per_day(tmp_path) -> None:
    output = run("04_plot_the_results", tmp_path, "--quick")

    heatmap = pd.read_csv(tmp_path / "04_heatmap.csv")
    series = pd.read_csv(tmp_path / "04_time_series.csv")
    assert len(heatmap) == len(series) == 60
    # The page shows the column lists as the script prints them.
    page = (TUTORIALS / "04_plot_the_results.md").read_text(encoding="utf-8")
    block = re.search(r"```text\n(04_heatmap\.csv.*?)```", page, flags=re.DOTALL).group(1)
    shown = [line for line in block.splitlines() if line.startswith("  ")]
    assert len(shown) == 3
    for line in shown:
        assert line in output.splitlines(), line
    assert "soil_water_storage_mm" in heatmap.columns
    assert list(series.columns) == ["time", "sweb_rzsm_layer_1", "sweb_rzsm_layer_5"]


def test_plan_tutorial_takes_another_place_and_writes_nothing_else(tmp_path) -> None:
    before = state_of(ROOT / "pipeline" / "global")
    output = run("05_plan_a_real_place", tmp_path, "--longitude", "147.25", "--latitude", "-35.05")

    plan = json.loads((tmp_path / "05_place" / "plan.json").read_text(encoding="utf-8"))
    assert plan["config"]["run"]["center"] == [147.25, -35.05]
    assert plan["stages"] == ["prepare", "ssebop", "preprocess", "calibrate", "run"]
    assert "170 x 170" in output
    assert sorted(path.name for path in (tmp_path / "05_place").iterdir()) == ["my_place.toml", "plan.json"]
    # The dry run leaves the template and its folder as they are.
    assert state_of(ROOT / "pipeline" / "global") == before


def test_page_of_tutorial_1_states_the_budget_of_the_full_year(tmp_path) -> None:
    output = run("01_run_the_model", tmp_path)

    printed = dict(re.findall(r"^(.+?)\s+(-?\d+\.\d) mm$", output, flags=re.MULTILINE))
    stated = {row[0]: row[1] for row in table_rows("01_run_the_model.md") if len(row) == 2}
    terms = [
        "Rain", "Rain entering the soil", "Requested ET", "Realised ET", "Unmet demand",
        "Drainage below 1 m", "Overflow of a full column", "Change of storage",
    ]
    for term in terms:
        assert number(stated[term]) == pytest.approx(float(printed[term]), abs=0.051), term


def test_page_of_tutorial_2_states_the_results_of_both_soils(tmp_path) -> None:
    output = run("02_use_your_own_soil", tmp_path)

    rows = {row[0]: row[1:] for row in table_rows("02_use_your_own_soil.md") if len(row) == 5}
    for soil in ("Loam", "Sandy loam"):
        printed = re.search(rf"^{soil}\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s+(-?\d+\.\d)$", output, re.MULTILINE)
        assert printed, soil
        for stated, value in zip(rows[soil], printed.groups()):
            assert number(stated) == pytest.approx(float(value), abs=0.051), soil
    assert output.count("0.0e+00 m3 m-3") == 2


def test_page_of_tutorial_3_states_the_results_of_both_rain_options(tmp_path) -> None:
    output = run("03_use_your_own_rain_and_et", tmp_path)

    rows = {row[0]: row[1:] for row in table_rows("03_use_your_own_rain_and_et.md") if len(row) == 6}
    for option in ("smith1992", "none"):
        printed = re.search(rf"^{option}\s+" + r"\s+".join([r"(-?\d+\.\d)"] * 5) + "$", output, re.MULTILINE)
        assert printed, option
        for stated, value in zip(rows[option], printed.groups()):
            assert number(stated) == pytest.approx(float(value), abs=0.051), option
    assert "Refused, as expected" in output


def test_page_of_tutorial_6_states_the_series_at_both_probes(tmp_path) -> None:
    before = state_of(ROOT / "pipeline" / "global")
    output = run("06_time_series_at_a_point", tmp_path)

    rows = {row[0]: row[1:] for row in table_rows("06_time_series_at_a_point.md") if len(row) == 5}
    for probe in ("west_probe", "east_probe"):
        printed = re.search(rf"^{probe}\s+(?:loam|sandy loam)\s+(-?\d+\.\d)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)$", output, re.MULTILINE)
        assert printed, probe
        for stated, value in zip(rows[probe][1:], printed.groups()):
            # Half a unit of the last digit that the page states.
            assert number(stated) == pytest.approx(float(value), abs=0.51 * 10 ** -len(stated.split(".")[1])), probe
    # The lines that the page quotes are the lines that the script prints.
    page = (TUTORIALS / "06_time_series_at_a_point.md").read_text(encoding="utf-8")
    for line in ("Table: 06_probe.csv, 366 days and 49 variables",
                 "Square: row 0, column 0, centre 149.805 E -30.265 N, 384 m from the probe",
                 "Area of the run: 1 x 1 square of 30 m around the point",
                 "Product: point_series.csv",
                 "Rain: GSMaP, all of it enters the soil",
                 "Dry bound: aridity rule, from the Global Aridity Index in the square that holds the point"):
        assert line in page and line in output, line
    # A probe on the loam equals the loam of tutorial 2: the same soil under the same rain and ET.
    loam = {row[0]: row[1:] for row in table_rows("02_use_your_own_soil.md") if len(row) == 5}["Loam"]
    assert rows["west_probe"][1] == loam[0]
    # The dry run of a run at a point left the template and its folder as they are.
    assert state_of(ROOT / "pipeline" / "global") == before


def test_table_of_a_probe_holds_the_days_and_the_layers_of_the_run(tmp_path) -> None:
    run("06_time_series_at_a_point", tmp_path, "--quick")

    table = pd.read_csv(tmp_path / "06_probe.csv")
    assert len(table) == 60 and list(table.columns[:6]) == ["date", *(f"rzsm_layer_{layer}" for layer in range(1, 6))]
    with xr.open_dataset(tmp_path / "06_point" / "field_results" / "SWEB_RZSM_2024-01-01_2024-02-29.nc") as dataset:
        # The western probe lies in the first row and the first column of the grid.
        assert table["rzsm_layer_3"].to_numpy(dtype="float32").tolist() == dataset["rzsm_layer_3"].values[:, 0, 0].tolist()
    manifest = json.loads((tmp_path / "06_probe.csv.manifest.json").read_text(encoding="utf-8"))
    assert manifest["point"] == {"longitude": 149.807, "latitude": -30.268}
    assert (manifest["square"]["row"], manifest["square"]["column"]) == (0, 0)
    east = json.loads((tmp_path / "06_probes" / "east_probe.csv.manifest.json").read_text(encoding="utf-8"))
    assert (east["square"]["row"], east["square"]["column"], east["point"]["name"]) == (1, 1, "east_probe")


def test_front_page_example_runs_as_written(tmp_path) -> None:
    """The Python example of the README runs unchanged on the inputs of tutorial 1 and gives its budget."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(import pysweb\n.*?)```", readme, flags=re.DOTALL)
    assert len(blocks) == 1
    driver = tmp_path / "front_page_example.py"
    driver.write_text(
        "from pathlib import Path\n"
        "import tutorial_data\n"
        "import tutorial_figures\n"
        "tutorial_data.write_forcing(Path('inputs'), '2024-01-01', '2024-12-31')\n"
        "tutorial_data.write_soil_netcdf(Path('inputs/soil.nc'))\n"
        + blocks[0]
        + "daily = tutorial_figures.daily_means(Path(output))\n"
        "for name in ('infiltration', 'actual_et', 'drainage'):\n"
        "    print(f'{name} {daily[name].sum():.1f}')\n",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(TUTORIALS), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONUTF8"] = "1"
    # The example names relative paths, so it runs in an empty folder of its own.
    completed = subprocess.run(
        [sys.executable, str(driver)],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    assert completed.returncode == 0, completed.stderr[-2000:]

    printed = dict(re.findall(r"^(\w+) (-?\d+\.\d)$", completed.stdout, flags=re.MULTILINE))
    stated = {row[0]: row[1] for row in table_rows("01_run_the_model.md") if len(row) == 2}
    terms = {"infiltration": "Rain entering the soil", "actual_et": "Realised ET", "drainage": "Drainage below 1 m"}
    for name, term in terms.items():
        assert number(stated[term]) == pytest.approx(float(printed[name]), abs=0.051), term
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_dir()) == ["inputs", "prepared", "results"]
    assert (tmp_path / "results" / "SWEB_RZSM_2024-01-01_2024-12-31.nc").is_file()
