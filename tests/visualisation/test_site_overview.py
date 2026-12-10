"""
Script: test_site_overview.py
Objective: Verify that the all-in-one site overview figure renders from a synthetic site package, that its statistics (ET, layers and the 0-100 cm root zone) equal an independent calculation on the plotted pairs, and that a wrong score table is refused.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-10
Last updated: 2026-12-10
Inputs: A synthetic package with a five-layer trajectory, one tower record, two probes in layer 1, one probe in layer 3 and monthly maps.
Outputs: Assertions on the written files, the page size, the statistics and the score check.
Usage: python -m pytest tests/visualisation/test_site_overview.py
Dependencies: numpy, pandas, matplotlib, Pillow, pytest; pysweb
"""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")


def synthetic_package(root, wrong_score=False, all_layers=False):
    from pysweb.evaluation import metrics

    rng = np.random.default_rng(7)
    dates = pd.date_range("2014-01-01", "2018-12-31")
    n = len(dates)
    season = 0.25 + 0.08 * np.sin(np.arange(n) * 2 * np.pi / 365.25)
    frame = pd.DataFrame(index=dates)
    frame.index.name = "date"
    for layer in range(1, 6):
        frame[f"start_layer_{layer}"] = season + 0.01 * layer
        frame[f"aligned_layer_{layer}"] = season + 0.01 * layer
    frame["continuous_trajectory_valid"] = True
    frame["paired_valid"] = True
    frame.loc[dates[10], "continuous_trajectory_valid"] = False
    frame["precipitation"] = rng.gamma(0.3, 6.0, n)
    frame["et_forcing_aligned"] = 2.0 + 1.5 * np.sin(np.arange(n) * 2 * np.pi / 365.25)
    frame["actual_et_aligned"] = 0.8 * frame["et_forcing_aligned"]
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    frame.to_csv(evaluation / "point_series.csv")

    operators = [
        dict(operator_id="operator_000", units="mm day-1", layer=None, interval_mm=None, variable="ET"),
        dict(operator_id="operator_001", units="m3 m-3", layer=1, interval_mm=[0.0, 50.0], variable="a"),
        dict(operator_id="operator_002", units="m3 m-3", layer=1, interval_mm=[0.0, 50.0], variable="b"),
        dict(operator_id="operator_003", units="m3 m-3", layer=None, interval_mm=[150.0, 300.0], variable="c"),
    ]
    if all_layers:
        # One more probe in each of the layers 2, 4 and 5, so that every layer is observed.
        edges = [0.0, 50.0, 150.0, 300.0, 600.0, 1000.0]
        operators += [dict(operator_id=f"operator_{10 + layer:03d}", units="m3 m-3", layer=layer,
                           interval_mm=[edges[layer - 1], edges[layer]], variable=f"l{layer}") for layer in (2, 4, 5)]
    windows = dict(development=["2016-01-01", "2017-12-31"], evaluation=["2018-01-01", "2018-12-31"])
    rows = []
    for operator in operators:
        for phase, (low, high) in windows.items():
            days = pd.date_range(low, high)[::3]
            if operator["interval_mm"] is None:
                model = frame.loc[days, "actual_et_aligned"].to_numpy()
                forcing = frame.loc[days, "et_forcing_aligned"].to_numpy()
                observed = model + rng.normal(0, 0.4, len(days))
            else:
                layer = operator["layer"] or 3
                model = frame.loc[days, f"aligned_layer_{layer}"].to_numpy()
                forcing = np.full(len(days), np.nan)
                observed = model + rng.normal(0, 0.03, len(days)) + (0.02 if operator["operator_id"].endswith("2") else 0)
            rows.append(pd.DataFrame(dict(date=days, observed=observed, default=model, SSEBop_ET_forcing=forcing,
                                          operator_id=operator["operator_id"], qc="clean", phase=phase)))
    pairs = pd.concat(rows, ignore_index=True)
    pairs.to_csv(evaluation / "observation_pairs.csv.gz", index=False)
    scores = []
    for (operator_id, phase), sample in pairs.groupby(["operator_id", "phase"]):
        result = metrics(sample["default"], sample["observed"])
        scores.append(dict(operator_id=operator_id, variable="v", qc="clean", phase=phase, model="default", units="u", **result))
    table = pd.DataFrame(scores)
    if wrong_score:
        table.loc[0, "pearson_r"] = table.loc[0, "pearson_r"] - 0.2
    table.to_csv(evaluation / "observation_metrics.csv", index=False)
    (evaluation / "observation_evaluation.json").write_text(json.dumps(dict(operators=operators, windows=windows)))
    (evaluation / "point_operator.json").write_text(json.dumps(dict(latitude=-23.5, longitude=144.3, diagnostic_only=False)))
    (evaluation / "hydraulics.json").write_text(json.dumps(dict(porosity=[0.45] * 5, wilting_point=[0.12] * 5)))
    maps = {name: rng.uniform(0, 4, (4, 20, 20)) for name in ("et_forcing", "actual_et")}
    maps["storage"] = rng.uniform(150, 250, (4, 20, 20))
    maps["storage"][0, :3, :3] = np.nan
    np.savez(evaluation / "maps_2018.npz", months=np.array([1, 4, 7, 10]), **maps)
    (evaluation / "map_metadata.json").write_text(json.dumps(dict(year=2018, extent_km=[-0.3, 0.3, -0.3, 0.3],
                                                                    storage_depth_mm=[30, 750])))
    (root / "metadata.json").write_text(json.dumps(dict(site_id="XX-Syn", network="Synthetic", source="FLUXNET",
        site_key="FLUXNET_Synthetic_XX-Syn", implementation_commit="0123456789abcdef")))
    return pairs


def test_overview_renders_and_reports_the_statistics_of_the_plotted_pairs(tmp_path):
    from PIL import Image
    from pysweb.visualisation import site_overview

    pairs = synthetic_package(tmp_path / "package")
    result = site_overview.render_site_overview(tmp_path / "package", tmp_path / "Figures")
    png = tmp_path / "Figures" / "FLUXNET_Synthetic_XX-Syn.png"
    assert png.exists() and (tmp_path / "Figures" / "FLUXNET_Synthetic_XX-Syn.pdf").exists()
    with Image.open(png) as image:
        assert image.size == (round(site_overview.PAGE_W * site_overview.DPI), round(site_overview.PAGE_H * site_overview.DPI))
    assert result["checked_scores"] == 8
    stats = {row["panel"]: row for row in result["statistics"]}
    tower = pairs[pairs.operator_id.eq("operator_000")]
    assert stats["et"]["probes"] == 1 and stats["et"]["pairs"] == len(tower)
    assert stats["et"]["r"] == pytest.approx(np.corrcoef(tower["default"], tower["observed"])[0, 1], abs=1e-12)
    assert stats["et_forcing"]["r"] == pytest.approx(np.corrcoef(tower["SSEBop_ET_forcing"], tower["observed"])[0, 1], abs=1e-12)
    # Two probes share layer 1: the figure reports the median of their own correlations.
    each = [np.corrcoef(p["default"], p["observed"])[0, 1] for _, p in pairs[pairs.operator_id.isin(["operator_001", "operator_002"])].groupby("operator_id")]
    assert stats["layer_1"]["probes"] == 2 and stats["layer_1"]["r"] == pytest.approx(np.median(each), abs=1e-12)
    # An interval operator on exactly one model layer belongs to that layer.
    assert stats["layer_3"]["probes"] == 1 and stats["layer_2"]["pairs"] == 0
    # Without an observation in every layer there is no root-zone comparison.
    assert stats["rzsm"]["pairs"] == 0 and stats["rzsm"]["r"] is None


def test_overview_root_zone_uses_days_with_every_layer_observed(tmp_path):
    from pysweb.visualisation import site_overview

    pairs = synthetic_package(tmp_path / "package", all_layers=True)
    result = site_overview.render_site_overview(tmp_path / "package", tmp_path / "Figures", formats=("png",))
    stats = {row["panel"]: row for row in result["statistics"]}
    layer = {"operator_001": 1, "operator_002": 1, "operator_012": 2, "operator_003": 3, "operator_014": 4, "operator_015": 5}
    soil = pairs[pairs.operator_id.isin(layer)].assign(layer=lambda d: d.operator_id.map(layer))
    observed = soil.groupby(["date", "layer"])["observed"].median().unstack("layer").dropna()
    model = soil.groupby(["date", "layer"])["default"].median().unstack("layer").loc[observed.index]
    weights = np.array([50.0, 100.0, 150.0, 300.0, 400.0]) / 1000.0
    expected = np.corrcoef((observed[[1, 2, 3, 4, 5]] * weights).sum(axis=1), (model[[1, 2, 3, 4, 5]] * weights).sum(axis=1))[0, 1]
    assert stats["rzsm"]["probes"] == 1 and stats["rzsm"]["pairs"] == len(observed)
    assert stats["rzsm"]["r"] == pytest.approx(expected, abs=1e-12)


def test_overview_refuses_a_score_table_that_differs_from_the_pairs(tmp_path):
    from pysweb.visualisation import site_overview

    synthetic_package(tmp_path / "package", wrong_score=True)
    with pytest.raises(ValueError, match="Correlation differs"):
        site_overview.render_site_overview(tmp_path / "package", tmp_path / "Figures")


def test_overview_title_leaves_out_an_empty_network(tmp_path):
    import matplotlib.pyplot as plt
    from pysweb.visualisation import site_overview

    synthetic_package(tmp_path / "package")
    record = tmp_path / "package" / "metadata.json"
    metadata = json.loads(record.read_text())
    metadata["network"] = ""
    record.write_text(json.dumps(metadata))
    titles = []
    original = plt.close
    try:
        plt.close = lambda fig: (titles.extend(t.get_text() for t in fig.texts), original(fig))
        site_overview.render_site_overview(tmp_path / "package", tmp_path / "Figures", formats=("png",))
    finally:
        plt.close = original
    assert "XX-Syn · FLUXNET" in titles


def test_collection_scan_leaves_out_undelivered_sites(tmp_path):
    from pysweb.visualisation import site_overview

    synthetic_package(tmp_path / "FLUXNET" / "AU" / "site_a")
    (tmp_path / "ISMN" / "EU" / "planned" / "evaluation").mkdir(parents=True)
    synthetic_package(tmp_path / "_superseded" / "AU" / "site_b")
    assert site_overview.collection_packages(tmp_path) == [tmp_path / "FLUXNET" / "AU" / "site_a"]
