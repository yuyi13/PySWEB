#!/usr/bin/env python3
"""
Script: site_overview.py
Objective: Render one all-in-one overview figure per site from the evaluation folder of a delivered site package: soil-moisture profile, daily ET and precipitation, the five model layers against station observations, hexagon density plots of model against observation (ET, each layer and the 0–100 cm root zone), and monthly maps of ET and storage.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-10
Last updated: 2026-12-10
Inputs: <package>/metadata.json and <package>/evaluation/ (point_series.csv, observation_pairs.csv.gz, observation_evaluation.json, observation_metrics.csv, point_operator.json, hydraulics.json, maps_<year>.npz, map_metadata.json).
Outputs: <output directory>/<site key>.png (300 dpi) and .pdf; with --collection also site_overview_index.csv (one row per site and comparison group).
Usage: python -m pysweb.visualisation.site_overview --package PACKAGE --output-dir DIR
       python -m pysweb.visualisation.site_overview --collection ROOT [--site KEY ...] [--output-dir ROOT/Figures]
Dependencies: numpy, pandas, scipy, matplotlib, pysweb
Notes: every statistic printed in the figure is computed from the pairs that the panel shows (quality class "clean", analysis period). The scores of each probe and phase are recomputed from the exported pairs and compared with observation_metrics.csv before anything is drawn.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pysweb.evaluation import metrics

# Layout in inches. Positions are measured from the left and from the top of the page.
PAGE_W, PAGE_H = 17.0, 12.6
LEFT_X, LEFT_W = 0.80, 7.55
RIGHT_X, RIGHT_W = 9.70, 6.90
FS, TS, DPI = 9, 18, 300

# Colour semantics (Yi Yu, 10 December 2026): SWEB in NEJM red, ET forcing blue, observations as black lines,
# supporting variable (precipitation) green, probe range light grey.
COLOURS = dict(sweb="#BC3C29", forcing="#0072B5", observed="#000000", precipitation="#20854E",
               band="#D9D9D9", bound="#9A9A9A", missing="#E5E5E5", divider="#4D4D4D")
ALPHA = 0.60
# Density ramp of the hexagon plots: tints and shades of the NEJM blue, light for few days and dark for many.
DENSITY_COLOURS = ("#D6E6F2", "#9CC7E0", "#0072B5", "#00395B")
HEX_GRID = 34
# Soil-moisture colours of the repository heatmap (plot_heatmap, "esa_soil"), dry to wet.
SOIL_COLOURS = ("#A0522D", "#CD853F", "#F4A460", "#F5DEB3", "#98FB98", "#87CEEB", "#4682B4", "#191970")
LAYER_EDGES_MM = (0.0, 50.0, 150.0, 300.0, 600.0, 1000.0)
MONTH_NAMES = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June", 7: "July",
               8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}
# Unicode superscripts keep the units in the page font; a glyph that the font lacks comes from the fallback.
UNIT_SM = "m³ m⁻³"
UNIT_FLUX = "mm day⁻¹"


def _pyplot():
    """Import matplotlib with the page font and a fallback font for glyphs that it lacks."""
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # A font file with an unusual weight name makes every lookup print a notice; errors still show.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Arial", "Liberation Sans", "Arimo", "DejaVu Sans") if name in available), "DejaVu Sans")
    # Arial has no superscript minus; matplotlib takes a missing glyph from the next family of the list.
    family = [font] if font == "DejaVu Sans" else [font, "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family, "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "savefig.bbox": None})
    return plt, font


def operator_layer(operator):
    """Return 1 to 5 for a soil operator on one model layer, "et" for a flux, "other" for another interval.

    Operators of another interval are scored in the package tables and are not drawn in the overview.
    """
    if operator["interval_mm"] is None:
        return "et"
    if operator["units"] != "m3 m-3":
        return None
    if operator.get("layer") in (1, 2, 3, 4, 5):
        return int(operator["layer"])
    for layer in range(1, 6):
        if list(operator["interval_mm"]) == [LAYER_EDGES_MM[layer - 1], LAYER_EDGES_MM[layer]]:
            return layer
    return "other"


def read_package(package, maps_dir=None):
    """Read the evaluation records of one site package.

    ``maps_dir`` names a folder with ``map_metadata.json`` and ``maps_<year>.npz`` that replace the maps of the
    package (for example maps recomputed for another storage depth).
    """
    package = Path(package)
    data = package / "evaluation"
    maps_dir = Path(maps_dir) if maps_dir is not None else data
    evaluation = json.loads((data / "observation_evaluation.json").read_text())
    frame = pd.read_csv(data / "point_series.csv", index_col=0, parse_dates=True, float_precision="round_trip")
    for column in ("continuous_trajectory_valid", "paired_valid"):
        frame[column] = frame[column].astype(str).eq("True")
    pairs = pd.read_csv(data / "observation_pairs.csv.gz", parse_dates=["date"], float_precision="round_trip")
    table = data / "observation_metrics.csv"
    maps_meta = json.loads((maps_dir / "map_metadata.json").read_text())
    return dict(
        metadata=json.loads((package / "metadata.json").read_text()), evaluation=evaluation, frame=frame,
        pairs=pairs[pairs.qc.eq("clean")].copy(),
        scores=pd.read_csv(table) if table.exists() else None,
        point=json.loads((data / "point_operator.json").read_text()),
        hydraulics=json.loads((data / "hydraulics.json").read_text()),
        maps=dict(np.load(maps_dir / f"maps_{maps_meta['year']}.npz")), maps_meta=maps_meta)


def check_scores(pairs, scores, tolerance=1e-9):
    """Recompute the score of every probe and phase from the exported pairs and compare with the package table."""
    if scores is None:
        return 0
    checked = 0
    table = scores[scores.qc.eq("clean")]
    for (operator_id, phase), sample in pairs.groupby(["operator_id", "phase"]):
        for model in ("default", "SSEBop_ET_forcing"):
            row = table[table.operator_id.eq(operator_id) & table.phase.eq(phase) & table.model.eq(model)]
            if row.empty or model not in sample or not np.isfinite(sample[model]).any():
                continue
            result = metrics(sample[model], sample.observed)
            stored = row.iloc[0]
            if int(stored.n) != result["n"]:
                raise ValueError(f"Pair count differs from the package table: {operator_id} {phase} {model}")
            if result["pearson_r"] is not None and np.isfinite(stored.pearson_r) \
                    and abs(result["pearson_r"] - stored.pearson_r) > tolerance:
                raise ValueError(f"Correlation differs from the package table: {operator_id} {phase} {model}")
            checked += 1
    return checked


def group_statistics(sample, column):
    """Pearson R of each probe on its own pairs; one probe gives R and N, several give the median R."""
    rows = []
    for operator_id, probe in sample.groupby("operator_id"):
        result = metrics(probe[column], probe.observed)
        rows.append(dict(operator_id=operator_id, n=result["n"], r=result["pearson_r"]))
    defined = [row["r"] for row in rows if row["r"] is not None and row["n"] > 2]
    pairs = int((np.isfinite(sample[column]) & np.isfinite(sample.observed)).sum())
    return dict(probes=len(rows), probes_with_r=len(defined), pairs=pairs,
                r=float(np.median(defined)) if defined else None)


def statistic_text(stat):
    if stat["pairs"] == 0:
        return ""
    r = "NA" if stat["r"] is None else f"{stat['r']:.2f}"
    if stat["probes"] == 1:
        return f"R = {r} (N = {stat['pairs']:,})"
    return f"median R = {r} ({stat['probes']} probes)"


def plot_observed(ax, days, values, index, **style):
    """Draw daily observations as a line that breaks at missing days.

    A day without an observed neighbour would vanish from a line, so it is added as a dot.
    """
    series = pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(days)).groupby(level=0).median().reindex(index)
    ax.plot(index, series, **style)
    finite = series.notna().to_numpy()
    alone = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
    if alone.any():
        ax.scatter(index[alone], series[alone], s=1.6, c=style.get("color"), linewidths=0,
                   zorder=style.get("zorder", 3), rasterized=True)
    return series


def nice_upper(value, steps=(1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)):
    """Smallest round number at or above value."""
    if not np.isfinite(value) or value <= 0:
        return 1.0
    power = 10 ** np.floor(np.log10(value))
    return float(next(step * power for step in steps if step * power >= value - 1e-12))


def render_site_overview(package, output_dir, *, formats=("png", "pdf"), dpi=DPI, maps_dir=None):
    """Draw the overview figure of one site package and return the plotted statistics."""
    plt, font = _pyplot()
    import matplotlib.dates as mdates
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from matplotlib.text import Text

    site = read_package(package, maps_dir)
    frame, pairs, evaluation = site["frame"], site["pairs"], site["evaluation"]
    metadata, hydraulics, point = site["metadata"], site["hydraulics"], site["point"]
    checked = check_scores(pairs, site["scores"])
    windows = evaluation["windows"]
    start, last_day = frame.index[0], frame.index[-1]
    end = last_day + pd.Timedelta(days=1)
    analysis_start = pd.Timestamp(windows["development"][0])
    holdout_start = pd.Timestamp(windows["evaluation"][0])
    groups = {operator["operator_id"]: operator_layer(operator) for operator in evaluation["operators"]}
    pairs = pairs[pairs.operator_id.map(groups).notna()].copy()
    pairs["group"] = pairs.operator_id.map(groups)

    fig = plt.figure(figsize=(PAGE_W, PAGE_H))

    def axes(left, top, width, height, **kwargs):
        return fig.add_axes([left / PAGE_W, (PAGE_H - top - height) / PAGE_H, width / PAGE_W, height / PAGE_H], **kwargs)

    def page_text(left, top, text, **kwargs):
        return fig.text(left / PAGE_W, (PAGE_H - top) / PAGE_H, text, **{"va": "top", "ha": "left", "fontsize": FS, **kwargs})

    def tag(ax, text):
        # Panel names sit above the panel, so that they never cover data.
        ax.set_title(text, loc="left", pad=3)

    def time_axis(ax, labels=False):
        ax.set_xlim(start, last_day)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for boundary in (analysis_start, holdout_start):
            ax.axvline(boundary, color=COLOURS["divider"], lw=0.6, zorder=5)
        if not labels:
            ax.tick_params(labelbottom=False)

    # Title and site facts.
    latitude, longitude = point["latitude"], point["longitude"]
    # Some FLUXNET records carry no network name; the title then holds the site and the source only.
    network = str(metadata.get("network") or "").strip()
    if metadata["source"] == "ISMN":
        title = " · ".join([f"{network} {metadata['site_id']}".strip(), "ISMN"])
    else:
        title = " · ".join(part for part in (str(metadata["site_id"]), network, str(metadata["source"])) if part)
    page_text(LEFT_X - 0.55, 0.22, title, fontsize=TS)
    pixel = "centre pixel (station outside the accepted support; diagnostics only)" if point.get("diagnostic_only") \
        else "station pixel of the 30 m grid"
    facts = (f"{abs(latitude):.4f}°{'S' if latitude < 0 else 'N'}, {abs(longitude):.4f}°{'W' if longitude < 0 else 'E'}"
             f" · {pixel} · simulation {frame.index[0]:%Y}–{frame.index[-1]:%Y}"
             f" · PySWEB {str(metadata.get('implementation_commit', ''))[:7]}")
    page_text(LEFT_X - 0.55, 0.62, facts)

    # (a) Soil-moisture profile with the scoring phases above it.
    band = axes(LEFT_X, 1.06, LEFT_W, 0.24)
    band.set_xlim(start, last_day)
    band.set_ylim(0, 1)
    band.axis("off")
    for label, low, high in (("Initialisation", start, analysis_start), ("Development", analysis_start, holdout_start),
                             ("Evaluation", holdout_start, end)):
        if low < high:
            band.axvspan(low, high, ymin=0.0, ymax=1.0, facecolor="#F2F2F2", edgecolor="white", lw=1.5)
            last = high - pd.Timedelta(days=1)
            years = f"{low:%Y}" if low.year == last.year else f"{low:%Y}–{last:%Y}"
            # The years are added where the cell is wide enough for them (about 0.07 inch per character).
            text = f"{label}, {years}"
            room = LEFT_W * (high - low) / (end - start)
            band.text(low + (high - low) / 2, 0.5, text if 0.07 * len(text) < room else label,
                      ha="center", va="center", fontsize=FS)
    page_text(LEFT_X, 0.86, "(a) Soil moisture profile")
    profile = axes(LEFT_X, 1.30, LEFT_W, 1.90)
    states = np.vstack([frame[f"start_layer_{k}"].where(frame.continuous_trajectory_valid).to_numpy(float) for k in range(1, 6)])
    soil_cmap = LinearSegmentedColormap.from_list("sweb_soil", SOIL_COLOURS).with_extremes(bad=COLOURS["missing"])
    soil_max = max(0.5, float(np.ceil(max(hydraulics["porosity"]) * 20) / 20))
    time_edges = mdates.date2num(pd.date_range(frame.index[0], periods=len(frame) + 1, freq="D"))
    mesh = profile.pcolormesh(time_edges, np.array(LAYER_EDGES_MM), np.ma.masked_invalid(states), cmap=soil_cmap,
                              vmin=0, vmax=soil_max, shading="flat", rasterized=True)
    profile.set_ylim(LAYER_EDGES_MM[-1], 0)
    # The first layer is too thin for two labels; its lower edge keeps a tick without a label.
    profile.set_yticks(LAYER_EDGES_MM)
    profile.set_yticklabels(["0", "", "150", "300", "600", "1000"])
    profile.set_ylabel("Depth (mm)")
    profile.xaxis_date()
    time_axis(profile)
    colourbar = fig.colorbar(mesh, cax=axes(LEFT_X + LEFT_W + 0.10, 1.30, 0.13, 1.90))
    colourbar.set_label(f"Soil moisture, θ ({UNIT_SM})")
    colourbar.outline.set_linewidth(0.6)

    # (b) ET and precipitation.
    flux = axes(LEFT_X, 3.46, LEFT_W, 1.35)
    valid = frame.paired_valid
    forcing = frame.et_forcing_aligned.where(valid)
    realised = frame.actual_et_aligned.where(valid)
    tower = pairs[pairs.group.eq("et")]
    flux_values = np.concatenate([forcing.to_numpy(float), realised.to_numpy(float), tower.observed.to_numpy(float)])
    flux_top = nice_upper(np.nanpercentile(flux_values, 99.9) if np.isfinite(flux_values).any() else 1.0)
    # Tower ET can be slightly negative; the axis then starts below zero so that no matched day is hidden.
    flux_min = float(np.nanmin(tower.observed)) if len(tower) else 0.0
    flux_low = -nice_upper(-flux_min) if flux_min < 0 else 0.0
    flux.plot(frame.index, forcing, color=COLOURS["forcing"], lw=0.6, zorder=2)
    if len(tower):
        plot_observed(flux, tower.date, tower.observed, frame.index, color=COLOURS["observed"], lw=0.7, zorder=3)
    flux.plot(frame.index, realised, color=COLOURS["sweb"], lw=0.7, zorder=4)
    # The precipitation bars hang from the top of the panel; the ET scale leaves them the upper third
    # on all but the most extreme days, and its ticks cover the whole axis.
    flux.set_ylim(flux_low, flux_top * 1.55)
    flux.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 4, 5, 10]))
    flux.set_ylabel(f"ET ({UNIT_FLUX})")
    time_axis(flux)
    rain = flux.twinx()
    precipitation = frame.precipitation.to_numpy(float)
    rain_top = nice_upper(np.nanmax(precipitation) if np.isfinite(precipitation).any() else 1.0)
    rain.vlines(frame.index, 0, precipitation, color=COLOURS["precipitation"], alpha=ALPHA, lw=0.5, zorder=1, rasterized=True)
    rain.set_ylim(rain_top * 3.0, 0)
    rain.set_yticks([0, rain_top / 2, rain_top])
    rain.spines["right"].set_visible(True)
    rain.set_ylabel(f"Precipitation\n({UNIT_FLUX})")
    rain.set_xlim(start, last_day)
    tag(flux, "(b) ET and precipitation")

    # (c) to (g) The five model layers against the probes of the same layer.
    soil = pairs[pairs.group.isin([1, 2, 3, 4, 5])]
    soil_top = max(hydraulics["porosity"]) + 0.02
    if len(soil) and np.isfinite(soil.observed).any():
        soil_top = max(soil_top, float(np.nanmax(soil.observed)) + 0.02)
    soil_top = float(np.ceil(soil_top * 20) / 20)
    has_band = False
    layer_axes = []
    layer_observed = {}
    for layer in range(1, 6):
        ax = axes(LEFT_X, 5.07 + (layer - 1) * 1.31, LEFT_W, 1.05)
        layer_axes.append(ax)
        for bound in (hydraulics["porosity"][layer - 1], hydraulics["wilting_point"][layer - 1]):
            ax.axhline(bound, color=COLOURS["bound"], lw=0.6, zorder=1)
        sample = soil[soil.group.eq(layer)]
        layer_observed[layer] = pd.Series(np.nan, index=frame.index)
        if sample.operator_id.nunique() > 1:
            # Several probes in one layer: daily median as a line, daily range as a band.
            daily = sample.groupby("date")["observed"].agg(["min", "max", "count"])
            full = daily.reindex(frame.index)
            ax.fill_between(full.index, full["min"], full["max"], where=full["count"].gt(1).to_numpy(),
                            color=COLOURS["band"], lw=0, zorder=2, rasterized=True)
            has_band = has_band or bool(full["count"].gt(1).any())
        if len(sample):
            layer_observed[layer] = plot_observed(ax, sample.date, sample.observed, frame.index,
                                                  color=COLOURS["observed"], lw=0.8, zorder=3)
        ax.plot(frame.index, frame[f"aligned_layer_{layer}"].where(valid), color=COLOURS["sweb"], lw=0.8, zorder=4)
        ax.set_ylim(0, soil_top)
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_ylabel(f"θ ({UNIT_SM})")
        time_axis(ax, labels=layer == 5)
        probes = sample.operator_id.nunique()
        note = "no probe" if probes == 0 else ("1 probe" if probes == 1 else f"{probes} probes")
        tag(ax, f"({chr(98 + layer)}) Layer {layer}, {LAYER_EDGES_MM[layer - 1] / 10:g}–{LAYER_EDGES_MM[layer] / 10:g} cm · {note}")
    fig.align_ylabels([profile, flux, *layer_axes])

    handles = [Line2D([], [], color=COLOURS["sweb"], lw=2.2, label="SWEB"),
               Line2D([], [], color=COLOURS["forcing"], lw=2.2, label="SSEBop ET forcing")]
    # A legend key appears only when the figure holds the corresponding mark.
    if len(tower) or len(soil):
        handles.append(Line2D([], [], color=COLOURS["observed"], lw=2.2, label="Observation"))
    if has_band:
        handles.append(Patch(facecolor=COLOURS["band"], edgecolor="none", label="Range of probes"))
    handles += [Patch(facecolor=COLOURS["precipitation"], alpha=ALPHA, edgecolor="none", label="Precipitation"),
                Line2D([], [], color=COLOURS["bound"], lw=1.4, label="Porosity and wilting point")]
    fig.legend(handles=handles, ncol=len(handles), loc="center", frameon=False, handlelength=2.0, columnspacing=1.6,
               bbox_to_anchor=((LEFT_X + LEFT_W / 2) / PAGE_W, (PAGE_H - 11.80) / PAGE_H))

    # Root-zone soil moisture (0-100 cm): thickness-weighted mean of the five layers, for the model and for the
    # observations (daily median of the probes of each layer), on the days with an observation in every layer.
    weights = np.diff(LAYER_EDGES_MM) / LAYER_EDGES_MM[-1]
    observed_layers = pd.DataFrame({k: layer_observed[k] for k in range(1, 6)})
    model_layers = pd.DataFrame({k: frame[f"aligned_layer_{k}"].where(valid) for k in range(1, 6)})
    complete = observed_layers.notna().all(axis=1) & model_layers.notna().all(axis=1)
    root_zone = pd.DataFrame(dict(observed=(observed_layers * weights).sum(axis=1), default=(model_layers * weights).sum(axis=1),
                                  operator_id="root_zone"))[complete]

    # (h) to (o) Hexagon density plots of model against observation.
    panel, gap = 1.42, (RIGHT_W - 4 * 1.42) / 3
    flux_limits = [flux_low, nice_upper(np.nanmax(np.concatenate([tower.observed, tower.default, tower.SSEBop_ET_forcing]))
                                        if len(tower) else flux_top)]
    density_cmap = LinearSegmentedColormap.from_list("sweb_density", DENSITY_COLOURS)
    # Colour is the number of matched days in a hexagon relative to the fullest hexagon of the panel, on a
    # square-root scale: the core of a cloud is dark and its sparse outskirts stay visible in a light tone.
    density_norm = PowerNorm(0.5, vmin=0, vmax=1)
    slots = [("ET, SWEB", tower, "default", flux_limits, UNIT_FLUX, "et"),
             ("ET, forcing", tower, "SSEBop_ET_forcing", flux_limits, UNIT_FLUX, "et_forcing")]
    slots += [(f"θ, {LAYER_EDGES_MM[k - 1] / 10:g}–{LAYER_EDGES_MM[k] / 10:g} cm", soil[soil.group.eq(k)], "default",
               [0.0, soil_top], UNIT_SM, f"layer_{k}") for k in range(1, 6)]
    slots.append(("RZSM, 0–1 m", root_zone, "default", [0.0, soil_top], UNIT_SM, "rzsm"))
    statistics = []
    for index, (name, sample, column, limits, unit, key) in enumerate(slots):
        row, col = divmod(index, 4)
        ax = axes(RIGHT_X + col * (panel + gap), 1.30 + row * (panel + 0.74), panel, panel)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        ax.plot(limits, limits, color=COLOURS["bound"], lw=0.7, zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 4, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 4, 5, 10]))
        keep = sample[np.isfinite(sample[column]) & np.isfinite(sample.observed)] if len(sample) else sample
        stat = group_statistics(keep, column) if len(keep) else dict(probes=0, probes_with_r=0, pairs=0, r=None)
        statistics.append(dict(panel=key, **stat))
        # The statistic is the second line of the panel name, above the axes, so that it never covers a hexagon.
        ax.set_title(f"({chr(104 + index)}) {name} ({unit})" + (f"\n{statistic_text(stat)}" if len(keep) else ""),
                     loc="left", pad=4)
        if len(keep):
            x, y = keep.observed.to_numpy(float), keep[column].to_numpy(float)
            hexes = ax.hexbin(x, y, gridsize=HEX_GRID, extent=(*limits, *limits), mincnt=1, cmap=density_cmap,
                              linewidths=0.2, edgecolors="face", zorder=2)
            counts = np.asarray(hexes.get_array(), dtype=float)
            hexes.set_array(counts / counts.max())
            hexes.set_norm(density_norm)
        else:
            ax.text(0.5, 0.5, "No observation", transform=ax.transAxes, va="center", ha="center", fontsize=FS,
                    color=COLOURS["bound"])
        if row == 1:
            ax.set_xlabel("Observation")
        if col == 0:
            ax.set_ylabel("Model")
    density_bar = fig.colorbar(ScalarMappable(norm=density_norm, cmap=density_cmap),
                               cax=axes(RIGHT_X + (RIGHT_W - 3.0) / 2, 5.37, 3.0, 0.10), orientation="horizontal")
    density_bar.set_label("Matched days per hexagon, relative to the fullest hexagon of the panel")
    density_bar.set_ticks([0, 0.1, 0.25, 0.5, 1])
    density_bar.set_ticklabels(["0", "0.1", "0.25", "0.5", "1"])
    density_bar.outline.set_linewidth(0.6)

    # (p) to (r) Monthly maps: ET forcing, realised ET and storage.
    maps, meta = site["maps"], site["maps_meta"]
    months = [int(m) for m in maps["months"]]
    label_w, gutter = 0.32, 0.07
    chip = (RIGHT_W - label_w - 3 * gutter) / 4
    extent = meta["extent_km"]
    inside = extent[0] <= 0 <= extent[1] and extent[2] <= 0 <= extent[3]
    flux_maps = np.concatenate([maps["et_forcing"].ravel(), maps["actual_et"].ravel()])
    flux_map_top = nice_upper(np.nanpercentile(flux_maps, 99)) if np.isfinite(flux_maps).any() else 1.0
    storage = maps["storage"]
    if np.isfinite(storage).any():
        low, high = np.nanpercentile(storage, [1, 99])
        step = nice_upper(max(high - low, 1e-6) / 4)
        storage_limits = [float(np.floor(low / step) * step), float(np.ceil(high / step) * step)]
    else:
        storage_limits = [0.0, 1.0]
    depth = meta.get("storage_depth_mm", [0, 1000])
    # ET maps use the Spectral ramp (low red, high blue); storage uses the ramp of the profile in panel (a).
    flux_cmap = plt.get_cmap("Spectral").with_extremes(bad=COLOURS["missing"])
    rows = [("(p) ET forcing", "et_forcing", [0.0, flux_map_top], 6.20, flux_cmap),
            ("(q) Realised ET", "actual_et", [0.0, flux_map_top], 6.20 + chip + gutter, flux_cmap),
            ("(r) Storage", "storage", storage_limits, 6.20 + 2 * (chip + gutter) + 0.62, soil_cmap)]
    images = {}
    for label, variable, limits, top, map_cmap in rows:
        for col, month in enumerate(months):
            ax = axes(RIGHT_X + label_w + col * (chip + gutter), top, chip, chip)
            images[variable] = ax.imshow(maps[variable][col], origin="upper", extent=extent, vmin=limits[0], vmax=limits[1],
                                         cmap=map_cmap, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.6)
            if inside:
                ax.plot(0, 0, marker="+", color="black", ms=9, mew=2.6)
                ax.plot(0, 0, marker="+", color="white", ms=8, mew=1.2)
            if variable == "et_forcing":
                ax.set_title(MONTH_NAMES[month], fontsize=FS, pad=4)
            if col == 0:
                ax.set_ylabel(label, labelpad=5)
            if variable == "et_forcing" and col == 0:
                # Scale bar of 1 km in the lower left corner of the first chip.
                x0, y0 = extent[0] + 0.25, extent[2] + 0.35
                ax.plot([x0, x0 + 1], [y0, y0], color="white", lw=3.2, solid_capstyle="butt")
                ax.plot([x0, x0 + 1], [y0, y0], color="black", lw=1.6, solid_capstyle="butt")
                ax.text(x0 + 0.5, y0 + 0.18, "1 km", ha="center", va="bottom", fontsize=FS,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.0))
    bar_left, bar_w = RIGHT_X + label_w + (RIGHT_W - label_w - 3.6) / 2, 3.6
    flux_bar = fig.colorbar(images["actual_et"], cax=axes(bar_left, 6.20 + 2 * chip + gutter + 0.10, bar_w, 0.10),
                            orientation="horizontal", extend="max")
    flux_bar.set_label(f"Monthly mean ET, {meta['year']} ({UNIT_FLUX})", labelpad=2)
    storage_bar = fig.colorbar(images["storage"], cax=axes(bar_left, 6.20 + 3 * chip + 2 * gutter + 0.62 + 0.10, bar_w, 0.10),
                               orientation="horizontal", extend="both")
    storage_bar.set_label(f"Monthly mean storage, {depth[0] / 10:g}–{depth[1] / 10:g} cm, {meta['year']} (mm)", labelpad=2)
    for bar in (flux_bar, storage_bar):
        bar.outline.set_linewidth(0.6)
        bar.ax.xaxis.set_major_locator(MaxNLocator(5))

    last_analysis = pd.Timestamp(windows["evaluation"][1])
    footer = ("Observations are the matched station records of the primary quality class. With several probes in one layer, "
              "the time series show their daily median and range.\n"
              f"R is the Pearson correlation of each probe over {analysis_start:%Y}–{last_analysis:%Y} (N: matched days); "
              "with several probes, the median across probes. RZSM: thickness-weighted mean of\n"
              "the five layers on days with an observation in every layer. "
              "Map colour scales end at the 99th percentile (storage: 1st and 99th percentiles); cross: station.")
    page_text(LEFT_X - 0.55, 12.02, footer)

    # No text may leave the page.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    undrawn.update((tick.label1, tick.label2))
    for item in fig.findobj(Text):
        if item not in undrawn and item.get_visible() and item.get_text().strip():
            box = item.get_window_extent(renderer)
            if box.width and box.height and (box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1):
                raise ValueError(f"Text outside the page: {item.get_text()!r}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = metadata.get("site_key") or Path(package).name
    written = []
    for suffix in formats:
        path = output_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        written.append(str(path))
    plt.close(fig)
    return dict(site_key=stem, font=font, files=written, checked_scores=checked, statistics=statistics,
                analysis=[f"{analysis_start:%Y-%m-%d}", f"{last_analysis:%Y-%m-%d}"])


def collection_packages(root):
    """Delivered site packages of a collection: <root>/<source>/<region>/<site> with a complete evaluation folder.

    A site folder without the evaluation records (a site that was planned and never delivered) is left out.
    """
    root = Path(root)
    needed = ("point_series.csv", "observation_pairs.csv.gz", "observation_evaluation.json", "map_metadata.json")
    return sorted(p.parent for p in root.glob("*/*/*/evaluation")
                  if not p.relative_to(root).parts[0].startswith("_") and all((p / name).exists() for name in needed))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the all-in-one overview figure of delivered site packages.")
    parser.add_argument("--package", action="append", default=[], help="Site package folder (repeatable).")
    parser.add_argument("--collection", help="Collection root; every site package below it is rendered.")
    parser.add_argument("--site", action="append", default=[], help="With --collection: site key to render (repeatable).")
    parser.add_argument("--output-dir", help="Folder for the figures (default: <collection>/Figures).")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--skip-existing", action="store_true", help="Leave a site whose figures already exist.")
    parser.add_argument("--maps-root", help="Folder with one subfolder per site key holding replacement map files.")
    args = parser.parse_args(argv)
    packages = [Path(p) for p in args.package]
    if args.collection:
        packages += collection_packages(args.collection)
    if not packages:
        parser.error("Give --package or --collection.")
    output = Path(args.output_dir) if args.output_dir else Path(args.collection) / "Figures"
    rows, failures = [], []
    for package in packages:
        key = json.loads((package / "metadata.json").read_text()).get("site_key", package.name)
        if args.site and key not in args.site:
            continue
        if args.skip_existing and all((output / f"{key}.{suffix}").exists() for suffix in args.formats):
            continue
        try:
            replacement = Path(args.maps_root) / key if args.maps_root else None
            result = render_site_overview(package, output, formats=tuple(args.formats),
                                          maps_dir=replacement if replacement is not None and replacement.exists() else None)
        except Exception as problem:  # one site must not stop a collection; the reason is listed at the end
            failures.append((key, f"{type(problem).__name__}: {problem}"))
            print(f"FAILED {key}: {type(problem).__name__}: {problem}", flush=True)
            continue
        for stat in result["statistics"]:
            rows.append(dict(site_key=key, **stat))
        print(f"{key}: {len(result['files'])} files, {result['checked_scores']} scores checked", flush=True)
    if args.collection and rows:
        index = output / "site_overview_index.csv"
        table = pd.DataFrame(rows)
        if index.exists() and (args.site or args.skip_existing):
            earlier = pd.read_csv(index)
            table = pd.concat([earlier[~earlier.site_key.isin(table.site_key.unique())], table])
        table.sort_values(["site_key", "panel"]).to_csv(index, index=False)
    print(f"rendered {len({r['site_key'] for r in rows})} sites, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
