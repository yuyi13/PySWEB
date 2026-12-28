"""
Script: tutorial_figures.py
Objective: Draw the figures of the tutorials from the output files of the model.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: Output NetCDF files of `pysweb swb-run` and daily series of the tutorials.
Outputs: PNG figures in the output folder of a tutorial.
Usage: import tutorial_figures  (imported by the tutorial scripts)
Dependencies: matplotlib, numpy, pandas, xarray; pysweb
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# NEJM colours. The model is drawn in red and rain in blue.
RED, BLUE, ORANGE, GREEN, PURPLE, SLATE = "#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD"
# Soil layers from the surface downward: one hue, light to dark.
LAYER_COLOURS = ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#084594"]
FILL_ALPHA = 0.60
# One size for all ordinary text. The figures are 7.5 inches wide, so the text
# stays readable when a page shows them at the width of its text.
FONT_SIZE = 10
PANEL_LABEL_SIZE = 14
WIDTH = 7.5
# Left margin as a share of the width: room for an axis title of 2 lines.
LEFT = 0.125
DPI = 300


def matplotlib_is_available() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": "Arial" if "Arial" in installed else "DejaVu Sans",
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def daily_means(output: Path) -> pd.DataFrame:
    """Daily means over the grid of every variable with a time dimension."""
    with xr.open_dataset(output) as dataset:
        spatial = [dim for dim in dataset.dims if dim != "time"]
        frame = dataset.drop_vars("spatial_ref", errors="ignore").mean(spatial).to_dataframe()
    frame.index = pd.DatetimeIndex(frame.index).normalize()
    return frame


def layer_table(frame: pd.DataFrame) -> pd.DataFrame:
    """The soil moisture of the layers, ordered from the surface downward."""
    names = sorted(
        (name for name in frame.columns if name.startswith("rzsm_layer_")),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    return frame[names]


def layer_names(layer_bottoms_mm) -> list[str]:
    """Depth ranges of the layers in centimetres, for example 0-5 cm."""
    edges = [0.0, *layer_bottoms_mm]
    return [f"{edges[i] / 10:g}\u2013{edges[i + 1] / 10:g} cm" for i in range(len(layer_bottoms_mm))]


def storage(frame: pd.DataFrame, layer_bottoms_mm) -> pd.Series:
    """Water held in the column in mm: the soil moisture of each layer times its thickness."""
    thickness = np.diff([0.0, *layer_bottoms_mm])
    return (layer_table(frame) * thickness).sum(axis=1)


def draw_panels(panels, figure: Path, panel_height: float = 1.7, shared_legend: bool = False) -> Path:
    """Stacked panels over one time axis, each with its legend below it.

    With `shared_legend`, the panels show the same series in the same colours,
    and one legend below the last panel serves them all.

    A panel is a dictionary with `label` (the y axis with its unit) and any of
    `bars`, `lines` and `fills`. Bars and lines are lists of (name, series,
    colour); a fill is (name, lower series, upper series, colour).
    """
    plt = _style()
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    count = len(panels)
    fig, axes = plt.subplots(count, 1, figsize=(WIDTH, panel_height * count + 0.35), sharex=True, squeeze=False)
    fig.subplots_adjust(left=LEFT, right=0.985, top=1 - 0.30 / fig.get_figheight(),
                        bottom=0.92 / fig.get_figheight(), hspace=0.30 if shared_legend else 0.58)
    shared = {}
    for index, (axis, panel) in enumerate(zip(axes[:, 0], panels)):
        handles = []
        for name, series, colour in panel.get("bars", []):
            axis.bar(series.index, series.to_numpy(), width=1.0, color=colour, alpha=FILL_ALPHA, linewidth=0)
            handles.append(Patch(facecolor=colour, alpha=FILL_ALPHA, label=name))
        for name, lower, upper, colour in panel.get("fills", []):
            axis.fill_between(lower.index, lower.to_numpy(), upper.to_numpy(), color=colour, alpha=0.30, linewidth=0)
            handles.append(Patch(facecolor=colour, alpha=0.30, label=name))
        for name, series, colour in panel.get("lines", []):
            axis.plot(series.index, series.to_numpy(), color=colour, linewidth=1.5)
            handles.append(Line2D([], [], color=colour, linewidth=3.0, label=name))
        axis.set_ylabel(panel["label"])
        axis.margins(x=0)
        if panel.get("zero", True):
            axis.set_ylim(bottom=0)
        # The panel label sits outside the panel, at its upper left corner.
        axis.annotate(
            f"({chr(97 + index)})", xy=(0, 1), xycoords="axes fraction", xytext=(-(LEFT * WIDTH * 72 - 4), 6),
            textcoords="offset points", fontsize=PANEL_LABEL_SIZE, va="bottom", ha="left",
        )
        if shared_legend:
            # Keep the first key of every name; the last panel draws them all.
            for handle in handles:
                shared.setdefault(handle.get_label(), handle)
            if index < count - 1:
                continue
            handles = list(shared.values())
        # The legend sits a fixed distance below its panel: below the tick
        # labels and the year of the last panel, close under the others.
        height = axis.get_position().height * fig.get_figheight()
        axis.legend(
            handles=handles, loc="upper center",
            bbox_to_anchor=(0.5, -(0.50 if index == count - 1 else 0.14) / height),
            ncol=len(handles), frameon=False, handlelength=1.8, columnspacing=1.4, handletextpad=0.5,
        )
    last = axes[-1, 0]
    span = (panels[0].get("bars") or panels[0].get("lines"))[0][1].index
    if (span[-1] - span[0]).days > 120:
        last.xaxis.set_major_locator(mdates.MonthLocator())
        last.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    else:
        last.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        last.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    last.set_xlabel(str(span[0].year))
    fig.align_ylabels(axes[:, 0])
    fig.savefig(figure, dpi=DPI)
    plt.close(fig)
    return figure


def draw_water_balance(output: Path, figure: Path, layer_bottoms_mm) -> Path:
    """Rain, requested and supplied ET, and the soil moisture of every layer of one run."""
    frame = daily_means(output)
    requested = frame["requested_evaporation"] + frame["requested_transpiration"]
    layers = layer_table(frame)
    names = layer_names(layer_bottoms_mm)
    panels = [
        {
            "label": "Rain\n(mm day$^{-1}$)",
            "bars": [("Rain entering the soil", frame["infiltration"], BLUE)],
        },
        {
            "label": "ET\n(mm day$^{-1}$)",
            "fills": [("Unmet demand", frame["actual_et"], requested, ORANGE)],
            "lines": [("Requested ET", requested, SLATE), ("Realised ET", frame["actual_et"], RED)],
        },
        {
            "label": "Soil moisture\n(m$^{3}$ m$^{-3}$)",
            "lines": [
                (names[i], layers.iloc[:, i], LAYER_COLOURS[i % len(LAYER_COLOURS)])
                for i in range(layers.shape[1])
            ],
        },
    ]
    return draw_panels(panels, figure)


def draw_two_soils(frames: dict, figure: Path, layer_bottoms_mm) -> Path:
    """Realised ET and soil water storage of two runs that differ in their soil."""
    colours = [RED, BLUE]
    first = next(iter(frames.values()))
    requested = first["requested_evaporation"] + first["requested_transpiration"]
    depth = f"0\u2013{layer_bottoms_mm[-1] / 1000:g} m"
    panels = [
        {
            "label": "ET\n(mm day$^{-1}$)",
            "lines": [("Requested ET", requested, SLATE)]
            + [(name, frame["actual_et"], colour) for (name, frame), colour in zip(frames.items(), colours)],
        },
        {
            "label": f"Soil water,\n{depth} (mm)",
            "lines": [
                (name, storage(frame, layer_bottoms_mm), colour)
                for (name, frame), colour in zip(frames.items(), colours)
            ],
            "zero": False,
        },
    ]
    return draw_panels(panels, figure, shared_legend=True)


def draw_points(tables: dict, figure: Path, layer_bottoms_mm, layers=(2, 4)) -> Path:
    """Soil moisture of 2 layers at named points, from the tables that `pysweb point` writes."""
    colours = [RED, BLUE]
    names = layer_names(layer_bottoms_mm)
    panels = [
        {
            "label": f"Soil moisture,\n{names[layer - 1]} (m$^3$ m$^{{-3}}$)",
            "lines": [
                (name, table[f"rzsm_layer_{layer}"], colour) for (name, table), colour in zip(tables.items(), colours)
            ],
            "zero": False,
        }
        for layer in layers
    ]
    return draw_panels(panels, figure, shared_legend=True)


def draw_rain_options(frames: dict, figure: Path, layer_bottoms_mm) -> Path:
    """Cumulative rain that enters the soil, and soil water storage, under the two rain options."""
    labels = {"none": "All rain enters (none)", "smith1992": "Monthly reduction (smith1992)"}
    colours = {"none": BLUE, "smith1992": RED}
    depth = f"0\u2013{layer_bottoms_mm[-1] / 1000:g} m"
    panels = [
        {
            "label": "Cumulative\nrain (mm)",
            "lines": [(labels[option], frames[option]["infiltration"].cumsum(), colours[option]) for option in labels],
        },
        {
            "label": f"Soil water,\n{depth} (mm)",
            "lines": [
                (labels[option], storage(frames[option], layer_bottoms_mm), colours[option]) for option in labels
            ],
            "zero": False,
        },
    ]
    return draw_panels(panels, figure, shared_legend=True)
