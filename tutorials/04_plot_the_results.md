# Tutorial 4: Plot the results

The package draws the output of a run with 2 commands. `pysweb heatmap` shows the soil moisture of every layer through time with the water fluxes and the water stored in the column. `pysweb time-series` draws chosen variables as lines. Both can save the plotted values as a table. They need `matplotlib` (`python -m pip install ".[plot]"`).

```bash
python tutorials/04_plot_the_results.py
```

The script first repeats the run of [Tutorial 1](01_run_the_model.md) and then calls both commands on its output.

## Step 1: The heatmap

```bash
pysweb heatmap --sweb-path results/SWEB_RZSM_2024-01-01_2024-12-31.nc --domain-mean \
  --title "Synthetic year" --output 04_heatmap.png --csv-out 04_heatmap.csv
```

<p align="center">
  <img src="../docs/assets/figures/tutorial04_heatmap.png" width="100%" alt="Heatmap of the synthetic year: effective rainfall and ET as colour strips, soil moisture by depth and day, and soil water storage of the upper metre">
</p>

The strips (a) show the rain that enters the soil and the realised ET, each day as one colour. The heatmap (b) shows the soil moisture of the 5 layers, drawn to their thickness, and the line (c) the water stored in the upper metre.

| Option | Use |
|---|---|
| `--domain-mean` | Average over the grid. Give `--lat` and `--lon` for the nearest place on the grid |
| `--start-date`, `--end-date` | Limit the period |
| `--vmin`, `--vmax` | Range of the soil moisture colours (default 0 to 0.5 m³ m⁻³) |
| `--no-fluxes` | Leave out the 2 strips |
| `--annotations FILE` | Add study phases and events from a JSON file |
| `--output` | The ending selects the format: `.png`, or `.pdf` for a vector figure |

[`docs/heatmaps.md`](../docs/heatmaps.md) describes every option and the function behind the command.

## Step 2: Time series

```bash
pysweb time-series --sweb-path results/SWEB_RZSM_2024-01-01_2024-12-31.nc \
  --sweb-vars rzsm_layer_1 rzsm_layer_5 --title "Synthetic year" \
  --output 04_time_series.png --csv-out 04_time_series.csv
```

`--sweb-vars` names the variables to draw; without it the command draws every layer. The command averages over the grid unless `--lat` and `--lon` name a place. With `--ssebop-path` it adds the ET of the ET module of a run for a real place.

## Step 3: The tables

`--csv-out` saves the plotted values with one row per day, so that a figure can be redrawn elsewhere. The script prints the columns:

```text
04_heatmap.csv: 366 rows; columns: time, sweb_rzsm_layer_1, sweb_rzsm_layer_2, sweb_rzsm_layer_3, sweb_rzsm_layer_4, sweb_rzsm_layer_5, flux_Effective rainfall, flux_SWEB ET, soil_water_storage_mm
04_time_series.csv: 366 rows; columns: time, sweb_rzsm_layer_1, sweb_rzsm_layer_5
```

## In Python

The same figure from your own tables:

```python
from pysweb.visualisation.plot_heatmap import plot_heatmap

# layers: one column per layer in m3 m-3, from the surface downward, with daily dates as the index
# fluxes: one column per strip in mm per day
figure, axes, plotted = plot_heatmap(layers, layer_thickness_mm=[50, 100, 150, 300, 400], fluxes=fluxes)
figure.savefig("heatmap.png", dpi=300)
```
