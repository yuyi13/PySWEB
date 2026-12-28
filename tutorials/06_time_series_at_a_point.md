# Tutorial 6: Time series at a point

A station or a probe is a point, and many users want the daily series at that point and no maps. This tutorial writes the series of a run at one probe and at several named probes as tables, and plans a run for a real place that covers the point alone.

```bash
python tutorials/06_time_series_at_a_point.py
```

## Step 1: A run over a field

The script repeats the run of [Tutorial 1](01_run_the_model.md) over a field with 2 soils: the western half is the loam and the eastern half the sandy loam of [Tutorial 2](02_use_your_own_soil.md). Rain and requested ET are the same over the whole field.

## Step 2: The series at one probe

```bash
pysweb point --input results/SWEB_RZSM_2024-01-01_2024-12-31.nc \
  --lon 149.807 --lat -30.268 --output probe.csv
```

The table has one row per day and one column per daily variable of the file, under the names of the file: the soil moisture of the 5 layers (`rzsm_layer_1` to `rzsm_layer_5`, in m³ m⁻³), the water in the column (`profile_sm`, in mm), the rain and the rain that enters the soil, the requested and the realised ET with their unmet parts, and the drainage. The values are those of the square of the grid that holds the probe. Nothing is interpolated or averaged, and a point outside the grid is refused.

```text
Table: 06_probe.csv, 366 days and 49 variables
Square: row 0, column 0, centre 149.805 E -30.265 N, 384 m from the probe
```

Beside the table, `probe.csv.manifest.json` records the square that was taken (its centre, its size and the distance of the probe from the centre), the unit of every column, the values that do not change in time, such as the soil properties of a product file, and the source file with its checksum. The squares of this synthetic grid are 0.01° wide; in a product for a real place they are 30 m wide.

The command reads the output files of PySWEB that hold daily values on a grid: the output of `pysweb swb-run`, as here, and the product files `SWEB_RZSM.nc` and `SSEBop_ET.nc` of the pipeline. A variable with layers gives one column per layer (`rzsm_default_layer_1`). The fields of each Landsat scene in `SSEBop_ET.nc` are no daily values; the manifest lists them with the dates of the scenes. The same step in Python:

```python
import pysweb

pysweb.point_series.write_point_series(
    "results/SWEB_RZSM_2024-01-01_2024-12-31.nc", (149.807, -30.268), "probe.csv"
)
```

## Step 3: Several probes

A table names the probes, one per row:

```text
name,longitude,latitude
west_probe,149.807,-30.268
east_probe,149.812,-30.271
```

```bash
pysweb point --input results/SWEB_RZSM_2024-01-01_2024-12-31.nc \
  --points probes.csv --output-dir probes
```

The command writes `probes/west_probe.csv` and `probes/east_probe.csv`. It finds the square of every probe first, so a probe outside the grid stops the call before any table is written. The 2 probes lie on the 2 soils of the field:

| Probe | Soil | Realised ET (mm) | Mean soil moisture, 5–15 cm (m³ m⁻³) | Driest day, 5–15 cm (m³ m⁻³) |
|---|---|---|---|---|
| `west_probe` | Loam | 506.4 | 0.239 | 0.071 |
| `east_probe` | Sandy loam | 483.5 | 0.164 | 0.036 |

<p align="center">
  <img src="../docs/assets/figures/tutorial06_time_series_at_a_point.png" width="100%" alt="Daily soil moisture at 2 probes of a synthetic field, at 5 to 15 cm and at 30 to 60 cm: the probe on the loam stays wetter than the probe on the sandy loam">
  <br><em>Soil moisture at the 2 probes, at 5–15 cm (a) and at 30–60 cm (b), drawn from the 2 tables.</em>
</p>

## Step 4: A run at a point for a real place

Where the series at one place is all that is wanted, the run itself can cover that place alone. The template [`pipeline/global/point.toml`](../pipeline/global/point.toml) names a point in place of a centre and a size:

```toml
[run]
point = [149.88, -30.26]     # Longitude and latitude of the station or the probe.
```

The run then covers the one 30 m square of the Landsat grid that holds the point, and it writes the table `products/point_series.csv` beside the 2 product files. The script sets a point in a copy of the template and checks the plan with a dry run, which writes no file and contacts no server:

```text
Configuration: my_probe.toml
Area of the run: 1 x 1 square of 30 m around the point
Product: SSEBop_ET.nc
Product: SWEB_RZSM.nc
Product: point_series.csv
Rain: GSMaP, all of it enters the soil
Dry bound: aridity rule, from the Global Aridity Index in the square that holds the point
```

The last 2 lines are the settings of the run. The rain is that of GSMaP, and at a point all of it enters the soil, where a run over an area reduces the monthly rain. The dry bound of the upper soil follows the aridity of the place: the run reads the Global Aridity Index in the square of that product that holds the point. Up to an aridity index of 0.4 the upper soil dries to half its wilting point, from an index of 0.5 to its wilting point, with a straight line between. The marked lines of the template change the rain rule, the rain product and the dry bound: `aridity_index = 0.32` states your own index, and `dry_bound = "gssm1km"` takes the bound from the surface soil moisture of GSSM1km in the square of that product that holds the point.

A run at a point saves the soil water balance, the product files and the disk space of all other squares. It does not shorten the ET stage: that stage reads the Landsat scenes over a margin of 14.4 km around the point, as for a square, because the cold reference of each scene comes from the neighbourhood. [`pipeline/global/README.md`](../pipeline/global/README.md#a-run-at-a-point) states what has been tested with real data.

## Which way to choose

| You have | Use |
|---|---|
| Product files of a run over an area, and one or several probes inside it | `pysweb point` on the product files |
| One station or probe, and no need for maps | `point` in the configuration of the run |

Under one dry bound, a square gives the same series in a run at a point and in a run over a larger area, up to the last digits of single precision: rain and soil are resampled to the squares of each run, and columns exchange no water. The aridity rule takes the index of the one square at a point and the mean index over an area, so the 2 bounds can differ where the index lies between 0.4 and 0.5; `aridity_index` states one index for both runs.
