# Tutorial 2: Use your own soil

By default, a run for a real place takes its soil from the global maps of OpenLandMap. Measured or locally mapped soil can describe a field better. This tutorial gives the model the same soil in 3 file forms, shows that the results agree, and compares 2 soils.

```bash
python tutorials/02_use_your_own_soil.py
```

## What the model needs

The model needs 5 hydraulic properties for every layer of the soil column:

| Property | Meaning | Unit |
|---|---|---|
| `porosity` | Water content of the saturated soil | m³ m⁻³ |
| `wilting_point` | Water content at the permanent wilting point | m³ m⁻³ |
| `available_water_capacity` | Water between the wilting point and field capacity | m³ m⁻³ |
| `b_coefficient` | Exponent `b` of the retention curve (Campbell, 1974) | dimensionless |
| `conductivity_sat` | Saturated hydraulic conductivity | mm per day |

The layers are yours to choose. State the depth of the bottom of each layer in millimetres, from the surface downward, for example `50, 150, 300, 600, 1000` for the 5 layers of SWEB. The values have to satisfy `0 ≤ wilting_point < porosity ≤ 1`, `0 ≤ available_water_capacity ≤ porosity − wilting_point`, `b > 0` and a conductivity of 0 or more. A column starts its run at field capacity, the wilting point plus the available water capacity.

## Step 1: Choose a file form

| Form | Files | Layers | Use it when |
|---|---|---|---|
| NetCDF | One file with the 5 variables, or a folder with `soil_<property>.nc` | A `layer` dimension; the bottoms in the attribute `layer_bottoms_mm` | Your soil is a grid and you want the file to describe itself |
| GeoTIFF | A folder with `soil_<property>.tif`, one file per property | One band per layer, top layer first; the bottoms are given with the run | Your soil is a grid from a GIS |
| Profile table (CSV) | One table | One row per layer, with the column `layer_bottom_mm` | You know one profile, for example from a soil pit, and it applies to the whole area |

A NetCDF states the unit of every variable (`units`) and its coordinate system, and the run stops when either is missing. A GeoTIFF carries its coordinate system, and its values follow the units of the table above; a unit that the file states itself has to agree, and whole numbers with a scale and an offset are read as their physical values. A grid that lies on the model grid is taken as it is, and any other grid is resampled to it. A profile table needs no coordinates; it is comma-separated text with points as decimal marks.

The profile table of the loam of this tutorial:

```text
layer_bottom_mm,porosity,wilting_point,available_water_capacity,b_coefficient,conductivity_sat
50.0,0.46,0.13,0.17,5.0,250.0
150.0,0.45,0.14,0.17,5.5,200.0
300.0,0.44,0.15,0.16,6.0,150.0
600.0,0.43,0.16,0.15,6.5,100.0
1000.0,0.42,0.17,0.14,7.0,60.0
```

## Step 2: Name the soil in the run

Preparation takes the soil with `soil_source="custom"` and one of these options:

```python
import pysweb

# One NetCDF, or one profile table
pysweb.swb.preprocess(..., soil_source="custom", soil_file="soil/loam.nc")
pysweb.swb.preprocess(..., soil_source="custom", soil_file="soil/loam_profile.csv")

# A folder of GeoTIFFs, with the bottom of every layer in millimetres
pysweb.swb.preprocess(
    ...,
    soil_source="custom",
    soil_input_dir="soil/loam_geotiff",
    soil_layer_bottoms_mm=[50, 150, 300, 600, 1000],
)
```

On the command line the options are `--soil-source custom` with `--soil-file` or `--soil-input-dir`, and `--soil-layer-bottoms-mm`. In the configuration of a run for a real place ([Tutorial 5](05_plan_a_real_place.md)) they stand in the table `[soil]`:

```toml
[soil]
source = "custom"
input_dir = "soil/loam_geotiff"
layer_bottoms_mm = [50, 150, 300, 600, 1000]
```

The manifest of the preparation lists every soil file that was read, with its checksum.

## Step 3: Compare the forms and two soils

The script runs the year of [Tutorial 1](01_run_the_model.md) with the loam in each form. The soil moisture of the 3 runs is identical:

| Form | Largest difference from the NetCDF run (m³ m⁻³) |
|---|---|
| GeoTIFF | 0 |
| Profile table | 0 |

It then runs a sandy loam, given as a second profile table:

<p align="center">
  <img src="../docs/assets/figures/tutorial02_use_your_own_soil.png" width="100%" alt="Requested ET and the realised ET of a loam and a sandy loam, and the soil water of both columns over the synthetic year">
</p>

| Soil | Realised ET (mm) | Unmet demand (mm) | Drainage (mm) | Soil water on the last day (mm) |
|---|---|---|---|---|
| Loam | 496.4 | 153.4 | 139.9 | 198.1 |
| Sandy loam | 473.1 | 176.7 | 109.1 | 122.6 |

The sandy loam holds less water than the loam through the year (b). When the crop requests most, it supplies less, and more of the request stays unmet (a). Both soils are synthetic, so the numbers show the direction of the effect and no measured difference. The 4 runs took 15 s on an Apple M3 Pro (28 December 2026).

## Other sources of soil

- `openlandmap` (the default) downloads clay, sand and organic carbon of OpenLandMap through Google Earth Engine and converts them to the 5 properties with the equations of Saxton and Rawls (2006).
- `mlcons` reads the clay, sand and organic carbon maps of one local product (MLConstraints) and converts them with the same equations.

[`docs/soil-inputs.md`](../docs/soil-inputs.md) gives the full rules of every source, and [`docs/own-data.md`](../docs/own-data.md) lists every input that you can replace with your own.
