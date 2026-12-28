# Tutorial 5: Plan a real place

Tutorials 1 to 4 ran the soil water balance on files. For a real place, `pysweb workflow` runs the whole chain: it downloads Landsat images, weather, elevation, land cover and soil from Google Earth Engine, estimates ET, and runs the soil water balance on the 30 m grid of Landsat. This tutorial writes the configuration of such a run and checks it with a dry run, which needs no account and downloads nothing.

```bash
python tutorials/05_plan_a_real_place.py
python tutorials/05_plan_a_real_place.py --longitude 147.25 --latitude -35.05    # another place
```

## Step 1: Write the configuration

A run is described by one TOML file. The script copies the template [`pipeline/global/workflow.toml`](../pipeline/global/workflow.toml) and sets the place, by default the Narrabri University Farm of The University of Sydney (149.88° E, 30.26° S). These settings matter first:

```toml
[run]
name = "narrabri"                  # folder of the results, below root
root = "outputs"                   # resolved from the folder of this file
start = "2024-01-01"
end = "2024-01-31"
center = [149.88, -30.26]          # longitude and latitude; the run covers a square of 5.1 km
sensors = ["LC08", "LC09"]         # Landsat 8 and 9
gee_project = "your-gee-project"   # your Google Earth Engine project

[soil]
source = "openlandmap"             # or "custom" with your own soil (Tutorial 2)

[calibration]
enabled = false                    # the run uses the default parameters
```

## Step 2: Check it with a dry run

```bash
pysweb workflow --config my_place.toml --dry-run
```

The dry run reads the file, refuses unknown settings, and prints the plan as JSON. The script keeps the plan in `plan.json` and prints its main points:

```text
Stages: prepare, ssebop, preprocess, calibrate, run
Period: 2024-01-01 to 2024-01-31
Square: 5.1 km, 170 x 170 squares of 30 m
Extent: 149.8525 to 149.9075 degrees east, -30.2838 to -30.2362 degrees north
Landsat missions: LC08, LC09
Soil: openlandmap
Initial state: physical_field_capacity
Grid of the results: selected Landsat native 30 m UTM; shared by SEB and SWB
Product: SSEBop_ET.nc
Product: SWEB_RZSM.nc
Rain: GSMaP, reduced by the monthly rule of Smith (1992)
Dry bound: aridity rule, from the Global Aridity Index over the area of the run
```

The last 2 lines are settings of the run. The rain is that of GSMaP, reduced by a monthly rule in a run over an area. The dry bound of the upper soil follows the aridity of the place: half the wilting point in a dry place, the wilting point in a wetter one ([guide](../pipeline/global/README.md#rain-and-dry-bound)).

| Stage | What it does |
|---|---|
| `prepare` | Downloads Landsat, ERA5-Land weather, GSMaP rain, elevation and land cover |
| `ssebop` | Estimates daily ET and its transpiration share (the ET module) |
| `preprocess` | Downloads the soil, reads the aridity index for the dry bound, and puts rain, ET and soil on the model grid |
| `calibrate` | Fits 2 parameters to reference surface soil moisture; skipped unless `calibration.enabled = true` |
| `run` | Runs the soil water balance and writes the 2 products |

## Step 3: Run it

The real run needs a Google Earth Engine account and a project of your own:

```bash
earthengine authenticate
pysweb workflow --config my_place.toml
```

Set `gee_project` in the file first. `--stages ssebop,preprocess,run` runs chosen stages, for example after the downloads have finished, and downloads whose checksums still agree are used again.

A month is a first check of the chain from the downloads to the 2 product files. In a test with a smaller square of 1.5 km, it took 6 minutes and 22 GB of memory at the peak, on a laptop with 36 GB. A useful record needs several months and a rule for the days between Landsat scenes, because clouds remove many of them. The guide of the pipeline, [`pipeline/global/README.md`](../pipeline/global/README.md), explains this rule, the requirements, and the settings for longer periods, calibration and earlier Landsat missions.
