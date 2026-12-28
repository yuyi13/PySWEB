# Global workflow

**Status: Runnable with external data.**

`pysweb workflow` runs SWEB for a square around any place on land: it downloads the inputs from Google Earth Engine, estimates daily evapotranspiration (ET) from Landsat, and runs the soil water balance on the 30 m grid of Landsat. One TOML file describes a run.

## What comes out

The folder `<run.root>/<run.name>` holds the downloads (`inputs/`), the ET of every scene (`ssebop/`), the prepared inputs of the soil water balance (`run_inputs/`) and 2 products on one 30 m grid:

| File | Content |
|---|---|
| `products/SSEBop_ET.nc` | Daily ET with its soil evaporation and transpiration, the ET fraction and NDVI, and the fields of every Landsat scene |
| `products/SWEB_RZSM.nc` | Daily soil moisture of 5 layers (0–5, 5–15, 15–30, 30–60 and 60–100 cm) with the water budget of every day: rain, realised and unmet ET, drainage and overflow |
| `resolved-config.json` | The configuration as the run read it |

Every product has a manifest with the checksums of its inputs and the identity of the code. [`docs/output-netcdf-layout.md`](../../docs/output-netcdf-layout.md) lists the variables.

## What it needs

- **A Google Earth Engine account** and a project of your own. Run `earthengine authenticate` once, and set `run.gee_project` in the configuration.
- **Python 3.12 or later** with PySWEB, installed as the [front page](../../README.md#quick-start) describes. `numba` shortens the soil water balance (`python -m pip install ".[speed]"` in a clone of the repository, then `solver_backend = "numba"` under `[model]`).
- **Disk space** for the downloads of the period, which stay in the folder of the run.

## Where it runs

The ET stage works on the square and on a margin of 14.4 km around it (`run.processing_buffer_m`), about 30 km × 30 km on the 30 m grid. This area sets the cost of a run, whatever the size of the square.

| Test | Time | Memory | Disk |
|---|---|---|---|
| One month, a square of 1.5 km, 8 Landsat scenes, on a laptop (Apple M3 Pro, 36 GB) | 6 minutes | 22 GB at the peak, of which 10 GB were resident | 3.7 GB |

Of the 3.7 GB, the downloads take 32 MB and the daily ET fields of the whole processing area 3 GB. Memory and disk are expected to grow with the number of days. A month therefore needs a computer with 32 GB of memory, and a machine with 16 GB is expected to run short. A record of years needs a machine with more memory, such as a node of a cluster. The [station workflow](../stations/README.md) splits the work into restartable stages for such records.

## Run a place

```bash
cp pipeline/global/workflow.toml my_place.toml
pysweb workflow --config my_place.toml --dry-run     # check the plan; needs no account
pysweb workflow --config my_place.toml               # all stages
pysweb workflow --config my_place.toml --stages preprocess,calibrate,run   # chosen stages
```

Paths in a configuration resolve from the folder of the file, so a configuration can sit beside its results. The dry run prints the plan as JSON: the stages, the periods, the grid and the products.

| Stage | What it does | Needs |
|---|---|---|
| `prepare` | Downloads Landsat, ERA5-Land weather, elevation (NASADEM) and land cover (WorldCover) | Earth Engine |
| `ssebop` | Estimates ET and its transpiration share for every scene, and fills the days between scenes | The downloads |
| `preprocess` | Downloads the soil (OpenLandMap) and puts rain, ET and soil on the 30 m grid | Earth Engine, unless the soil is your own |
| `calibrate` | Fits 2 parameters of the area to reference surface soil moisture; runs when `calibration.enabled = true` | The reference, from Earth Engine or from a file |
| `run` | Runs the soil water balance and writes the products | The prepared inputs |

## The configurations of this folder

| File | Use |
|---|---|
| [`workflow.toml`](workflow.toml) | The template: one month at the Narrabri University Farm with the default parameters, as a first check of the chain |
| [`calibration.toml`](calibration.toml) | A long record with a calibration: Yanco from 2013, fitted on 2014 to 2020, with the years from 2021 withheld |
| [`custom-soil.toml`](custom-soil.toml) | A run with your own soil in place of OpenLandMap |

## Settings

| Setting | Meaning | Default |
|---|---|---|
| `run.center` | Longitude and latitude of the centre of the square | – |
| `run.chip_size_m` | Side of the square, a multiple of 30 m | 5100 (170 × 170 squares of 30 m) |
| `run.extent` | West, south, east and north, in place of a centre | – |
| `run.start`, `run.end` | First and last day | – |
| `run.sensors` | Landsat missions. Dates before 2013 need `"LT05"` or `"LE07"` in the list | `["LC08", "LC09"]` |
| `run.workers` | Processes of the soil water balance | 1 |
| `run.holdout_start` | First day of a period that the calibration does not see | – |
| `soil.source` | `"openlandmap"`, `"custom"` or `"mlcons"` ([your own data](../../docs/own-data.md)) | `"openlandmap"` |
| `calibration.enabled` | Fit the diffusivity scale and the root distribution to reference surface soil moisture | `false` |
| `model.diff_factor`, `model.root_beta`, `model.max_root_depth` | Diffusivity scale in mm, root distribution coefficient, and root depth in mm | 1500, 0.96, 1000 |
| `ssebop.tcold_method` | How the ET module sets its cold reference | `"worldcover_fano"` |

- **The start of a run.** Every column starts at field capacity. A run from 2013 treats the rest of 2013 as warm-up, and a calibration then scores from 1 January 2014. [`docs/multiyear-spinup.md`](../../docs/multiyear-spinup.md) describes repeated spin-up years, which are off by default.
- **Calibration.** The reference is a 1 km product of surface soil moisture (GSSM1km) that a user hosts on Earth Engine, so check that your account can read it, or give a reference file of your own. [`docs/swb-formulation.md`](../../docs/swb-formulation.md) describes what is fitted, and [`docs/native-grids.md`](../../docs/native-grids.md) the grids of the calibration and of the products.
- **Earlier missions.** Landsat 7 images have scan gaps from June 2003. [`docs/landsat-gapfill.md`](../../docs/landsat-gapfill.md) and [`docs/landsat-quality.md`](../../docs/landsat-quality.md) describe how they are filled and screened.
- **All settings.** [`docs/workflows.md`](../../docs/workflows.md) and [`docs/configured-protocols.md`](../../docs/configured-protocols.md) describe every table of the configuration. An unknown setting stops the run before any download.

## Days between scenes

Landsat 8 and 9 together pass every 8 days, and clouds remove many images. The ET module estimates the ET fraction for every usable scene and has to fill the days between them. Three rules exist:

| Rule | Setting | What it does |
|---|---|---|
| Default | – | Interpolates between 2 consecutive scenes at most 32 days apart (`max_gap_days` under `[ssebop]`). Where a cloudy scene lies between 2 clear ones, the days between them stay empty |
| Fill cloudy scenes first | `gapfill_etf = true` under `[ssebop]`, with `gapfill_window_days` and `gapfill_min_samples` | Fills the cloudy scenes of a place through time with a Savitzky–Golay filter where the place has at least 5 usable scenes, then interpolates |
| The rule of the station workflow | The table `[forcing.reconstruction]`, with `run.holdout_start` | Fills and interpolates as the SWEB studies did, and flags every filled day ([`docs/configured-protocols.md`](../../docs/configured-protocols.md#forcing-and-native-acquisition)) |

A day without ET is a day without inputs for the soil water balance: the column holds its state, and the fluxes of that day stay empty (`valid_forcing_fraction` is 0). A run with the default rule and cloudy scenes therefore has gaps in ET and a soil moisture that stands still across them. For a continuous record, run several months or more and choose the second or the third rule.

## Limits to keep in mind

- The products are model estimates. The package checks its numerical behaviour with tests; the skill at a new place has to be shown against observations of that place. [`docs/methods.md`](../../docs/methods.md) states the assumptions.
- ERA5-Land describes the weather at about 9 km. Rain from a gauge near the field can replace it in a run of the soil water balance on files ([Tutorial 3](../../tutorials/03_use_your_own_rain_and_et.md)).
- The land cover map describes 2021 and is used for every year.

### Tested so far

- **28 December 2026, one month with real data.** January 2024 at the Narrabri University Farm, a square of 1.5 km (`chip_size_m = 1500`), default settings, the stages `prepare`, `ssebop`, `preprocess` and `run`. Earth Engine delivered 8 scenes of Landsat 8 and 9, ERA5-Land, NASADEM, WorldCover and OpenLandMap. The run finished and wrote both products on one grid of 50 × 50 squares of 30 m, and the daily water balance closed to 6 × 10⁻¹⁴ mm.
- **What that run showed.** Clouds covered the square in 6 of the 8 scenes. With the default rule for the days between scenes, the products hold ET on the 2 clear days only (2 and 18 January), and the soil water balance holds its state on every other day. A month with default settings therefore checks the chain from the downloads to the files, and its soil moisture is no result. Read [Days between scenes](#days-between-scenes) before a longer run.
- **Not yet run from this layout:** a calibration, a period longer than a month, and the 2 settings that fill the days between scenes. The dry run accepts these settings.
- **Shared code.** The stages `preprocess` and `run` are those of the station workflow, which the SWEB studies ran at several hundred stations.
- **Tests.** The tests of the repository run this workflow on synthetic data without a network connection (`tests/workflows/`, `tests/test_protocols.py`), and they plan every configuration of this folder with a dry run.
