# Global workflow

**Status: Runnable with external data.**

`pysweb workflow` runs SWEB for a square around any place on land: it downloads the inputs from Google Earth Engine, estimates daily evapotranspiration (ET) from Landsat, and runs the soil water balance on the 30 m grid of Landsat. One TOML file describes a run.

## What comes out

The folder `<run.root>/<run.name>` holds the downloads (`inputs/`), the ET of every scene (`ssebop/`), the prepared inputs of the soil water balance (`run_inputs/`) and 2 products on one 30 m grid:

| File | Content |
|---|---|
| `products/SSEBop_ET.nc` | Daily ET with its soil evaporation and transpiration, the ET fraction and NDVI, and the fields of every Landsat scene |
| `products/SWEB_RZSM.nc` | Daily soil moisture of 5 layers (0–5, 5–15, 15–30, 30–60 and 60–100 cm) with the water budget of every day: rain, realised and unmet ET, drainage and overflow |
| `products/point_series.csv` | In a run at a point: the daily series of the one square of the run, as a table with one row per day |
| `dry_bound/reference.json` | In a run at a point: the dry bound of the upper soil that the run derived, with a short account (`derivation.json`), the GSSM1km series and the soil files behind it |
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

## A run at a point

A station or a probe is a point, and its user wants the daily series at that point and no maps. Two ways lead there.

**The run covers the point alone.** `point = [longitude, latitude]` under `[run]` takes the place of `center` and `chip_size_m` ([`point.toml`](point.toml)). The run covers the one 30 m square of the Landsat grid that holds the point. It writes the 2 product files, each with that one square, and `products/point_series.csv`: the daily variables of `SWEB_RZSM.nc` as a table with one row per day.

**The run covers an area, and the series are read at places inside it.** `pysweb point` writes the same kind of table from the product files of any run, for one point or for a table of named points:

```bash
pysweb point --input outputs/my_place/products/SWEB_RZSM.nc \
  --lon 149.88 --lat -30.26 --output probe.csv
pysweb point --input outputs/my_place/products/SWEB_RZSM.nc \
  --points probes.csv --output-dir probes        # columns: name, longitude, latitude
```

A table holds the values of the square that holds the point, under the names of the variables of the file; a variable with layers gives one column per layer. Nothing is interpolated or averaged. The manifest beside a table records the square with its centre and its size, the distance of the point from that centre, the unit of every column, the soil properties of the square, the fields of each Landsat scene with their dates where the file holds them, and the source file with its checksum. [Tutorial 6](../../tutorials/06_time_series_at_a_point.md) runs both ways on synthetic data.

- **Cost.** The ET stage reads the Landsat scenes over the processing margin around the point (`run.processing_buffer_m`, 14.4 km), as for a square, because the cold reference of a scene comes from its neighbourhood. Its time, memory and disk are those of the table above. The soil water balance and the products are those of one square.
- **The same result.** A square gives the same series in a run at a point and in a run over a larger area, up to the last digits of single precision: soil moisture agreed within 6 × 10⁻⁷ m³ m⁻³ in the test with real data below. Rain and soil are resampled to the squares of each run, and columns exchange no water.
- **A point outside the grid** of a file is refused. The nearest square is no answer for a place that the run did not cover.
- **Calibration.** The calibration to reference surface soil moisture needs an area, so a run at a point refuses `calibration.enabled = true`.

### Settings of the station collections

A run at a point takes 2 settings of the station collections of the SWEB studies, unless its configuration names others. A run over an area keeps the defaults of the package.

| Setting | A run at a point | A run over an area |
|---|---|---|
| Rain | All rain enters the soil | The monthly effective-rain rule after Smith (1992) reduces it |
| Dry bound of the upper soil | The wilting point times a factor of at most 1, derived from GSSM1km around the point | The wilting point |

- **Rain.** The table `[forcing.precipitation]` with `effective_rainfall = "smith1992"` restores the reduction. The rain itself stays that of ERA5-Land, where the station collections took GSMaP.
- **Dry bound.** The upper soil can dry below the wilting point of a soil map, and the surface soil moisture of GSSM1km shows how far. The stage `preprocess` downloads GSSM1km of 2011 to 2020 and the OpenLandMap soil for the square of 5.1 km around the point, which is the area of a station run. The factor is the 1st percentile of GSSM1km divided by the wilting point of the upper 50 mm, both as means over the squares of GSSM1km that the square of 5.1 km touches, and it is at most 1. It lowers the bound in full down to 150 mm and by half from 150 to 300 mm, and it leaves the wilting point below ([`docs/swb-formulation.md`](../../docs/swb-formulation.md#frozen-gssm-references)). The run writes the record to `dry_bound/reference.json` with a short account in `dry_bound/derivation.json`, and `SWEB_RZSM.nc` carries the factor as the attribute `dry_reference_factor`. The step takes about 2 minutes and 0.5 GB, and your Earth Engine account has to read GSSM1km, which a user hosts there.
- **Other bounds.** Under `[model]`, `extraction_threshold = "wilting-point"` keeps the wilting point, and `reference_file` names a record of your own, such as the record of a station of the collections. Soil of your own needs one of these 2 lines, because the factor is a ratio to the wilting point of OpenLandMap.
- **Where no factor can be derived**, the run stops, gives the reason and names these 2 lines. A square of GSSM1km enters with values on 99% of the days and with soil estimates on its whole area. Where that leaves less than half of the area, a square with estimates on 90% of its area enters as well, and at least half of the area has to remain.
- **Against the station collections.** The steps are those of the station workflow. At the centres of the squares of the 31 stations of the model study, a run at a point derives the stored factor at 17 stations: at 4 the same squares of GSSM1km enter, and at 13 both factors are 1. At the other 14 stations the factor differs by 0.005 in the median and by 0.013 at most, which is 3% of the stored factor. The squares that enter differ at 27 stations. A station run takes a square of GSSM1km only where its own forcing of the development period is complete and its soil is valid, and a run at a point takes every square that the square of 5.1 km touches.
- **What still differs from the collections.** The rain product, the rule for the [days between scenes](#days-between-scenes) and the record from 1998 with its warm-up. A run at a point applies the 2 settings of the collections; it does not reproduce a delivered series.

## The configurations of this folder

| File | Use |
|---|---|
| [`workflow.toml`](workflow.toml) | The template: one month at the Narrabri University Farm with the default parameters, as a first check of the chain |
| [`calibration.toml`](calibration.toml) | A long record with a calibration: Yanco from 2013, fitted on 2014 to 2020, with the years from 2021 withheld |
| [`custom-soil.toml`](custom-soil.toml) | A run with your own soil in place of OpenLandMap |
| [`point.toml`](point.toml) | A run at a point: the one 30 m square that holds a station or a probe, with its daily series as a table |

## Settings

| Setting | Meaning | Default |
|---|---|---|
| `run.center` | Longitude and latitude of the centre of the square | – |
| `run.point` | Longitude and latitude of a station or a probe, in place of a centre and a size: the run covers the one 30 m square that holds the point | – |
| `run.chip_size_m` | Side of the square, a multiple of 30 m | 5100 (170 × 170 squares of 30 m) |
| `run.extent` | West, south, east and north, in place of a centre | – |
| `run.start`, `run.end` | First and last day | – |
| `run.sensors` | Landsat missions. Dates before 2013 need `"LT05"` or `"LE07"` in the list | `["LC08", "LC09"]` |
| `run.workers` | Processes of the soil water balance | 1 |
| `run.holdout_start` | First day of a period that the calibration does not see | – |
| `soil.source` | `"openlandmap"`, `"custom"` or `"mlcons"` ([your own data](../../docs/own-data.md)) | `"openlandmap"` |
| `calibration.enabled` | Fit the diffusivity scale and the root distribution to reference surface soil moisture | `false` |
| `forcing.precipitation.effective_rainfall` | `"smith1992"` reduces the monthly rain, and `"none"` lets all rain enter the soil. This table alone needs no `run.holdout_start` | `"smith1992"`; `"none"` in a run at a point |
| `model.extraction_threshold` | `"reference"` lowers the wilting point of the upper soil by the factor of a reference record, and `"wilting-point"` takes the wilting point | `"reference"` |
| `model.reference_file` | A reference record with the dry factor | None, which leaves the wilting point; a run at a point derives one |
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
- A run over an area keeps the defaults of the package: the monthly effective-rain rule reduces the rain, and plants and evaporation draw the upper soil down to its wilting point. A run at a point takes the rain rule and the dry bound of the station collections ([settings](#settings-of-the-station-collections)). Neither reproduces those collections: the station workflow made them with GSMaP rain, with its own rule for the days between scenes and with records from 1998. For an area, `[forcing.precipitation]` with `effective_rainfall = "none"` sets the rain rule, and `model.reference_file` takes a reference record; this workflow derives a record for a point only.

### Tested so far

- **28 December 2026, one month with real data.** January 2024 at the Narrabri University Farm, a square of 1.5 km (`chip_size_m = 1500`), default settings, the stages `prepare`, `ssebop`, `preprocess` and `run`. Earth Engine delivered 8 scenes of Landsat 8 and 9, ERA5-Land, NASADEM, WorldCover and OpenLandMap. The run finished and wrote both products on one grid of 50 × 50 squares of 30 m, and the daily water balance closed to 6 × 10⁻¹⁴ mm.
- **What that run showed.** Clouds covered the square in 6 of the 8 scenes. With the default rule for the days between scenes, the products hold ET on the 2 clear days only (2 and 18 January), and the soil water balance holds its state on every other day. A month with default settings therefore checks the chain from the downloads to the files, and its soil moisture is no result. Read [Days between scenes](#days-between-scenes) before a longer run.
- **28 December 2026, a run at a point with real data.** The same place and month with `point`. The stages `preprocess` and `run` took the ET of the run above, the rain of ERA5-Land and soil that Earth Engine delivered for the one square, and finished in 21 seconds with 0.3 GB of memory. The run covered the square that the run over 1.5 km gives for that place, and it wrote the table of 31 days. Against that square of the run over 1.5 km, the requested ET is identical, rain agrees within 6 × 10⁻⁶ mm and soil moisture within 6 × 10⁻⁷ m³ m⁻³. The month holds ET on 2 days, so this agreement rests on 2 steps of the soil water balance; the test on synthetic data compares 6 days.
- **A smaller processing margin is no shortcut.** The 4 stages with `point` and `processing_buffer_m = 2400` ran the downloads, the ET stage and the preparation for the point in 4 minutes with 0.8 GB. At that margin the ET stage found no ET on any day, and the stage `run` stopped with a message.
- **28 December 2026, a run at a point with the settings of the collections.** The same place and month once more, the stages `preprocess` and `run` on the ET of the run over 1.5 km: 2.4 minutes, 2 of them for GSSM1km, and 0.5 GB. The square of 5.1 km touches 47 squares of GSSM1km, and all of them enter. Their 1st percentile is 0.075 m³ m⁻³ and the wilting point of the upper 50 mm is 0.205 m³ m⁻³, so the factor is 0.37. All 52.9 mm of rain entered the soil, where the reduction had passed 48.5 mm, and the 1 m column ended the month 0.16 mm wetter. The soil stayed far above its dry bound in this wet month, so the bound itself did not act. A second derivation with fresh downloads gave the same files, checksum for checksum, and the same factor.
- **28 December 2026, the dry bound against the station collections.** The derivation of a run at a point was run with the data of Earth Engine at the centres of the squares of the 31 stations of the model study and compared with their stored records: the same factor at 17 stations, and a difference of 0.013 at most at the others ([settings](#settings-of-the-station-collections)). Where the same squares enter, the factors agree to 13 digits.
- **Not yet run from this layout:** a calibration, a period longer than a month, the 2 settings that fill the days between scenes, the 4 stages of a run at a point in one go with the default margin, and a run at a point in a dry season, where the lower bound acts. The dry run accepts these settings.
- **Shared code.** The stages `preprocess` and `run` are those of the station workflow, which the SWEB studies ran at several hundred stations.
- **Tests.** The tests of the repository run this workflow on synthetic data without a network connection (`tests/workflows/`, `tests/test_protocols.py`), and they plan every configuration of this folder with a dry run.
