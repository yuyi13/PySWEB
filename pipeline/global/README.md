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
| `dry_bound/reference.json` | The dry bound of the run, with a short account (`derivation.json`): by default the factor that follows from the aridity index of the place; with `dry_bound = "gssm1km"` the factor from GSSM1km, with the GSSM1km series and the soil files behind it |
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
- **The same result.** Under one dry bound, a square gives the same series in a run at a point and in a run over a larger area, up to the last digits of single precision: soil moisture agreed within 6 × 10⁻⁷ m³ m⁻³ in the test with real data below. Rain and soil are resampled to the squares of each run, and columns exchange no water. The aridity rule gives a run one factor: at a point from the square that holds the point, over an area from the mean of its squares. Where the index lies between 0.4 and 0.5 and changes over the area, the 2 runs therefore take different bounds; `aridity_index` states one index for both.
- **A point outside the grid** of a file is refused. The nearest square is no answer for a place that the run did not cover.
- **Calibration.** The calibration to reference surface soil moisture needs an area, so a run at a point refuses `calibration.enabled = true`.

## Rain and dry bound

| Setting | Default | Other choices |
|---|---|---|
| Rain product | GSMaP (version 8, adjusted to gauges) | The rain of ERA5-Land: `product = "era5-land"` under `[forcing.precipitation]` |
| Rain rule | Over an area, the monthly effective-rain rule after Smith (1992) reduces the rain that enters the soil. At a point, all rain enters | `effective_rainfall = "none"` or `"smith1992"` under `[forcing.precipitation]` |
| Dry bound of the upper soil | The aridity rule: half the wilting point in dry places, the wilting point in wetter ones | `aridity_index` (an index of your own), `dry_bound = "half-wilting-point"`, `"gssm1km"` or `"wilting-point"` under `[model]`, or a record of your own as `reference_file` |

- **Rain.** The stage `prepare` downloads the daily rain of GSMaP on its own squares of 0.1° around the run, for whole months, which the rain rule needs. The weather of the ET stage stays that of ERA5-Land. GSMaP covers 60° S to 60° N from 1998; for other places and earlier years, name the rain of ERA5-Land. The table `[forcing.precipitation]` alone needs no `run.holdout_start`.
- **Dry bound, by default.** Evaporation and roots can dry the upper soil below its wilting point, and how far depends on the climate. A run takes its dry factor from the aridity index of its place, the mean annual rain over the reference evapotranspiration: 0.5 up to an index of 0.4, a straight line to 1 at an index of 0.5, and 1 above. The bound is the wilting point times that factor down to 15 cm, the mean of that and the wilting point between 15 and 30 cm, and the wilting point below. In a dry place this gives 0.5, 0.5, 0.75, 1 and 1 times the wilting point of the 5 layers. From an index of 0.5, every layer keeps its wilting point.
- **Where the rule comes from.** Half the wilting point is the water content that FAO-56 (Allen et al., 1998, Eq. 73) and AquaCrop take for the air-dry surface layer of 10 to 15 cm. They apply it to evaporation; SWEB lets root uptake reach the same bound ([`docs/swb-formulation.md`](../../docs/swb-formulation.md#frozen-gssm-references)). The 2 indices of the rule were read from GSSM1km at 322 stations: its dry factor has a median of 0.46 at the 92 stations below an aridity index of 0.4, and of 1.00 at the 207 stations from an index of 0.5.
- **The aridity index.** The stage `preprocess` reads the Global Aridity Index, version 3 (Zomer et al., 2022), from Earth Engine at its start: squares of 30 arc seconds with the climate of 1970 to 2000. A run at a point takes the square that holds the point, and a run over an area the mean of the squares that its area touches. The stage writes the record to `dry_bound/reference.json` with a short account in `dry_bound/derivation.json`, and `SWEB_RZSM.nc` carries the factor as the attribute `dry_reference_factor`. The read takes a few seconds, and a later stage needs no connection. `aridity_index = 0.32` under `[model]` states an index of your own, and nothing is read, so a run on soil, rain and ET of your own needs no account. The Global Aridity Index has no value over the sea, while lakes and ice carry one; without an index or without an answer of Earth Engine, the stage stops before its work and names the other choices.
- **Half the wilting point everywhere.** `dry_bound = "half-wilting-point"` takes the factor of 0.5 whatever the climate, and it needs no record.
- **Dry bound from GSSM1km.** `dry_bound = "gssm1km"` takes the factor from the surface soil moisture of GSSM1km in place of the aridity rule. The factor is the 1st percentile of GSSM1km over its whole record, 5 March 2000 to the end of 2020, divided by the wilting point of the upper 50 mm of the OpenLandMap soil, and it is at most 1. A run at a point takes the one square of GSSM1km that holds the point. A run over an area takes the squares that its area touches, and both terms as means over them. The stage `preprocess` writes the record to `dry_bound/reference.json` with a short account in `dry_bound/derivation.json`, and `SWEB_RZSM.nc` carries the factor as the attribute `dry_reference_factor`. The step takes about 2 minutes and 0.8 GB. Your Earth Engine account has to read GSSM1km, which a user hosts there, and the run needs the OpenLandMap soil, because the factor is a ratio to its wilting point. This bound is not available together with an enabled calibration.
- **Where GSSM1km gives no factor**, the run stops, gives the reason and names the other choices. A square of GSSM1km enters with values on 99% of the days and with soil estimates on its whole area. Where that leaves less than half of the area, a square with estimates on 90% of its area enters as well, and at least half of the area has to remain.
- **Against the station collections.** The station workflow made the collections with GSMaP rain that enters the soil in full and with a factor from GSSM1km of 2011 to 2020 over the 5.1 km square of each station. The aridity rule differs from that factor by 0.11 on average at the 322 stations, and by more than 0.2 at 70 of them. A run of this workflow over 5.1 km with `effective_rainfall = "none"` and `dry_bound = "gssm1km"` comes closest. Its factor differs through the years of GSSM1km, by at most 0.05 at the 322 stations, and through the squares that a station run leaves out where its own forcing is incomplete, by at most 0.013 at the 31 stations of the model study. The rule for the [days between scenes](#days-between-scenes) and the record from 1998 with its warm-up differ as well, so a run of this workflow does not reproduce a delivered series.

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
| `forcing.precipitation.product` | `"gsmap-v8-gauge-adjusted"` or `"era5-land"` | GSMaP |
| `forcing.precipitation.effective_rainfall` | `"smith1992"` reduces the monthly rain, and `"none"` lets all rain enter the soil | `"smith1992"`; `"none"` in a run at a point |
| `model.dry_bound` | `"aridity"` (the aridity rule), `"half-wilting-point"`, `"gssm1km"` (the factor from GSSM1km) or `"wilting-point"` | `"aridity"` |
| `model.aridity_index` | The aridity index of the place, stated in place of the read from the Global Aridity Index; with the aridity rule only | Read from the product |
| `model.reference_file` | A reference record with a dry factor of your own, in place of `model.dry_bound` | – |
| `model.diff_factor`, `model.root_beta`, `model.max_root_depth` | Diffusivity scale in mm, root distribution coefficient, and root depth in mm | 1500, 0.96, 1000 |
| `model.supply_tau_days` | Time scale of the supply limits on evaporation and root uptake, in whole days of 1 or more; the calibration and the run share it | 5 |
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
- The defaults follow the settings of the station collections of the SWEB studies only in part. The rain is that of GSMaP, as there. Over an area the monthly rule reduces it, where the collections let all rain enter the soil, and the dry bound follows the aridity rule, where the collections took their factor from GSSM1km ([Rain and dry bound](#rain-and-dry-bound)).
- The aridity rule knows the climate of a place and no irrigation. On irrigated land in a dry climate, the soil surface stays wetter than the climate alone suggests, and the rule still gives half the wilting point; `dry_bound = "wilting-point"` and `"gssm1km"` are the other choices there.

### Tested so far

- **28 December 2026, one month with real data.** January 2024 at the Narrabri University Farm, a square of 1.5 km (`chip_size_m = 1500`), default settings, the stages `prepare`, `ssebop`, `preprocess` and `run`. Earth Engine delivered 8 scenes of Landsat 8 and 9, ERA5-Land, NASADEM, WorldCover and OpenLandMap. The run finished and wrote both products on one grid of 50 × 50 squares of 30 m, and the daily water balance closed to 6 × 10⁻¹⁴ mm.
- **What that run showed.** Clouds covered the square in 6 of the 8 scenes. With the default rule for the days between scenes, the products hold ET on the 2 clear days only (2 and 18 January), and the soil water balance holds its state on every other day. A month with default settings therefore checks the chain from the downloads to the files, and its soil moisture is no result. Read [Days between scenes](#days-between-scenes) before a longer run.
- **28 December 2026, a run at a point with real data.** The same place and month with `point`. The stages `preprocess` and `run` took the ET of the run above, the rain of ERA5-Land and soil that Earth Engine delivered for the one square, and finished in 21 seconds with 0.3 GB of memory. The run covered the square that the run over 1.5 km gives for that place, and it wrote the table of 31 days. Against that square of the run over 1.5 km, the requested ET is identical, rain agrees within 6 × 10⁻⁶ mm and soil moisture within 6 × 10⁻⁷ m³ m⁻³. The month holds ET on 2 days, so this agreement rests on 2 steps of the soil water balance; the test on synthetic data compares 6 days.
- **A smaller processing margin is no shortcut.** The 4 stages with `point` and `processing_buffer_m = 2400` ran the downloads, the ET stage and the preparation for the point in 4 minutes with 0.8 GB. At that margin the ET stage found no ET on any day, and the stage `run` stopped with a message.
- **28 December 2026, the rain of GSMaP and half the wilting point as the dry bound, at a point.** The same place and month once more, on the ET of the run over 1.5 km. The download of GSMaP for January 2024 took 6 seconds and gave 3 × 4 squares of 0.1°. The stages `preprocess` and `run` took 3 seconds with 0.4 GB and no further download. GSMaP gives 52.0 mm at the square, where ERA5-Land gave 52.9 mm, and all of it entered the soil. The wilting point of the 5 layers is 0.28 to 0.29 m³ m⁻³ there, so the bound is 0.14 m³ m⁻³ down to 15 cm and 0.22 m³ m⁻³ between 15 and 30 cm. The soil stayed far above it in this wet month, so the bound itself did not act.
- **28 December 2026, the aridity rule at a point.** The same run with the default dry bound. The square of the Global Aridity Index that holds the point has an index of 0.3195, so the factor is 0.5 and the bound is that of the entry above: all 62 variables of the product equal those of the run with `dry_bound = "half-wilting-point"`. The read took 5 seconds, and the stages `preprocess` and `run` took 10 seconds with 0.4 GB. Over the square of 1.5 km of the first run, the index is 0.3204, the mean of 9 squares between 0.3172 and 0.3244.
- **28 December 2026, the dry bound from GSSM1km at a point.** The same run with `dry_bound = "gssm1km"`: 2 minutes and 0.8 GB, most of it for the 21 years of GSSM1km. The square of GSSM1km that holds the point has values on 7,549 of 7,607 days; its 1st percentile is 0.097 m³ m⁻³ and the wilting point of the upper 50 mm over the square is 0.276 m³ m⁻³, so the factor is 0.35.
- **28 December 2026, the derivation against the station collections.** With the years and the area of a station run (2011 to 2020, the squares under 5.1 km), the derivation was run with the data of Earth Engine at the centres of the squares of the 31 stations of the model study and compared with their stored records: the same factor at 17 stations, and a difference of 0.013 at most at the others, where a station run leaves out squares. Where the same squares enter, the factors agree to 13 digits.
- **Not yet run from this layout:** a calibration, a period longer than a month, the 2 settings that fill the days between scenes, the 4 stages of a run at a point in one go with the default margin, the stage `prepare` with its download of GSMaP inside a whole run, the stages of a run over an area with the dry bound of the aridity rule or of GSSM1km, a run in a place with an aridity index above 0.4, and a run in a dry season, where the dry bound acts. The dry run accepts these settings.
- **Shared code.** The stages `preprocess` and `run` are those of the station workflow, which the SWEB studies ran at several hundred stations.
- **Tests.** The tests of the repository run this workflow on synthetic data without a network connection (`tests/workflows/`, `tests/test_protocols.py`), and they plan every configuration of this folder with a dry run.
