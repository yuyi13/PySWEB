# Changelog

## Repository layout of the RECAP model category — 2026-12-28

No equation, no default that a run uses and no result of existing inputs changes. `docs/migration.md` maps every earlier path to its new place.

### Repository

- The repository follows the layout of a RECAP model: `pysweb/` (the package), `tutorials/`, `pipeline/global/` and `pipeline/stations/`, `tests/` and `docs/`.
- Removed the numbered scripts and shell runners of `workflows/`, the station wrappers, and the folder `spec/`. Each forwarded to a package entry point that the `pysweb` command reaches directly.
- Added 6 tutorials in place of the 3 notebooks. Each is a page and a script that runs offline on a synthetic year, and the tests compare the numbers on the pages with a run.
- The station workflow moved to `pipeline/stations/` with a new guide, an example plan and an example of the execution settings of the Gadi adapter. The workflow configurations moved from `examples/` to `pipeline/global/`, with a guide that states what was tested with real data.
- Added the RECAP front page, `README.pdf`, a guide to the inputs that a user's own data can replace (`docs/own-data.md`), and a page for PyPI (`docs/pypi.md`).
- Added the workflow `Publish`, which builds and checks the package and uploads it only when started by hand with a destination.

### Package

- `pysweb` gains the commands `site` and `site-catalogue`, a help text that lists every command, `--version`, and the module form `python -m pysweb`.
- `pysweb.__version__` reports the version of the code that runs: a source tree reads its own `pyproject.toml`, an installed package the record of its installation.
- `soil.source = "custom"` reads the hydraulic properties from a folder of GeoTIFFs and from a profile table (CSV) beside the NetCDF forms. Values of NetCDF inputs are unchanged. A GeoTIFF on the model grid is taken as it is, and one on another grid is resampled. A folder with 2 files of one property is refused, and the input manifest lists the soil files that were read and no other file of the folder.
- A GeoTIFF of own soil is read for the area of the run only, so a raster of a region can be given as it is; a raster that does not reach the model grid is refused.
- `import pysweb` alone reaches `pysweb.demo`, `pysweb.workflow` and `pysweb.site_workflow`, whose functions the guides name.
- The station launcher and the generated Gadi job run the package of their own source wherever they are started, and a job stops on a source archive that lacks the checker or the station command.
- A run at a point: `run.point = [longitude, latitude]` in the configuration of the workflow covers the one 30 m square of the Landsat grid that holds the point and writes `products/point_series.csv`, the daily series of that square. It stands for a centre with a size of 30 m, which the workflow accepted before, so no stage computes otherwise.
- `pysweb point` writes the daily series of any output file at a point, or at several named points, as tables with a manifest that records the square that was taken. The values are those of the file.
- `pysweb demo` writes to `outputs/demo` by default.
- The extra `stations` installs `pyarrow`, which the station workflow needs to read its observation table.
- The dictionary of data sources in `pysweb.ssebop.core` no longer names a path on one computing system.

## Later first day of a rebuilt run — 2026-12-21

- A plan with `rebuild_from_package` may set `run.start` later than the first day of its package, up to `run.analysis_start`; `run.end` stays the last day of the package. The purpose is a precipitation product that begins after the package does (GSMaP begins on 1 January 1998), so that no record mixes two precipitation products. A start before the package, a start after `run.analysis_start` and another last day are refused when the package is verified.
- The daily fields are reconstructed on the calendar of the package, as before, and then cut to the days of the plan. A kept day therefore holds the value that the full scene record gives it, also where that value rests on a scene before the new first day. The identity test, the change record and the gap decisions cover the calendar of the package. All scene fields stay in the product.
- `forcing-rebuild.json` holds `calendar` (first day of the package, first and last day of the run, number of leading days left out); a product that was cut carries the attribute `rebuild_calendar`.
- `site_rebuild.write_product` takes `first_day` and refuses a variable whose time dimension is not its leading one.
- Merged into `main` on 22 December 2026 together with the site calibration record below.

## Site calibration record on the reference thresholds — 2026-12-21

- Add version 2 of the site calibration record (`site-storage-bounds-v2`). It names the base of its extraction threshold in `extraction_threshold_base`: `"reference"` multiplies the threshold of the reference run, which carries the dry factor of the reference artifact in the upper 300 mm, and `"wilting-point"` the hydraulic wilting point of every layer. The site factor acts after the dry factor and keeps the threshold below 0.999 of the porosity in use, as the column solver already did when both settings were given. A version-1 record is read as before and starts from the wilting point; a version-1 record that states a base is refused, because the schema fixes it.
- The record sets the base of its own scenario whatever the options of the call, as version 1 did; `model.extraction_threshold` sets the base of the scenario `default`.
- A scenario with a site record writes `extraction_threshold` on either base (`extraction_threshold_calibrated` in the paired product), so the base can be read from the product. Runs without a record keep their attributes, and a version-1 record gives the same values and attributes as before.
- The product check of the site workflow requires the calibrated scenario to start from the base of its record: a dry factor of 1 on the wilting-point base, and the dry factor of the scenario `default` when both scenarios start from the reference thresholds.

## Corrections to the rebuild of a package after an independent read — 2026-12-19

- A rebuilt product no longer keeps the attribute `reconstruction_partition` of its source. The attribute is written for a partition other than the default only, so a package made as one series and rebuilt under the default rule carried the label `"none"` on values of the split reconstruction. The values were right; the label was wrong.
- A rebuild refuses a destination or a working folder that is the package it reads or lies inside it. The finalise stage would otherwise replace the products and the manifest of that package.
- A rebuild counts the stored NDVI values that its new daily fields no longer hold (`ndvi_values_lost` in `forcing-rebuild.json`) and stops on them, as it does on lost values of the ET fraction.
- `forcing.reconstruction.partition` is checked when the configuration is read. An unknown value was refused only after every scene had been retrieved, or after the source container of a rebuild had been unpacked.
- A configuration that writes the default `partition = "development"` out has the science identity of a configuration without the key.

## Site calibration of the storage bounds and GSMaP precipitation — 2026-12-19

- Add three optional settings of the soil column. `porosity_factor` multiplies the porosity of every layer (kept 0.01 above field capacity and below 0.95; conductivity parameters stay as mapped). `extraction_threshold_factor` multiplies the extraction threshold of every layer (kept below the porosity in use). `diffusivity_scale = "retention-curve"` takes the diffusivity length of each column from its own retention curve, `b ψe / θs` with `ψe = 33 kPa (θfc/θs)^b`, in place of the scalar `diff_factor`. Absent or neutral, a run is formulation v5 unchanged, with the same values and the same output attributes.
- Add the site calibration record (`site-storage-bounds-v1`): a JSON file that holds the two factors and the diffusivity rule fitted for one site against its own observations, and names its content in `artifact_id`. `model.site_calibration_file` adds the scenario `calibrated` to the product of the run stage; the scenario `default` is unchanged. The record enters the science identity through its content and is copied to `provenance/site-calibration.json`.
- Add `model.extraction_threshold = "wilting-point"`: the run uses the hydraulic wilting point of every layer as extraction threshold and does not apply the dry factor of the reference artifact. The default `"reference"` keeps the earlier behaviour. A site calibration always starts from the wilting point.
- Add `[forcing.precipitation]` with `effective_rainfall` (`"smith1992"`, the default, or `"none"`, which passes all of the precipitation to the soil column) and `product` (a name that the precipitation file must state for itself).
- Add `pysweb.met.gsmap`: daily precipitation of GSMaP version 8 (hourly rates adjusted to daily gauge analyses, 0.1 degree, from 1998) from Earth Engine, written as a stack file in the layout of the ERA5-Land precipitation file. The daily total is the mean of the valid hourly rates of each UTC day times 24, computed on Earth Engine; a day with fewer than 20 valid hours is missing. The file is supplied through `forcing.retrieval.meteorology_files.precipitation`; the acquisition of missing sources still builds the ERA5-Land file only.
- A plan with `rebuild_from_package` may now differ from its package in the precipitation settings, `model.extraction_threshold` and `model.site_calibration_file`, beside the reconstruction partition.
- The numerical validation of a product bounds each scenario by the porosity that the scenario used.
- A rebuild of a package that is itself a rebuild finds the footprint of the original retrieval. The plan of a rebuilt package no longer states that the physical reference was derived, so a second rebuild took the run extent and stopped on the reference-demand check. The rebuild record now holds `reference_cell_footprint`; for a rebuild made before the record held it, both footprints are tried and the stored reference demand, which must be reproduced exactly, decides.
- After an independent read of the branch (19 December 2026). The site workflow checks a record before any stage runs: its site must be the site of the plan, and a record that states the rain input of its fit (`precipitation.product`, `precipitation.effective_rainfall`) needs the same input in the plan. The guard against a fit beside a record acts only in the calibration and run stages, so a plan that derives its reference still preprocesses. The product check reads the precipitation file that preprocessing reads. A direct run refuses a calibration file together with the site options, and a configuration refuses the site options with an enabled spin-up or with the legacy grid. `effective_rainfall = "none"` counts a negative daily value as no rain. The footprint search passes over a footprint that cannot be built. The GSMaP module checks the longitude range and takes whole days. A scenario with a porosity factor names its upper bound `hydraulic_porosity_times_site_factor`. The values of a run are unchanged by these corrections.

## Continuous reconstruction of the daily ET fraction — 2026-12-18

- Add the optional key `forcing.reconstruction.partition`. The default `"development"` keeps the separate reconstruction on either side of `development_end`: the first accepted ET fraction after the boundary is carried back to the first day after it, which can hold the fraction constant for months where accepted retrievals are rare. `"none"` reconstructs the whole calendar as one series. Default products and configurations are unchanged.
- Add `pysweb.site_rebuild` and the plan key `rebuild_from_package` (package folder, SHA-256 of its output manifest and, optionally, `source_container`). A plan with this key takes the scene fields of the retrieval product, the source container and the physical reference from one delivered package, recomputes the daily fields (ET fraction, NDVI, ET and its components, support flags) under the reconstruction rule of the plan, and runs preprocessing, simulation, evaluation, figures and packaging as usual. No scene is downloaded or retrieved again. The stage first recomputes the daily fields under the rule of the package and stops unless they equal the stored ones (tolerance 1e-6); it stops as well when the new rule leaves a stored value without forcing, or when the configuration differs from the package in more than `forcing.reconstruction.partition`. `forcing-rebuild.json` records both comparisons and the days that change. Plans without the key run as before.


## Landsat 7 gap-fill test scene — 2026-12-16

- The withheld-stripe test of the Landsat 7 gap fill takes, for each half-year, the least cloudy scene that holds at least `min_scored_pixels` scored pixels (new key `landsat.gapfill.validation.test_scene`, default `"first_scorable"`). Until now it took the least cloudy scene alone, and a snow-covered winter scene or a small scored area stopped a site on its pixel count, although every scene with enough scored pixels met the accuracy limits (US-Ro1, US-Ro2, US-Ro5, US-Ro6, US-MN2, US-MN3 and NZ-Lau in the back-dated campaign of December 2026). A scene counts as scorable when at least `min_scored_pixels` of its withheld pixels are both filled and scored, so a scene with few observed pixels and a scene whose donors fill few of them are skipped alike (see `docs/landsat-gapfill.md`). Skipped scenes are recorded with their scored-pixel counts under `unscorable_scenes_skipped`. A scene that can be scored is judged as before, so a site that passed keeps its decision. `test_scene = "least_cloudy"` restores the earlier rule.
- After an independent read (17 December 2026): the rule is kept as coded and its documentation now states that a fill failure is skipped like an unscorable scene (Yi's choice); two tests added (an accuracy failure on a scorable scene is not passed over; a scene whose fill fails is skipped and recorded). No change to the package code.

## Merged scene catalogues for back-dated runs — 2026-12-11

- Add the optional key `forcing.retrieval.meteorology_start` (13 December 2026). It names a first day of the weather stacks that lies before `climatology_start`, so that a simulation can hold warm-up years ahead of the dT climatology period, which stays as configured. Without the key the stacks span `climatology_start` to `meteorology_end` as before. The acquisition of missing sources still builds stacks from `climatology_start`; stacks with an earlier first day have to be supplied.
- The catalogue merge lives in the new module `pysweb/site_catalogue.py` (`python -m pysweb.site_catalogue merge`), and `pysweb/site_sources.py` is identical to the previous release: the acquisition receipts of the site workflow include the checksum of that file, so an edit there would make every site download its reference, meteorology and soil inputs again. The site workflow applies the template stated in a catalogue at plan load and after the catalogue check of the acquisition.
- After an independent read of the branch: the receipt of a Landsat 7 gap mask is compared with the contract of its own download in the merge and in the verify-only acquisition (scene, recipe, projection of the scene receipt, extent, bands), so a mask left from another request stops both; the merge compares the scene contract as strictly as the verification; the stored thermal screen is bound to the run centre, which selects the air-temperature cell; the retrieval stage of the native workflow refuses `[landsat.thermal_screen]`, which only the site workflow applies; `ensure_catalogue` builds its query as before.
- `merge_catalogues` accepts a source catalogue that writes the site identity in another notation only when the caller lists that spelling (`accepted_identities`, command-line option `--accept-identity`); the spelling is recorded with its source. Found on real catalogues: 34 older site catalogues use another notation.
- Add an offline merge of site catalogues with inclusive sensor windows, optional year coverage and checks on site identity, WRS, filenames, native receipts and Landsat 7 masks. The merged catalogue retains each original scene record and records the hashes of its source catalogues and download ledgers.
- Use the merged catalogue’s `template_file` for the site grid. Catalogues without a stated template use their first scene.
- Verify every scene and Landsat 7 mask locally during full Landsat acquisition for a merged catalogue. Publish the download ledger with `verified_offline=true` after all checks pass.
- Add `--prepare-gapfill` to prepare Landsat 7 products under the site lock. Retrieval reuses products that pass the existing identity and checksum checks.
- Add the optional `[landsat.thermal_screen]` site rule. It checks whole Landsat 5 and 7 scenes against daily maximum air temperature and absolute pixel limits before a scene can enter retrieval or donate to a gap fill.
- Record scene temperatures, pixel failure shares and rejection reasons in `thermal-screen.json`. Gap-fill validation and retrieval apply the retained scenes’ pixel limits, including when retrieval reads a gap-filled temperature. [Thermal screen for Landsat 5 and 7](docs/landsat-quality.md#thermal-screen-for-landsat-5-and-7)

## Landsat 5 and 7 reflectance conversion — 2026-12-10

- Add the optional `landsat.cross_sensor = "roy2016"` conversion of scaled red and near-infrared reflectance to the Landsat 8 OLI equivalent before gap filling and NDVI calculation. The default is `"none"`.
- 2026-12-11, after an independent read of the change: the attribute `cross_sensor` is written to gap-filled products, scene auxiliary files and daily products only where a conversion acted, so default products are unchanged; scene cache entries and products of Landsat 8 and 9 no longer depend on the key; an explicit `"none"` gives the same calibration identity and manifest fingerprint as an absent key; the key is validated before any work starts in `run_scene_workflow` and `run_ssebop_workflow`; the direct scene interface refuses a conversion for files without Collection 2 band names. The conversion itself is unchanged.
- The residual NDVI difference after the conversion and its behaviour on dark pixels are documented in `docs/landsat-quality.md`.

## All-in-one site overview figure — 2026-12-10

- Add `pysweb.visualisation.site_overview`: one figure per site that combines the views of the separate site pages (daily series, scatter pages, five-layer trajectory, ET maps and storage maps). It reads the `evaluation` folder and `metadata.json` of a delivered site package and writes `<site key>.png` (300 dpi) and `<site key>.pdf`. Panels: the soil-moisture profile with the scoring phases; daily ET forcing, realised ET, tower ET and precipitation; the five model layers against the probes of the same layer, with porosity and wilting point; density scatter plots of model against observation for ET (realised and forcing) and for each layer; monthly maps of ET forcing, realised ET and storage for the map year.
- The scatter panels are hexagon density plots in tints and shades of one blue: a hexagon is darker the more matched days it holds, relative to the fullest hexagon of the panel on a square-root scale. The last panel compares the root-zone soil moisture (0 to 100 cm, thickness-weighted mean of the five layers) on the days with an observation in every layer. One probe gives `R = ... (N = ...)` over the analysis period, written above the panel; several probes in one layer give the median of their own correlations and the number of probes.
- Observations are drawn as black lines that break at missing days; with several probes in one layer the line is their daily median and a grey band their range. SWEB is red and the ET forcing blue. The ET maps use the Spectral colour ramp and the storage maps the ramp of the soil-moisture profile.
- Before drawing, the scores of every probe and phase are recomputed from the exported pairs and compared with `observation_metrics.csv`; a difference stops the figure.
- Command line: `python -m pysweb.visualisation.site_overview --package PACKAGE --output-dir DIR`, or `--collection ROOT` for every delivered package of a collection (default output `ROOT/Figures`, with `site_overview_index.csv`). Site folders without evaluation records are left out.
- The site workflow still writes its separate pages into the `figures` folder of each package; this entry adds the overview without changing a stage.
- The monthly storage maps of the site evaluation (`export_maps`) integrate the whole model column, 0 to 1000 mm for the five layers. Until now every site used 30 to 750 mm, the probe interval of the Yanco comparison of October 2026 (probes at 3, 15, 45 and 75 cm), which was written into the site workflow as a constant and fits no other site. Products, point series and scores were not affected: they use the layers and the 0 to 1000 mm profile. `storage_interval_mm` keeps another interval available, `map_metadata.json` records the interval used, and the figure titles read it from there. `site_overview` accepts replacement map files (`maps_dir`, `--maps-root`) for packages whose maps were exported with the earlier interval.

## Landsat 7 scan-gap module for the site workflow — 2026-12-09

- Add `pysweb.ssebop.gapfill.similar_pixel_gapfill`, a similar-pixel fill after the neighbourhood similar pixel interpolator of Chen et al. (2011): all bands of a gap pixel are estimated together from the pixels of the window that resemble it in a donor scene, as a blend of their target values and of the donor value corrected by their change. Add `stripe_interpolation`, a linear interpolation across short runs of missing rows inside one scene. Both keep original pixels exactly, record the donor, the estimator, the window and the support of every pixel, and leave other holes missing. The kernel is compiled with Numba when it is installed and runs the same statements interpreted without it.
- `[landsat.gapfill]` gains optional keys: `method` (`local_linear`, the default and the previous behaviour, or `similar_pixel`), `donor_sensors` (default `["LE07"]`; other Landsat missions on the same path and row may donate, nearest in time first, and at equal distance a mission without scan gaps comes first), `donor_lst_sd_max_K` (a donor is rejected when the standard deviation of its LST difference from the target over the common pixels exceeds the value), `spatial_max_run` (interpolate the remainder inside the scene for runs of at most that many rows), `partition` (`development`, the default, or `both`: Landsat 7 scenes after the development boundary are processed too, and a target and its donors stay on one side of the boundary), `skip_complete` (no product for a scene without scan gaps or acquired before the scan-line corrector failed), `min_similar` and `threshold`, and the validation key `allow_missing_half_years`. A configuration without these keys behaves as before.
- Connect the module to the site workflow: retrieval prepares Landsat 7 scenes through `prepare_l7` when the plan lists `LE07` among `run.sensors` and the configuration holds a `[landsat.gapfill]` rule that covers every selected Landsat 7 scene; otherwise it stops with an error. `[landsat].sensor_windows` is honoured by the site workflow. A plan with Landsat 8 and 9 only selects the same scenes as before and prepares nothing.
- The plan check accepts a `[landsat.gapfill]` rule that ends after the development boundary when the rule sets `partition = "both"`. It refused every such rule, so a configuration with the campaign rule could not be loaded by the site workflow although `prepare_l7` supported it; the first run of the retrieval stage itself with Landsat 7 added (AU-Lon, 9 December 2026) stopped there. A rule with the default partition still has to end within development, and other partition values stop the plan. The native workflow now passes the scenes of every mission named in `donor_sensors` to `prepare_l7`, as the site workflow does.
- Add the optional key `ndvi_sign_guard` to `[landsat.gapfill]` (similar pixels only, off by default). The retrieval reads a negative NDVI as open water and assigns an evaporative fraction of one, so a filled pixel with a spurious negative NDVI became a valid observation of full evaporation. With the key, a filled pixel with a negative NDVI is withdrawn in all three bands unless its donor shows a negative NDVI at the same place; the interpolation inside the scene may then fill it, and the product attribute `ndvi_sign_withdrawn` holds the count. At AU-Lon (205 Landsat 7 scenes) the share of filled pixels with a negative NDVI inside the site chip fell from 2.40 to 0.61 per 10,000 (original pixels: 0.36 per 10,000), and the acceptance check kept its result.
- `pysweb.ssebop.preprocessing` imports `rioxarray` itself. `prepare_l7` relied on another module having registered the `.rio` accessor, so it failed when called first.
- Read donors under either UTM definition of one zone. Scenes of one path and row in the southern hemisphere are delivered as EPSG:326zz or EPSG:327zz (seen in 31 of 91 downloaded site archives, Landsat 5 only); the two differ by the false northing of 10,000,000 m, which is applied without resampling. A donor of another zone still stops the site.
- Write the gap-filled products with lossless compression (about 10 MB for a 47 km window, against 100 MB before).
- The withheld acceptance check scores only reference pixels with a defined NDVI. A reference pixel with reflectance near zero gave a missing NDVI error, which could not be written to the receipt.
- Evidence of 9 December 2026: on 192 complete Landsat 7 scenes at 16 sites with real gap masks imposed (22.4 million withheld pixels), the similar-pixel fill with donors of all missions followed by interpolation of the remainder gives an LST RMSE of 0.96 K and an NDVI RMSE of 0.044 and fills 99.9% of the gap pixels; the previous local linear matching with Landsat 7 donors gives 1.14 K and 0.059, and leaving the gaps to the time interpolation of the retrieved fraction gives an NDVI RMSE of 0.088 to 0.118. The module then ran on the downloaded Landsat 7 scenes of six sites (1,274 products); all pass the acceptance check and an independent check of the products. The retrieval stage of the site workflow then ran at AU-Lon with Landsat 7 added (205 gap-filled products, 565 scene products): the 360 Landsat 8 and 9 scene products equal those of the delivered run, gap-filled and original pixels of a Landsat 7 scene differ from the Landsat 8 or 9 scene eight days away by the same amount (median difference between the two −0.001 in evaporative fraction), and the daily evapotranspiration at the tower pixel agrees with the tower as before (r 0.25 against 0.21). Landsat 7 scenes give an evaporative fraction 0.08 lower than the Landsat 8 or 9 scene eight days away, which follows the lower NDVI of ETM+ through the cold boundary; a cross-sensor adjustment is required before Landsat 7 enters delivered products and is outside this change. No site has run the stages after retrieval with Landsat 7. See [the method](docs/landsat-gapfill.md) and [validation](docs/validation.md).

## Upstream interface law and five-day supply scale — 2026-12-09

- Use the diffusivity of the layer the water leaves for diffusive exchange across a layer interface (upstream law). Upward flux now follows the wetter lower layer; formulations up to v4 used the upper layer in both directions, so a dry layer was rewetted from below at the diffusivity of its own dry state and an empty layer was not rewetted at all. Conductivity stays with the upper layer. The analytical Jacobian covers both branches.
- Lengthen the fixed time scale of the supply limits on evaporation and root uptake from three to five days.
- Rationale: the station-pixel pilot of 9 December 2026 at the 322 retained sites tested per-site calibration against shared structural settings. These two settings, with one value for all sites and no fitting, raised the median correlation with each of four references (surface probes, deeper probes, GSSM and tower evapotranspiration), at 64% to 82% of the sites per reference. Per-site calibration of the two fitted parameters against GSSM gave no such gain. Approved by Yi Yu on 9 December 2026.
- Raise the default diffusivity scale `diff_factor` from 1,000 to 1,500 mm. The value is held in `pysweb.swb.formulation.DEFAULT_DIFF_FACTOR`, which the solvers, the command line, the workflow defaults and the calibration seed read; the example configurations state it, and a configuration that states `diff_factor` keeps its value. It is one value for all sites, chosen under the upstream law from a grid of 60 settings at the 322 station pixels (diffusivity scale 500 to 7,000 mm or the retention-curve value, supply scale 3 to 10 days) that were scored by correlation against cleaned station series (one series per site and depth), GSSM1km and tower evapotranspiration. A setting was selected on the development years of one half of the stations and scored on 2021–2025 at the other half, in 2,000 random splits. The stations alone select 4,500 mm or more with a ten-day scale, which lowers the correlation with GSSM1km by 0.035. Among the settings that keep that correlation, 1,500 mm is selected in 95% of the splits; held out, the median correlation rises against v4 by 0.021 at surface probes, 0.012 at deeper probes and 0.010 against tower evapotranspiration, and by 0.001 against GSSM1km. The supply scale matters little between five and seven days and stays at five. Approved by Yi Yu on 9 December 2026.
- Version the formulation as `swb-implicit-upstream-diffusivity-2p-v5`, record `interface_diffusivity` beside `tau_days` in output and calibration identities, reject v4 calibrations and keep v4 GSSM reference artifacts valid. The root coefficient, the hydraulic functions, the extraction thresholds, the budget terms and the output variables are unchanged.
- For comparison, the column properties `interface_diffusivity = "upper-layer"` and `supply_tau_days = 3` reproduce v4 trajectories exactly in direct calls. Configured workflows always run the defaults.
- Validated on 9 December 2026: the compiled suite passed on Gadi (659 tests); a replay of the station pixel of the 322 retained sites with this kernel reproduces v4 exactly under the earlier settings and, with the two new settings at a diffusivity scale of 1,000 mm, raises the median correlation with surface probes in 2021–2025 from 0.650 to 0.669, with tower evapotranspiration from 0.742 to 0.751 and with GSSM from 0.706 to 0.711, while the unmet share of the requested evapotranspiration falls from 18.2% to 16.7%; the simulate and evaluate stages passed over the full chip of five sites at that scale. With the default of 1,500 mm the compiled suite passed again (660 tests), and the replay of the 322 station pixels with the defaults of this version equals the scores of the calibration to the stored digits. The full-chip stages have not run at 1,500 mm, and the suite itself has not been rerun under v5. See [validation](docs/validation.md).

## Tolerance step of the soil-support rule — 2026-12-08

- Add the optional `partial_hydraulic_area_tolerance` key (a number above 0 and below 1) to `reference_coverage_policy`; it requires `exclude_cells_without_hydraulics`. The key adds a second step that acts only when the strict soil-support rule retains less than the minimum area fraction: a candidate GSSM cell is then also retained when at least the tolerated share of its area has native hydraulic estimates. The hydraulic means integrate over the area with estimates, the GSSM quantiles use the full retained cells, and nothing is filled or capped.
- Rationale: a 1 km GSSM cell overlaps about sixteen native 250 m soil pixels, and under the strict rule one pixel above the 8% organic-matter limit removes the whole cell. Sites with a few organic pixels scattered over the chip therefore lost most of their reference cells while 96% or more of the remaining reference area had estimates.
- Record the second step as `available-native-cells-v3`, with the tolerance, the retained fraction under the strict rule, the number of cells retained with partial estimates (reason `retained_partial_native_hydraulics`), the share of every candidate cell with estimates, and the footprint area without estimates. A site that passes the strict rule derives the same `available-native-cells-v2` artifact, byte for byte, with or without the key, so delivered references are unaffected.
- Dry check on 8 December 2026 with the reference step of the site workflow at the 98 sites of the run of 7 December: all 79 delivered sites reproduce their delivered artifact exactly, 16 of the 19 stopped sites pass with a tolerance of 0.9, and three still stop. The tolerance of 0.9 as a second step was approved by Yi Yu on 8 December 2026; no site has run the complete workflow under it yet. See [validation](docs/validation.md).

## Low-demand rule for long scene gaps — 2026-12-07

- Add the optional `low_demand_gap` table to `[forcing.reconstruction]` (`max_gap_days`, `max_demand_days`). A gap between consecutive scenes that exceeds `acquisition_max_gap_days` is interpolated when it is no longer than `max_gap_days` and holds no more than `max_demand_days` of reference evapotranspiration, where one demand day is the mean daily tall-crop reference evapotranspiration of the temporal partition. Every other long gap stays missing, as before.
- Rationale: Landsat surface reflectance is not produced at solar zenith angles above 76°, and the frozen catalogues of 141 sites between 33° and 60° from the Equator hold gaps of 80 to 144 days in 2014–2020, most of them centred on the winter solstice. Reference demand inside these gaps is small, and the evapotranspiration error of an interpolated fraction scales with that demand.
- Flag the days inside admitted gaps as `low_demand_gap_extended`, record every long gap with its length, demand days and decision in the `low_demand_gap_json` attribute, and write the same record to `low-demand-gaps.json` beside the daily retrieval. A configuration without the table reconstructs exactly as before and writes neither.
- Validated on 7 December 2026: the compiled suite passed on Gadi (636 tests); a dry check on the stored retrievals of 81 sites gave complete development forcing at all 69 sites without a refused gap and at none without the rule; the complete site workflow ran at pilot sites, where the forcing on the filled days agrees with tower measurements. The limits of 160 days and 64 demand days were accepted by Yi Yu. See [validation](docs/validation.md).

## Soil-support rule for physical references — 2026-12-06

- Add the optional `exclude_cells_without_hydraulics` key to `reference_coverage_policy`. A candidate GSSM cell is excluded when any native soil pixel it touches has no hydraulic estimate, either because OpenLandMap has no data there or because organic matter exceeds the 8% applicability limit of the pedotransfer functions. Nothing is filled or capped, the GSSM quantiles and the hydraulic means keep one identical retained footprint, and the existing minimum retained-area fraction applies to the combined exclusions.
- Record the rule as `available-native-cells-v2` with a reason per candidate cell (`insufficient_temporal_coverage` or `missing_native_hydraulics`). Policies without the key derive byte-identical v1 artifacts. Finite hydraulic values outside physical bounds still stop the derivation.
- Dry check at 38 sites that had stopped on missing native porosity: 34 pass with 61–98% of the candidate area retained and valid soil at the station pixel; four sites on organic soils retain 0–13% and stay excluded. See [validation](docs/validation.md).
- Site runs on 6 December 2026: all 34 sites completed every stage, with 61–100% of the candidate area retained as run. The workflow notes now state what the minimum area fraction is measured against (the cells of the prepared support mask) and that site eligibility on soil cover is a separate selection step.

## OpenLandMap no-data encoding — 2026-12-06

- Download OpenLandMap clay, sand and organic carbon as float32, with the Earth Engine mask replaced by an explicit sentinel before download, and ignore the GeoTIFF nodata tag. Raw uint8 downloads carried nodata 0 and filled masked pixels with 255, so true zeros (common for organic carbon at 60 and 100 cm) became missing and masked cells (water and similar) became clay, sand or organic carbon of 255.
- Consequences on the simulation grid, now removed: organic carbon interpolated beside a stored-as-missing zero took the 5 g kg⁻¹ default, which replaced the real deep-layer values and let sand and clay of 255 pass the organic-matter limit, giving porosity above 1 in layers 4 and 5 beside masked cells.
- Reject predictor values outside their physical range (clay and sand 0–100%, organic carbon 0–254 encoded units).
- Include the encoding in the native soil cache key and require it before an exact-subset reuse. Site acquisition requests the reference-grid and chip footprints under the current encoding, because compute stages are offline. The reference step, the preprocessing manifest and the delivered source container use current-encoding caches only; a larger legacy cache in the same directory is never selected.
- The correction leaves the cells without layer-1 hydraulics unchanged. Reference-step stops reported as "Missing native hydraulic porosity within frozen footprint" come from organic matter above the 8% applicability limit and from cells without OpenLandMap data.
- Verified against Earth Engine and stored site inputs; see [validation](docs/validation.md).

## Site heatmap page — 2026-12-04

- Build the site heatmap page from the compact water-balance heatmap, with the initialisation, development and evaluation phases marked and a profile-storage panel. The earlier page restyled a single-panel figure that the heatmap module no longer produces, which stopped the site figure stage.
- Verify the page, its phase annotations, font sizes and exact plotted values with a synthetic station trajectory.

## Implicit daily SWB step — 2026-12-04

- Advance each forcing interval with one backward-Euler step that solves all layer balances together: Newton iteration, analytical tridiagonal Jacobian, backtracking line search and saturation excess routed within the step. Retire the explicit daily update, which overshot hydraulic equilibrium within one day.
- Retain the hydraulic and extraction equations, the two fitted parameters, the budget terms and the output schema. Version the formulation as `swb-implicit-depth-extraction-2p-v4`, reject earlier calibrations and retain compatible immutable GSSM references.
- Verify the Jacobian by central differences, an independently written implicit balance, first-order convergence to a continuous integration, saturation routing, a near-saturated clay profile and step refinement; 619 tests passed in Gadi job 185905067.
- Station-pixel replay at 92 sites: the median surface-layer difference from a finely integrated reference falls from 0.149 to 0.004 m³ m⁻³, and the median soil-moisture correlation with in-situ observations rises from 0.22 to 0.56. See [validation](docs/validation.md).

## Repeated calendar-block spin-up — 2026-10-20

- Add complete, consecutive `spinup.source_years` blocks to both solver backends, calibration and native workflows, retaining leap days and the original output calendar.
- Count repetitions including the retained source block and exclude that block from scoring. Keep memory independent of repetition count by discarding each column's extra warm-up trajectories.
- Retain mandatory convergence gates by default; support explicitly labelled fixed-duration experiments that preserve failed diagnostics without claiming convergence.
- Validate compact histories against expanded histories and verify TOML/API integration; 480 offline tests passed in Gadi job 181730321.

## Daily two-parameter SWB — 2026-10-18

- Use one conservative update per daily forcing record; retain donor/receiver limits, physical bounds and separate actual/unmet E/T budgets.
- Version the daily formulation separately from the subcycled solver and reject its prior calibrations; retain compatible immutable GSSM references.
- Document and verify physical field capacity → available actual 2013 warm-up → 2014–2020 scoring, with repeated-year spin-up only by explicit opt-in.
- Preserve Landsat 8/9 and the 5100 m centre-based chip defaults.

## Native-grid workflow — 2026-10-17

- Preserve Earth Engine source CRS and full affine alignment in downloaded products; retain native soil/reference inputs and grid provenance.
- Default to Landsat 8/9, with Landsat 5/7 opt-in.
- Prepare separate native GSSM calibration and Landsat 30 m UTM simulation grids. Fit area-weighted cell-day errors and transfer four scalar parameters.
- Produce one auxiliary-rich SEB NetCDF and one default/calibrated SWB NetCDF on an automatically verified identical spatial grid.
- Protect a configured holdout boundary in calibration, dT climatology, temporal reconstruction and optional NDVI root-depth statistics. Preserve explicit legacy grid workflows.


## 2026-10-17

- Keep local FANO coarsening compatible with xarray 2026.9.0 while preserving NaN-aware averaging and padded-edge coordinates.

## 2026-10-16

- Preserve Landsat QA in default downloads, enable pixel cloud masking and avoid median compositing of bitfields.
- Require QA during SSEBop scene processing, retain valid zero saturation flags and reject missing requested bands; explicitly support independently pre-masked legacy inputs.
- Add a reusable Collection 2 QA decoder for study adapters and record the QA mode in scene and daily outputs.
- Correct the OpenLandMap organic-matter input to mass percent in the Saxton–Rawls pedotransfer equations (from the AU-Ync pilot).

## 2026-10-11

- Align component notation with the manuscript: `E_s`, `E_t`, `f_t`; use descriptive CLI/API options and prepared filenames.
- Validate legacy input aliases and provenance, reject conflicting duplicates, and preserve numerical model behaviour.

## 0.1.0 — 2026-09-12

- Aligned GitHub, local and Gadi development histories from the Gadi notebook improvements.
- Added declared dependencies, installed CLIs, MIT licence, citation metadata, offline demo and CI.
- Centralized stage orchestration in TOML configuration, with portable shell and notebook clients.
- Integrated custom hydraulic soils and the MLConstraints adapter into the maintained package.
- Added forcing/calendar/grid validation, full-month effective rainfall, final states, explicit water budgets and missing-forcing QC.
- Matched calibration support and geographic weights, seeded optimization and recorded convergence.
- Added atomic NetCDF writing and provenance-based output validation; incomplete Earth Engine downloads now fail explicitly.
- Replaced obsolete implementation plans with current methods, data and migration documentation; revised the scientific logo and README.

See `docs/migration.md` for behavior changes and retained assumptions. This version identifies the package interface; predictive skill requires study-specific validation.
- Preserved observed SSEBop dates at interpolation boundaries and across long gaps; added sparse-scene regression tests and explicit NumPy datetime units.
