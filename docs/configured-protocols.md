# Configured scientific acceptance

The native workflow can enforce an explicit scene inventory, validated L7 preprocessing, development-only initialization, paired forcing support and site-configured evaluation. These options are opt-in; their rules belong in the study TOML and immutable scene manifest. They are rejected by the legacy workflow.

## Scene inventory and preprocessing

Site retrieval and `--prepare-gapfill` can screen Landsat 5 and 7 surface
temperatures before gap filling. Omit the table to disable the screen.
To enable it, supply all eight numeric settings and a daily Celsius `tmax`
file in `forcing.retrieval.meteorology_files`. The site workflow uses the
cell nearest `run.center`. [Decision rules and census evidence](landsat-quality.md#thermal-screen-for-landsat-5-and-7)

```toml
[landsat.thermal_screen]
median_below_K = 35.0
median_above_K = 40.0
pixel_below_K = 45.0
pixel_above_K = 50.0
pixel_minimum_K = 200.0
pixel_maximum_K = 370.0
maximum_failed_share = 0.05
minimum_pixels = 100
```

The optional `landsat.cross_sensor` key accepts `"none"` (default) or `"roy2016"`.
The latter converts Landsat 5 and 7 red and near-infrared surface reflectance
before gap filling and NDVI calculation. [Conversion equations and limits](landsat-quality.md#optional-conversion-to-landsat-8-oli-reflectance)

`[landsat]` accepts `manifest_file`, `wrs = [path, row]`, per-sensor `sensor_windows`, and a `gapfill` table. The JSON manifest has a `scenes` list with `scene_id`, `product_id`, `sensor`, ISO `date`, `path`, `row`, `cloud_cover`, and `file`; L7 records also have `gap_mask_file`. Files contain original C2 DN and named QA bands. The acquisition API verifies product ID, date, WRS and L2SP status against the service. Selection uses lowest catalogue cloud cover then immutable ID per date, overriding the generic workflow's sensor priority. Paths in a JSON scene manifest should be absolute.

`gapfill` specifies `start`, `end`, `max_days`, `max_donors`, `min_common`, `max_window` and `validation`. By default donors are original LE07 observations from the same WRS, matched by local linear regression, and the development boundary rejects later donors. Source optical-mask absence within the footprint, corroborated by zero raw red/NIR, identifies eligible scan gaps; cloud and temperature-only holes remain unavailable. Native donor grids must have the same CRS and affine basis and integer pixel offsets; the northern and southern definitions of one UTM zone count as the same CRS.

Optional keys select the scan-gap module used by the site campaigns: `method = "similar_pixel"` (with `min_similar` and `threshold`), `donor_sensors` (for example `["LT05", "LE07", "LC08", "LC09"]`), `donor_lst_sd_max_K` (reject a donor whose LST difference from the target varies by more than this value), `spatial_max_run` (interpolate the remainder inside the scene), `ndvi_sign_guard = true` (withdraw a filled pixel whose negative NDVI its donor does not show; similar pixels only), `partition = "both"` (process Landsat 7 scenes on both sides of the development boundary; a target and its donors stay on one side) and `skip_complete = true` (write no product for a scene without scan gaps or acquired before the scan-line corrector failed on 31 May 2003; the retrieval then reads its raw file). The validation table accepts `allow_missing_half_years`. The site workflow reads the same table: Landsat 7 scenes enter its retrieval only when the plan lists `LE07` in `run.sensors` and this rule covers every selected Landsat 7 scene.

The validation table specifies `years`, `stripe_shift_rows`, `border_pixels`, `crop_pixels`, `min_scored_pixels`, `minimum_fill_fraction`, `LST_RMSE_max_K`, `LST_absolute_bias_max_K`, `NDVI_RMSE_max`, `minimum_passed_scenes`, and optionally `test_scene`. With the default `test_scene = "first_scorable"`, the least cloudy scene of each half-year that holds `min_scored_pixels` scored pixels is tested (unscorable scenes are skipped and recorded); `"least_cloudy"` tests the least cloudy scene only. Passing requires the configured total and at least one scene from each year. Withheld thermal and NDVI errors must pass before any filled product enters retrieval. Written float32 originals are compared exactly; each band retains donor/method/window/sample-count fields. Input, product and acceptance identities are checked when consumed. See [gap-fill method](landsat-gapfill.md).

### Merged site catalogues

Use `pysweb site-catalogue merge` to combine previously downloaded Landsat 5, 7, 8 and 9 scenes for one site. The merge checks site identity when present (another spelling of the same site in an older catalogue has to be listed with `--accept-identity`), required fields and WRS, then keeps the requested sensors and inclusive date windows. Retained scenes must have unique IDs, paths and filename stems. Each scene needs its original file and a native receipt with a checksum, matching record, extent and band order. Landsat 7 also needs its mask and a mask receipt that matches the contract of the mask download (scene, recipe, projection of the scene receipt, extent and bands). `--required-years` checks that each named year has a scene. The merge records source catalogue and ledger hashes. An existing output must agree apart from its creation time.

Pass the original grid-defining scene as `--template` and set `landsat.manifest_file` to the merged output. A site plan with `acquire_missing_sources` uses the catalogue’s `template_file` even when earlier scenes sort first. With no stated template it uses the first scene as before. Retained-input plans continue to use the template in the TOML. For full Landsat acquisition, the `sources` key selects offline verification. It checks sensor windows, exact scene contracts and the bytes of every scene and mask before writing the download ledger. A failed check identifies the file that would require a download. Sample acquisition still uses Earth Engine.

Run the site workflow with `--prepare-gapfill` to prepare Landsat 7 products offline under the site lock. The pre-run writes counts and timing to `gapfill-prepared.json`. Retrieval selects the same scene and donor pools and checks the products in `l7_preprocessed` against their original validation and product receipts. [Command examples](../pipeline/stations/README.md#merge-existing-scene-catalogues)

## Forcing and native acquisition

`[forcing.reconstruction]` specifies `acquisition_max_gap_days`, `original_max_gap_days`, `window_days`, `minimum_samples` and `boundary_carry`. Reconstruction is retrospective and occurs independently on either side of the development boundary. Explicit boundary carry uses only the same partition; it cannot supply a pre-launch L8 history. The optional key `partition` (default `"development"`) can be set to `"none"`: the whole calendar is then reconstructed as one series, scenes after `development_end` inform days before it, and long gaps are judged on the whole record. Use it for data records, whose continuity across the boundary matters, and keep the default where forcing after the boundary must stay withheld. Raw scene support, original support, spatial filling, boundary extrapolation, extended acquisition gaps and reconstruction flags accompany the daily fields. Neither missing rain nor invalid forcing is turned into zero. The optional table `[forcing.reconstruction.low_demand_gap]` (`max_gap_days`, `max_demand_days`) admits a scene gap above `acquisition_max_gap_days` when the gap is no longer than `max_gap_days` and the tall-crop reference evapotranspiration strictly inside it does not exceed `max_demand_days` times the mean daily value of the same temporal partition. Partitions should cover whole years so that this mean is free of seasonal bias. Negative daily demand counts as zero and missing demand admits nothing. Admitted days are flagged `low_demand_gap_extended`; each long gap and its decision are written to `low-demand-gaps.json`.

`[forcing.precipitation_qc]` specifies `small_negative_tolerance_mm` and `maximum_annual_correction_mm`. Only finite negatives within that bound become zero. Larger negative or nonfinite values become unavailable. Native corrections and flags are retained separately from the unchanged raw download, with an annual per-cell acceptance check.

`[forcing.precipitation]` is optional. `effective_rainfall` is `"smith1992"` (the default: the monthly effective-rain factor) or `"none"` (all of the precipitation enters the soil column, a negative daily value counting as no rain). `product` names the precipitation product; the precipitation file must state the same name in the attribute `product` of its variable, as files written by `pysweb.met.gsmap` do. The file itself is the `precipitation` entry of `forcing.retrieval.meteorology_files`. A configuration that holds this table alone of `[forcing]` needs no `run.holdout_start`: it sets the rain product and the rain rule of a run of the global workflow. There the product is `"gsmap-v8-gauge-adjusted"` by default and `"era5-land"` on request, each downloaded by the stage `prepare`, and `"none"` is the default rain rule of a run at a point.

Under `[model]`, `extraction_threshold = "wilting-point"` runs without the dry factor of the reference artifact, and `site_calibration_file` names a site calibration record, which adds the scenario `calibrated` (see [Optional site adjustments](swb-formulation.md#optional-site-adjustments)). The record sets the threshold base of its own scenario and `extraction_threshold` that of the scenario `default`. Both are refused with an enabled calibration or an enabled spin-up.

A configured study states the dry bound of the upper soil by a reference record (`model.reference_file`). The study is recognised by forcing settings beyond those of the rain, by a repeated spin-up or by a site calibration record. Such a run reads no aridity index, so its compute stages need no connection; without a record it takes the dry factor of the package, half the wilting point. A study takes the aridity rule, the default of a plain run of the global workflow, by a record that `pysweb dry-bound` writes, or by its own word `dry_bound = "aridity"` under `[model]`, which reads the index in the stage `preprocess` ([guide](../pipeline/global/README.md#rain-and-dry-bound)).

`[forcing.retrieval]` specifies `acquisition_extent`, `meteorology_extent`, `meteorology_raw_dir`, `meteorology_stack_dir`, `meteorology_end`, `climatology_start`, `climatology_end`, `dem_file`, `scene_cache_dir`, `template_file`, a `meteorology_files` mapping and a `padding` table. Required meteorology mappings are `tmax`, `tmin`, `rs`, `ea`, `et_tall_crop` and `precipitation`, pointing to explicit native daily NetCDF files. Dates must cover both actual simulation and complete development climatology years. The stacks span `climatology_start` to `meteorology_end`; an optional `meteorology_start` names an earlier first day for a simulation with warm-up years ahead of the climatology period, which itself stays as configured. Stacks with an earlier first day have to be supplied, because the acquisition of missing sources builds them from `climatology_start`. The preparation stage uses monthly containers of original ERA5 daily bands, expanding temporary daily files under `PBS_JOBFS` or `TMPDIR`. DEM coverage includes the full exported ERA5 cell footprints. Downloads record the original source grid and checksum; verified samples can be reused by the complete acquisition.

The padding table contains `primary_bounds`, `comparison_bounds`, their `crs`, `maximum_fallback_fraction`, `minimum_agreement` and `maximum_p99_difference`. It screens cold-anchor fallback and compares fixed retrieval windows on the actual preparation grid. Rejected scenes contribute no ET observations. The dT climatology evaluates each development year's matching month/day before averaging; February 29 uses February 28 and March 1 from every year. It never uses holdout meteorology. Set `forcing.retrieval.require_supported_start = true` for a workflow whose start must be the first accepted observation. If the requested start is earlier, retrieval writes `scene-calendar.json` and stops before reconstruction so the scientifically supported start can be frozen. Both sensor workflows should select the same native `template_file` and shared cache location. Cache identities include inputs, padding, climatology, software and output template.

## Paired support and initialization

For complete multi-year blocks, use the [calendar-block spin-up interface](multiyear-spinup.md).
It keeps source forcing and output dates unexpanded. The `source_year` interface
below remains available with its original artificial-prefix semantics.

The usual Landsat 8/9 workflow runs alone. `forcing.peer_runs` is optional and should be set only for an explicitly requested comparison. For runs beginning in 2013, the default calibration scoring start is 2014-01-01, so available 2013 forcing supplies initialisation. Both calibration and normal runs (including `calibration.enabled = false`) start at physical field capacity, run the available 2013 record once and carry its state into 2014 without resetting. Resolved plans record the initialization and analysis windows; final SWB products preserve the actual calendar and mark warm-up days with `is_warmup`. Configured evaluation defaults to the analysis start. Omit `[spinup]` or leave `spinup.enabled = false` for this default pathway: there are no artificial years or mandatory repeated-cycle gates. Incomplete calendar-year coverage is acceptable when the available daily prefix is complete from the chosen start. This is an initial-state assumption, not a claim of convergence from arbitrary profiles. See [the actual-2013 warm-up example](../pipeline/global/calibration.toml). The repeated-year protocol below is an additional explicit option with its own complete-year and convergence requirements.

`forcing.peer_runs` lists the other run directories for a paired comparison. **Preprocess both runs before calibrating either.** Each run writes its own complete development forcing/physical-soil mask on both preparation grids. Initialization intersects corresponding masks with exact coordinates and CRS, preserving missing holdout forcing without using it to select cells. OpenLandMap's optional `soil.maximum_organic_matter_percent` also rejects hydraulic estimates outside the configured pedotransfer applicability domain.

```toml
[spinup]
enabled = true
source_year = 2014
repeats = 18
tolerance = 0.005
minimum_fraction = 0.99
solver_backend = "numba"
```

A source year must be complete, non-leap and inside development. Its repeated days rotate to finish immediately before the actual start's calendar phase. Artificial reference observations remain missing. Wet and dry initial states are simulated through the day before scoring; every layer must agree within tolerance in the required fraction of admitted cells. The gate runs for default and calibrated parameters on both coarse and fine grids. Failure requires extending development-only initialization and refitting. Repetition establishes numerical convergence, not the true historical state.

Normal simulations initialize each layer at physical field capacity (wilting point plus available water capacity). The default `spinup.convergence_mode = "wet_dry"` tests independence from empty and saturated initial profiles. An explicitly selected `convergence_mode = "field_capacity_cycles"` instead compares field-capacity starts after N and 2N repeated years, followed by the identical real initialization prefix. It retains the configured layer tolerance, admitted-cell fraction and coarse/fine default/calibrated gates. This narrower test assesses warm-up length under the chosen field-capacity initialization; passing does **not** establish independence from extreme initial states. Receipts identify the mode and its interpretation. The production trajectory still uses N repeats.

When repeated-year spin-up is selected, initialization dates are removed from final products. Without it, actual 2013 remains available in the output but is excluded from calibration and scored evaluation. An `initial_history_valid_<scenario>` field preserves their validity, so evaluation still requires a continuous trajectory. Actual states continue through the development/holdout boundary without resetting.

## Benchmark, fit and verify

The optional `benchmark` stage loads the exact calibration problem and measures warmed objectives plus two population evaluations. It writes timing, input/software identity, cell-day counts and conditional generation projections. It saves no fitted parameters. Run it within an appropriate compute allocation before choosing a production allocation.

```sh
pysweb workflow --config site.toml --stages benchmark
pysweb workflow --config site.toml --stages calibrate
pysweb workflow --config site.toml --stages run
```

Set `calibration.serial_polish = true` to preserve a converged `calibration_de.csv` and run serial bounded L-BFGS-B polishing. Unsuccessful or worsening polishing retains the DE vector. The lower-level `pysweb.swb.calibrate(polish_file=..., **same_inputs)` can use a separate allocation; input/config/software identities must match, while workers and output path can differ. Bounds, bound hits, convergence and polishing provenance are retained.

Coarse paired simulations independently reproduce the area-weighted cell-day loss and observation count. The acceptance receipt binds the parameter CSV, development files, paired support, scientific settings and package source. Changed inputs invalidate acceptance. Final numerical gates check complete admitted development histories, bounds, budget closure and profile-storage differences. Final SEB/SWB CRS, affine, shape and coordinates must match exactly. Fine-to-coarse transfer remains a diagnostic and never retunes parameters.

## Evaluation

`[evaluation]` contains the fixed `longitude`, `latitude`, `depth_interval_mm`, `scoring_start`, `observations_file`, optional `regimes_file`/`regime_column`, `pairs` and `phases`. Each pair names a model column, observed column and units; phases map names to inclusive ISO date pairs. Site labels, depth rules and scoring windows are configuration, not package constants.

Point extraction transforms the fixed coordinate into the output CRS, uses its nearest native cell and requires membership in the frozen support mask. It reports layer start states and daily endpoint means, using stored final state for the last endpoint. Storage weights are exact layer overlaps with the configured interval. Evaluation requires cumulative forcing validity and reports own/common-date annual and pooled sample counts, RMSE, MAE, bias, unbiased RMSE and Pearson correlation. Undefined statistics remain missing. `aggregate_probe_storage` handles explicit fixed-probe weights, joint QC and sample thresholds; `evaluate_series` accepts arbitrary workflow/scenario dictionaries for cross-workflow common-date comparisons. The package does not infer irrigation labels or make a point observation representative of a whole GSSM cell.

`pysweb.forcing.write_seasonal_seb` writes the required same-parameter control forcing in bounded spatial blocks. Its circular 365-day ET-fraction climatology uses only configured development dates, a fixed ±15-day neighbourhood by default, and at least two distinct contributing years per pixel/bin. February 29 averages adjacent climatology bins. Actual NDVI, component partition and reference ET remain unchanged. Feed that separate control SEB through the same native preprocessing, convergence and simulation APIs; reuse primary parameters for the fixed control. Any separately calibrated control must receive its own fit and acceptance receipts.

For the revised SWB, set `model.reference_file` to the frozen GSSM reference JSON and retain the same file for both scenarios and all initialisation gates. `model.max_root_depth` is fixed at 1000 mm by default. Calibrations contain only diffusivity and root beta; obsolete max/min bounds and factors raise migration errors. Native preparation freezes the reference population before initialisation.

### Explicit analysis start without calibration

`run.analysis_start` records the first scoring date independently of whether calibration is enabled. It must be inside the simulation window and before the holdout boundary, and must agree with enabled calibration or repeated-block scoring. The actual prefix is retained in output and marked `is_warmup`; it does not establish initial-state independence. The [station workflow](../pipeline/stations/README.md) uses this setting and verifies the initial physical field-capacity state, complete calendar, single default scenario, numerical acceptance and exact SEB/SWB grid identity.
