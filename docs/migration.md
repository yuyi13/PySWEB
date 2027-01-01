# Migration to the maintained package

## Six-value site calibration and the supply timescale (1 January 2027)

Existing configurations, commands and site calibration records need no change and give the values they gave. The package code changes, so every stage receipt made under an earlier source is stale, and new records carry another checksum of the code.

- **Supply timescale.** A run that should use another time scale of the supply limits than 5 days states it in whole days: `--supply-tau-days` of `pysweb swb-run` and `pysweb swb-calibrate`, or `supply_tau_days` under `[model]`. A calibration file made under 5 days is refused under another value, so fit again after changing it. Code that set `supply_tau_days` in the properties of a column and called the solver directly keeps working.
- **Six values for one site.** Write a record with `schema_version = "site-parameters-v3"`, the keys of a version-2 record without `diffusivity_scale`, and `root_beta`, `supply_tau_days`, `diff_factor` and `drainage_slope`. `pysweb swb-run --site-calibration-file` and `pysweb collection-rerun --site-calibration-file` apply it. Leave the options of these 6 values out of the call, or give the values of the record: an option that states its default is a statement as well.
- **Workflows keep 2 bounds.** The station workflow and `model.site_calibration_file` of a workflow take records of versions 1 and 2. For six values, run the default scenario with the workflow and apply the record with `pysweb swb-run` or, for the files of a collection, with `pysweb collection-rerun`.
- **A record of version 1 or 2 with one of the 4 further keys** is refused. Remove the key, or write a six-value record.
- **Files of a collection that were computed again with six values** name the version of their record in `sweb_site_calibration_version`, and their headers give the root coefficient, the timescale, the diffusivity length, the fixed scale and the drainage slope in the attributes that all files have. A rerun from the headers alone gives the files back. Release 0.1.0 refuses these files as files with a setting that it does not know, so compute them again with this version. They take a six-value record only.
- **A header whose supply timescale is no whole number of days** is refused by `pysweb collection-rerun`. No released file states one.

## Defaults of 28 December 2026

| Setting | Before | Now | To keep the former results |
|---|---|---|---|
| Dry bound of a run of the global workflow | The wilting point in every layer | The aridity rule: in the upper soil, half the wilting point up to an aridity index of 0.4, the wilting point from an index of 0.5, and a straight line between; the stage `preprocess` writes the record to `dry_bound/reference.json` | `dry_bound = "wilting-point"` under `[model]` |
| Dry bound of a run without a reference record on files (`pysweb swb-run`, `swb-calibrate`, `demo`), on the legacy grid, or in a configured study | The wilting point in every layer | Half the wilting point down to 15 cm, three quarters between 15 and 30 cm, the wilting point below | `pysweb swb-run --extraction-threshold wilting-point`, or `extraction_threshold = "wilting-point"` under `[model]`, where no calibration and no repeated spin-up is enabled. `pysweb swb-calibrate` and `pysweb demo` have no such option; a fit on the wilting point takes a reference record with a dry factor of 1, which `pysweb dry-bound --aridity-index 0.5` writes |
| Rain of the global workflow | ERA5-Land | GSMaP, downloaded by the stage `prepare` to `inputs/met/gsmap/` | `[forcing.precipitation]` with `product = "era5-land"` |

- A run that names a reference record (`model.reference_file`) keeps the factor of its record. The station workflow always names one, and it names its precipitation file, so station runs are unchanged.
- A run folder of the global workflow that was prepared before holds no record of the dry bound. The stage `run` then stops and names the 2 ways on: run `preprocess` again, which reads the aridity index, or name a bound that needs no record.
- The stage `preprocess` of a run that names no dry bound now asks Earth Engine for the aridity index, also where soil, rain and ET are files of your own. `model.aridity_index` states the index in its place.
- A run folder of the global workflow that was prepared before holds the rain of ERA5-Land alone. The stage `preprocess` then stops and names the 2 ways on: run `prepare` again for GSMaP, or name the rain of ERA5-Land.
- A calibration file that was fitted without a reference record carries the earlier identity `physical-unadjusted` and is refused by a run with the new default, with the message that a recalibration is required.
- `[forcing.precipitation]` alone needs no `run.holdout_start`.

## Repository layout of the RECAP model category (28 December 2026)

The repository follows the layout of a RECAP model: the package, tutorials, a pipeline, tests and guides. No equation changed. Two defaults changed the same day, by decision of Yi Yu: the dry bound, and the rain product of the global workflow ([below](#defaults-of-28-december-2026)). Every removed script forwarded to a package entry point, which the `pysweb` command now reaches directly.

| Before | Now |
|---|---|
| `workflows/1_ssebop_prepare_inputs.py` | `pysweb ssebop-prepare` |
| `workflows/2_ssebop_run_model.py` | `pysweb ssebop-run` |
| `workflows/3_sweb_preprocess_inputs.py` | `pysweb swb-preprocess` |
| `workflows/4_sweb_calib_domain.py` | `pysweb swb-calibrate` |
| `workflows/5_sweb_run_model.py` | `pysweb swb-run` |
| `workflows/6_plot_results.py heatmap` and `time-series` | `pysweb heatmap` and `pysweb time-series` |
| `workflows/ssebop_runner_landsat.sh --config FILE` | `pysweb workflow --config FILE --stages prepare,ssebop` |
| `workflows/sweb_domain_runner.sh --config FILE` | `pysweb workflow --config FILE --stages preprocess,calibrate,run` |
| `workflows/run_site.py --plan FILE` | `pysweb site --plan FILE` |
| `workflows/evaluate_site.py --plan FILE` | `pysweb site --plan FILE --stages evaluate` |
| `workflows/finalise_site.py --plan FILE` | `pysweb site --plan FILE --stages finalise` |
| `python -m pysweb.site_catalogue merge` | `pysweb site-catalogue merge` (the module form still works) |
| `workflows/local/run_site.sh` | `pipeline/stations/run_site.sh` |
| `workflows/hpc/gadi/submit_sites.py`, `verify_allocation.py` | `pipeline/stations/hpc/gadi/` |
| `workflows/README.md` | `pipeline/stations/README.md` |
| `spec/3_sweb_mlcons_preprocess_inputs.py` | `pysweb swb-preprocess --soil-source mlcons` |
| `spec/5_sweb_mlcons_run_model.py` | `pysweb swb-run` |
| `spec/sweb_mlcons_runner.sh --config FILE` | `pysweb workflow --config FILE --stages preprocess,calibrate,run`, with `[soil] source = "mlcons"` or `"custom"` in the file |
| `spec/README.md` | `docs/own-data.md`, `docs/soil-inputs.md` and `tutorials/02_use_your_own_soil.md` |
| `examples/workflow.toml` | `pipeline/global/workflow.toml` (its example place is now the Narrabri University Farm) |
| `examples/2013-warmup.toml` | `pipeline/global/calibration.toml` |
| `examples/custom-soil.toml` | `pipeline/global/custom-soil.toml` |
| `examples/outputs/` | Every run writes to an `outputs/` folder, which Git ignores |
| `notebooks/01_run_pysweb.ipynb` | `pysweb demo` and `tutorials/01_run_the_model.py` |
| `notebooks/02_plot_heatmap.ipynb`, `03_plot_time_series.ipynb` | `tutorials/04_plot_the_results.py` |
| `docs/assets/pysweb-logo.png` | The RECAP banner in `docs/assets/recap/` |

Points to carry forward:

- **`pysweb demo`** writes to `outputs/demo` by default; it wrote to `examples/outputs/demo`. Give `--output-dir` to keep the earlier place.
- **Own soil.** `soil.source = "custom"` also reads a folder of GeoTIFFs (`soil_<property>.tif`, one band per layer, with `soil.layer_bottoms_mm`) and a profile table (CSV). NetCDF inputs give the values that they gave before. Two things differ at the edges: a folder that holds 2 files of one property, for example `soil_porosity.nc` and `soil_porosity.tif`, is refused, where the NetCDF was read before; and the input manifest of a preparation lists the soil files of the folder that were read, where it listed every NetCDF of the folder.
- **Version.** `pysweb.__version__` and `pysweb --version` report the version of the code that runs: a clone or a frozen copy reads the number from its own `pyproject.toml`, and an installed package reads the record of its installation.
- **Receipts.** The package files changed, so the source identity changed, and the stages of an existing working folder run again under this version, as after every change of the package. `pysweb/site_sources.py` is unchanged byte for byte, so the receipts of downloaded sources stay valid and nothing is downloaded again.
- **Launchers.** `pipeline/stations/run_site.sh` and a generated Gadi job run the package of their own source wherever they are started (`python -P`), where a copy of the package in the current folder could take its place.
- **Gadi adapter.** A job runs the checker and the station command of its source archive. Submit an archive with the adapter of the same commit: an archive from before this change holds its own adapter in `workflows/hpc/gadi/`, and the new adapter stops such a job with a message.
- **Installation.** The removed scripts put the repository on the search path themselves and ran from a clone without an installation. The `pysweb` command exists once the package is installed (`python -m pip install -e .` in the clone); without an installation, `python -m pysweb <command>` runs from the root of the clone.
- **A legacy hint.** `SsebopAuConfig.worldcover_path`, which no code reads, named a folder on one computing system by default. It now holds a description of the file.
- **Scripts of your own** that called a removed file by its path need the command of the table. Imports of the package are unchanged: no module was moved or renamed.

## Site calibration record on the reference thresholds (21 December 2026)

Existing configurations and version-1 site records need no change and give the same values as before; a scenario with a site record now also writes `extraction_threshold` on the reference base. The package code changes, so every stage receipt made under an earlier source is stale.

- To fit a site on the reference thresholds, write a version-2 record (`schema_version = "site-storage-bounds-v2"`) with `extraction_threshold_base = "reference"`. The fit must then use the dry factor of the site's reference artifact (`dry_reference_factor` of `reference_properties`), applied with the depth weights of `extraction_thresholds` before the site factor, or the fitted factor loses its meaning.
- A version-2 record with `extraction_threshold_base = "wilting-point"` is the version-1 record under another schema; its content, and so its `artifact_id`, differs.
- A record states its base for its own scenario only: the scenario `default` keeps `model.extraction_threshold` of the configuration.

## Corrections to the rebuild of a package (19 December 2026)

Existing configurations need no change and give the same values as before. Four behaviours differ: a rebuild stops when stored NDVI values would be lost; a rebuild plan whose destination or working folder lies inside the package it reads is refused; an unknown `forcing.reconstruction.partition` is refused when the configuration is read; and `partition = "development"` written out has the science identity of an absent key, so the stage receipts of a run that wrote the default out are stale. A product rebuilt before this correction from a package made as one series, under the default rule, carries `reconstruction_partition = "none"` on split values; the rule that was used is in `rule.partition` of its `provenance/forcing-rebuild.json`.

## Site calibration of the storage bounds and GSMaP precipitation (19 December 2026)

Existing configurations need no change and give the same values as before. The package code changes, so every stage receipt made under an earlier source is stale and the stages run again on the next run.

- To run without the dry factor of the reference artifact, add `extraction_threshold = "wilting-point"` under `[model]`. The reference file stays in the plan, because the site workflow still validates it.
- To add a site-calibrated scenario, write a site calibration record (see "Optional site adjustments" in `docs/swb-formulation.md`) and name it with `site_calibration_file` under `[model]`. The product then holds `rzsm_default` and `rzsm_calibrated` with their budgets, about twice the size of a product with one scenario. A site calibration cannot be combined with `calibration.enabled = true`.
- To use GSMaP rain, write the file with `python -m pysweb.met.gsmap`, name it under `[forcing.retrieval.meteorology_files]` as `precipitation`, and add `[forcing.precipitation]` with `product = "gsmap-v8-gauge-adjusted"`. Add `effective_rainfall = "none"` to pass all of the rain to the soil column. GSMaP covers 60°S to 60°N and starts in January 1998.
- A delivered package can take these settings without a new retrieval through `rebuild_from_package` (see `docs/workflows.md`).

The evaluation and figure stages of the site workflow still describe the scenario `default` only.

Points to know before adding the keys:

- A native configuration with a `[forcing]` table needs a development boundary (`run.holdout_start`). The table `[forcing.precipitation]` alone is the exception since 28 December 2026: without a boundary it sets the rain product and the rain rule and leaves the run otherwise as it was, and with a boundary the run follows the configured protocols as before.
- An explicit default (`extraction_threshold = "reference"`, `effective_rainfall = "smith1992"`) gives another science identity than an absent key, which costs a recomputation and nothing else.
- The site options (`site_calibration_file`, `extraction_threshold = "wilting-point"`) are refused together with `calibration.enabled = true`, with an enabled `[spinup]` (its convergence gate runs with the reference thresholds) and, for a record, with `grid_mode = "legacy"`.
- A record may state the rain input of its fit under `precipitation` (`product`, `effective_rainfall`); the site workflow then requires the same input in the plan, and the site of the record must be the site of the plan.

## Continuous reconstruction of the daily ET fraction (18 December 2026)

Existing configurations need no change. Add `partition = "none"` under `[forcing.reconstruction]` to reconstruct the ET fraction and NDVI of the whole record as one series. The key enters the science identity, so the retrieval and all later stages of a site run again; the package code changes as well, so every stage receipt made under an earlier source is stale. Scores up to `development_end` then rest on forcing that also used later scenes.

A delivered package can take the new rule without a new retrieval: write a plan with `rebuild_from_package` (see "Rerun of a delivered package with another reconstruction rule" in `docs/workflows.md`), a configuration that differs from the one of the package in the partition only (work root and `model.reference_file` are paths and may differ), and a new destination. The new package carries its own receipts under the current source; its `acquisition_inputs.json` and `forcing-rebuild.json` name the package it came from.


## Landsat 7 gap-fill test scene (16 December 2026)

The gap-fill acceptance now tests the least cloudy scene of each half-year that can be scored (`test_scene = "first_scorable"`, the default). Existing configurations need no change. Add `test_scene = "least_cloudy"` under `[landsat.gapfill.validation]` to reproduce a run made before this change. The package code changes, so every stage receipt made under an earlier source is stale and the stages run again on the next run. An explicit `test_scene = "first_scorable"` gives a different gap-fill identity from an absent key, which only costs a recomputation.

## Storage maps of the site evaluation cover the whole column (10 December 2026)

`export_maps` integrated the monthly storage maps over 30 to 750 mm at every site; the default is now the whole model column (0 to 1000 mm for the five layers), and `map_metadata.json` records the interval. A package written before this change holds storage maps of the earlier interval in `evaluation/maps_<year>.npz`; its ET maps, products, point series and scores are not affected. To reproduce an earlier map, pass `storage_interval_mm=[30, 750]`. The 322 packages of the SWEB global collection were amended on 10 December 2026 (see `provenance/amendment_20261210_storage_maps.json` in each package).

`pysweb.visualisation.site_overview` draws one figure per site from the evaluation folder of a package; the site workflow still writes its separate figure pages until its figure stage is changed.

## Tolerance step of the soil-support rule (8 December 2026)

`reference_coverage_policy` accepts the optional number `partial_hydraulic_area_tolerance` together with `exclude_cells_without_hydraulics`. Existing plans and artifacts are unaffected. A plan that adds the key has a new science identity and recomputes its stages; where the strict rule retains the minimum area, the derived reference is the same `available-native-cells-v2` artifact as before, and where it does not, the reference is a new `available-native-cells-v3` artifact. Readers of reference artifacts accept all three policy versions. See the [workflow notes](../pipeline/stations/README.md).

## Low-demand rule for long scene gaps (7 December 2026)

`[forcing.reconstruction]` accepts the optional table `low_demand_gap` with `max_gap_days` and `max_demand_days`. Existing configurations are unaffected: without the table the reconstruction and its outputs are unchanged. A configuration that adds the table has a new science identity and recomputes its stages; its daily retrieval carries the flag `low_demand_gap_extended` and the file `low-demand-gaps.json`. The rule needs the daily reference demand and is available in the site workflow (`run_scene_workflow`); the older `reconstruction_protocol` path of `pysweb.ssebop.api` stops with a clear message when the table is present.

## Soil-support rule for physical references (6 December 2026)

`reference_coverage_policy` accepts the optional boolean `exclude_cells_without_hydraulics`. Existing plans and artifacts are unaffected: a policy without the key derives the same `available-native-cells-v1` artifact as before, and strict plans without a policy are unchanged. A plan that adds the key has a new science identity, derives a new `available-native-cells-v2` reference and recomputes its stages. See the [workflow notes](../pipeline/stations/README.md).

## OpenLandMap no-data encoding (6 December 2026)

Native OpenLandMap predictors are now stored as float32 with NaN only where Earth Engine masks the asset; zeros are values. Retained soil caches written earlier (uint8, `_FillValue` 0, masked cells 255) are ignored: the cache key includes `openlandmap_encoding = float32-explicit-sentinel-v2`, and every reader requires that attribute. Rerun the acquisition stage of an existing site before any compute stage; it downloads the reference-grid and chip footprints again into `inputs/soil_native`, beside the legacy files, which are left in place and excluded from the delivered source container.

Soil hydraulic fields change in layers 4 and 5 where organic carbon is zero or adjoins a zero, and beside masked cells; layer-1 fields and physical references are unchanged where they were valid. Regenerate products in a new output directory. The module change alters the site-workflow source identity, so every stage of an existing site is recomputed.

## Upstream interface law and five-day supply scale (9 December 2026)

`swb-implicit-upstream-diffusivity-2p-v5` changes two fixed settings of the soil-water kernel. Diffusive exchange across a layer interface uses the diffusivity of the layer the water leaves, so upward flux follows the wetter lower layer; v4 used the upper layer in both directions. The time scale of the supply limits on evaporation and root uptake is five days; it was three. The implicit daily step, the hydraulic functions, the depth-dependent extraction thresholds, the two fitted parameters, the budget terms and the output variables are unchanged. See the [formulation](swb-formulation.md) and its [validation](validation.md).

Use a new output directory and regenerate trajectories; refit diffusivity and root beta where a calibration is used. V4 fitted coefficients are rejected, because both settings change the response to the fitted parameters. Existing immutable GSSM p01/p99 artifacts remain accepted without rewriting their hashes. Outputs and calibration files carry the new attribute `interface_diffusivity` beside `tau_days`. Products written by v4 are evaluated with their pinned source. For comparison, a direct call with the column properties `interface_diffusivity = "upper-layer"` and `supply_tau_days = 3` reproduces a v4 trajectory exactly; configured workflows offer no such switch.

## Implicit daily step (4 December 2026)

`swb-implicit-depth-extraction-2p-v4` advances each daily record with one backward-Euler step solved by Newton iteration. The hydraulic equations, depth-dependent extraction thresholds, three-day supply relaxation, physical field-capacity initialisation, zero-to-porosity physical bounds and the two fitted parameters are retained. The explicit daily update of v2 and v3 is retired. See the [integration scheme](swb-formulation.md) and its [validation](validation.md).

Use a new output directory, refit diffusivity and root beta, and regenerate trajectories. V3 fitted coefficients are rejected because the integration scheme changes the response to `diff_factor`. Existing immutable GSSM p01/p99 artifacts remain accepted without rewriting their hashes. Output variables are unchanged; `substeps` now reports the number of implicit steps used in each interval. Products written by earlier formulations are evaluated with their pinned source.

## WorldCover FANO default (22 October 2026)

New SSEBop retrievals use `tcold_method="worldcover_fano"`, with a required ESA WorldCover v200 land-cover raster. Preparation downloads `dem/worldcover_v200_2021.tif`; configured native runs pass it automatically. Standalone runs need `--landcover`. Existing prepared inputs can acquire the additional raster through `pysweb.io.acquisition.acquire_worldcover`, using the complete scene/reference extent and the existing Earth Engine project.

This changes reference selection, fine/coarse branch selection and smoothing, so it intentionally changes temperature and ET values. Recompute upstream forcing and recalibrate for new experiments. Keep previous outputs and parameter fits together. To reproduce the previous calculation, select `tcold_method="legacy"` explicitly. The existing `tcold_fano_local_xr` and `tcold_fano_simple_xr` numerical helpers retain their legacy behavior.

The new diagnostic `cold_boundary_fallback_fraction` measures scene-scalar contribution after branch selection and smoothing, rather than the former coarse-hole indicator. Scene cache keys include the selected method/settings and land-cover contents. Native acquisition padding defaults to 14400 m (previously 6000 m); existing explicit padding remains honored and must be checked. [Methods](methods.md#land-cover-aware-fano-cold-boundary) documents the WorldCover crosswalk, 2021 epoch and differences from OpenET.

## Explicit repeated-spin-up switch (21 October 2026)

Repeated forcing is disabled by default. Set `[spinup] enabled = true` to enable
the existing single-year or multi-year protocol. An omitted or false `enabled`
key leaves repetition disabled even when source years and a repetition count
are present. This allows the settings to remain in a study configuration while
the experiment is switched off. Actual run dates, physical field-capacity
initialisation and explicit calibration windows remain unchanged.

Update earlier repetition configurations by adding `enabled = true` when using
this branch. Direct column calls likewise use
`spinup={"enabled": True, "source_years": [2014, 2015], "repeats": 10}`.
The existing component CLI/API `spinup_source_years` option is itself an explicit
request to enable repetition. See [usage and disabled behaviour](multiyear-spinup.md).
The daily physical equations and formulation identity are unchanged by this edit.

## Depth-dependent extraction thresholds (21 October 2026)

`swb-daily-depth-extraction-2p-v3` applies the frozen GSSM-to-WP dry ratio to extraction in 0–5 and 5–15 cm, uses the midpoint of adjusted and hydraulic WP in 15–30 cm, and retains WP below 30 cm. The continuous three-day supply relaxation, physical field-capacity initialisation, conservative flux update and zero-to-porosity physical bounds are retained. See the [equations, upper-bound assessment and limitations](swb-formulation.md).

Use a new output directory and refit diffusivity and root beta. V2 fitted coefficients are rejected because the extraction equation changed. Existing immutable GSSM p01/p99 artifacts remain accepted without rewriting their hashes. Output diagnostics now include `below_reference_days_layer_*` for every layer, and calibration/product identities include `extraction_threshold_profile` and `physical_upper_bound`. The reference remains an empirical surface constraint; its depth transfer does not establish physiological validity or improved predictive skill.

The depth-dependent physics also applies when repeated spin-up is enabled; the switch controls initialization only.

## September 2026 baseline

GitHub and Gadi shared commit `e96879a`; the local checkout was four commits behind. Gadi additionally contained notebook/PBS improvements. Those two files were committed as `3fb0f23`, then GitHub, local and Gadi were fast-forwarded to that baseline before this update. This preserves the latest development rather than replacing it with an older checkout.

## Architecture and paths

| Previous surface | Current surface |
|---|---|
| Top-level `core.*` | `pysweb.io.gee_downloader`, `pysweb.met.*`, `pysweb.ssebop.*`, `pysweb.swb.solver` |
| Numbered workflows with implementation | Thin `workflows/` wrappers and installed `pysweb` commands |
| Duplicated `spec` preprocessing/solver | `pysweb.soil.mlcons` / `pysweb.soil.custom` and canonical SWB workflow |
| Shell-specific run settings and notebook copies | Shared TOML configuration and `pysweb.workflow` |
| `docs/superpowers` plans | Maintained methods, data, workflow and migration documentation |
| Root `SWEB_logo.png` | `docs/assets/pysweb-logo.png` |

The former top-level `core/` had already been removed from the latest baseline. This update closes the retirement plan through installed-wheel verification outside the checkout, canonical imports and direct solver regression tests. Package modules named `core.py` are maintained implementation modules within `pysweb`; they are unrelated to the retired top-level namespace. The small deprecated `pysweb.ssebop.inputs` compatibility namespace remains available.

Historical solver explanations already moved into `pysweb.swb.solver` remain there. This update retains the existing hydraulic equations, root distribution, diffusion limiter, ET floor relaxation, OpenLandMap mapping and local cold-temperature/FANO behavior. Current assumptions and unresolved scientific checks are summarized in `docs/methods.md`. Older implementation notes and code remain available through Git history at `3fb0f23` and its predecessors.

## Intentional behavior changes

- Shell launchers now require `--config study.toml`; old positional date/extent conventions and embedded paths are replaced by explicit configuration. The numbered Python CLIs remain available.
- `spec/3_sweb_mlcons_preprocess_inputs.py` defaults to the MLConstraints adapter and otherwise uses the canonical preprocess arguments. Set local source paths explicitly. `spec/5_sweb_mlcons_run_model.py` delegates to the package solver.
- Full calendar-month rainfall is required for monthly effective-precipitation calculations. Previously produced partial-month effective rain should be regenerated.
- Missing daily timestamps and mismatched grids raise errors. Present-but-missing forcing has explicit QC; zero filling remains an opt-in compatibility choice.
- The default start-of-day state convention is preserved. End-of-day reporting is optional, and final states plus water budgets are now retained.
- One-layer bottom drainage bookkeeping is corrected. Saturation overflow and floor adjustments are exposed; these changes can alter one-layer historical results.
- Calibration uses matched spatial support and geographic area weights, native resolution by default, a reproducible seed and explicit convergence checks. Old parameter estimates should be re-evaluated before reuse.
- User-provided soils are supported through one hydraulic contract. Historical MLConstraints pedotransfer conventions are preserved and identified in metadata.
- Old cached model outputs without a matching manifest are rejected by `skip_existing`. Rerun without that option to regenerate a product from verified inputs.

The update adds packaging, MIT licensing, CI and examples. It does not publish to PyPI or establish a new scientifically validated model release.

SSEBop interpolation now retains actual observation dates, including the last scene and a single-scene input. The maximum-gap rule applies to interpolated dates. Previously the last measured day, or a measured day preceding a long gap, could be masked despite having an observation. Dates outside the observed interval remain missing.

## Component notation migration (11 October 2026)

New SSEBop files write `ET`, `E_s`, `E_t` and `f_t`, alongside the existing interpolation fields. `E_s` and `E_t` use mm/day and describe requested SEB forcing; `f_t` is dimensionless. Total `ET`/`et`, the water-limited `actual_et` budget, temperature identifiers (including `tcold_k`), drainage and time indices retain their existing meanings. Numerical equations, masks, calendars and state timing are unchanged.

| Previous contract | Canonical contract |
|---|---|
| `E` / `e` | `E_s` (soil evaporation) |
| `T` / `t` | `E_t` (plant transpiration) |
| `Tc` | `f_t` (transpiration fraction) |
| `--t`, Python `t=` | `--transpiration`, Python `transpiration=` |
| `--t-var`, Python `t_var=` | `--transpiration-var`, Python `transpiration_var=` (default `E_t`) |
| `--e-var`, Python `e_var=` | `--soil-evaporation-var`, Python `soil_evaporation_var=` |
| `--tc-var`, Python `tc_var=` | `--transpiration-fraction-var`, Python `transpiration_fraction_var=` (default `f_t`; reserved, unused by preprocessing) |
| `t_daily_<dates>.nc` containing `t` | `transpiration_daily_<dates>.nc` containing `E_t` |
| `e_daily_<dates>.nc` containing `e` | `soil_evaporation_daily_<dates>.nc` containing `E_s` |

Preprocessing accepts total ET plus `E_t` (`et_var="ET", transpiration_var="E_t"`) or `E_s` plus `E_t` (`soil_evaporation_var="E_s", transpiration_var="E_t"`). The latter reconstructs total `et` as `E_s + E_t`. Date tags and total-ET filenames are preserved. The shared workflow applies these settings to both simulation and calibration windows.

Legacy variable names and argument spellings remain accepted during the current 0.1.x migration period and emit `FutureWarning` deprecation notices. Explicit variable selections take precedence. Automatic fallback checks only the listed component aliases; temperature fields cannot supply transpiration. Coexisting canonical and legacy variables must have matching dimensions, coordinates, masks, values and equivalent units. Conflicting variables or duplicate old/new arguments raise an error. New files contain only canonical component fields.

Simulation and calibration can resolve a missing `transpiration_daily_<dates>.nc` to an existing `t_daily_<dates>.nc` when the old preprocessing manifest has supported schema version 1, its recorded output checksum matches, and its component fields validate. The shared resolver also supports the equivalent soil-evaporation filename mapping. Missing or conflicting provenance requires rerunning preprocessing. Explicit legacy source paths remain accepted and are hashed as inputs. Source files are preserved; resolved paths are recorded in new manifests.

New manifests carry `component_schema="sweb-components-v2"` in both metadata and configuration identity, and record regenerated output hashes. Existing final simulation outputs from an older schema fail `--skip-existing` validation and must be regenerated. A matching filename alone does not permit cache reuse.

## Native grids and paired products (17 October 2026)

New configured runs use [native downloads and two preparation grids](native-grids.md). Remove `run.resolution`, choose `grid_mode = "native"`, and use a new output directory. Download reprojection is replaced by CRS-plus-affine preservation, Landsat 8/9 are the default sensors, calibration uses area-weighted GSSM cell-day errors, and the final SEB/SWB products share a Landsat 30 m UTM grid. Refit the four parameters after changing the calibration grid or objective. Existing degree-resolution TOML files select legacy mode; individual old-style component outputs remain supported.

## Conservative SWB (18 October 2026)

The [two-parameter formulation](swb-formulation.md) supersedes the historical four-parameter model described above. Remove `sm_max_factor`, `sm_min_factor` and their calibration bounds, derive a frozen native-cell GSSM reference artifact, set `model.reference_file`, and calibrate diffusivity and root beta into a new output directory. Old calibrations and final-state trajectories require regeneration with the revised equations. New calibration files bind the formulation, fixed numerical and drainage/root-depth settings, and reference identity. Existing historical records remain readable with their pinned source.


## Daily SWB and actual-prefix warm-up (18 October 2026)

`swb-daily-conservative-2p-v2` makes one bounded update per daily forcing record. It replaces v1's 768-or-more internal steps with a discrete daily balance; fixed physical properties, GSSM reference definitions, tau = 3 days, and the two fitted parameters are retained. Remove numerical `max_substep_days`/`hydraulic_cfl` overrides. V1 fitted parameters cannot be reused or relabelled: recalibrate and regenerate trajectories under the new formulation identity. Existing immutable p01/p99 reference artifacts remain compatible and retain their hashes.

For field capacity → actual 2013 → scoring in 2014–2020, remove the `[spinup]` table and set the run start to its first available 2013 date. Set `calibration.start = "2014-01-01"` and `calibration.end = "2020-12-31"` (the 2014 start is already the Landsat 8/9 default). Use a new output directory so initialized files from an earlier repeated-year run cannot be confused with the revised protocol. Physical field capacity remains an explicit assumption; the shorter warm-up does not imply extreme-start convergence.
