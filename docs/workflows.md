# Running PySWEB

## Shared configuration

Use `pysweb workflow --config study.toml --dry-run` to check a configuration before execution. The TOML files in [`pipeline/global/`](../pipeline/global/README.md) describe the accepted sections. Paths are relative to the TOML file, and dates are inclusive. Native outputs are `<run.root>/<run.name>/{inputs,ssebop,calibration_inputs,run_inputs,dry_bound,products}`; legacy runs retain `swb_inputs` and `swb`. Each run saves its resolved configuration. Study data can live on a separate filesystem.

The command calls `load_config` and `run_config` in `pysweb.workflow`, and `--stages` selects the stages to run:

```bash
pysweb workflow --config study.toml --stages prepare,ssebop
pysweb workflow --config study.toml --stages preprocess,calibrate,run
```

The command works from any working directory. `python -m pysweb workflow` is the same command for an interpreter that has the package on its path without the installed command. The soil source follows `[soil] source` in the configuration: `openlandmap`, `custom` or `mlcons` ([your own data](own-data.md)).

## Earth Engine and offline execution

Run `earthengine authenticate` using your supported Earth Engine account. Set `run.gee_project` to a project you can use. The prepare stage requires internet access. OpenLandMap soil acquisition and remote reference SSM acquisition also require Earth Engine, and so does the preprocess stage of a run on the native grid that names no dry bound: it reads the aridity index of the place at its start. A configuration that states `model.aridity_index`, or names a dry bound that needs no read (`model.dry_bound = "half-wilting-point"` or `"wilting-point"`, or `model.reference_file`), needs no account for that step. No account or project is needed by the demo, custom/MLConstraints preprocessing with a local reference (or `skip_reference_ssm=True`), calibration of existing files, or the SWB simulation.

On Gadi, download and preprocess online inputs on a network-enabled host. Submit local-data stages through your normal PBS environment, with `workers` matched to the CPU allocation. A configured OpenLandMap preprocess still needs network access, and so does the read of the aridity index: offline PBS jobs should begin at `calibrate,run` after preprocessing, or use local soil data with a stated `model.aridity_index` or another dry bound that needs no read. No scheduler resources are requested automatically.

## Individual stages and Python APIs

```bash
pysweb ssebop-prepare --help
pysweb ssebop-run --help
pysweb swb-preprocess --help
pysweb swb-calibrate --help
pysweb swb-run --help
pysweb time-series --help
pysweb heatmap --help
pysweb point --help
pysweb dry-bound --help
pysweb collection-rerun --help
```

The corresponding public APIs are `pysweb.ssebop.prepare_inputs`, `pysweb.ssebop.run`, `pysweb.swb.preprocess`, `pysweb.swb.calibrate` and `pysweb.swb.run`. `pysweb point` writes the daily series of an output file at a station or a probe as a table (`pysweb.point_series.write_point_series`); [Tutorial 6](../tutorials/06_time_series_at_a_point.md) describes it. `pysweb dry-bound` writes the reference record of the aridity rule for a stated aridity index or for a point (`pysweb.aridity_bound.derive`), for `--reference-file` of a run on files. `pysweb collection-rerun` computes the soil water balance of a released run again from the files of a SWEB data collection, with the settings of the files or with another dry bound (`pysweb.collection_rerun.rerun`); [Repeat a released run](collection-rerun.md) describes it. API keyword arguments use underscores in place of CLI hyphens. Individual stages accept existing paths, so older prepared-data layouts can be reused when they satisfy the current contracts.

See [daily water-balance heatmaps](heatmaps.md) for the aligned flux, soil-moisture
and storage panels, the Python figure API, and optional study-phase/event shading.

```python
import pysweb

pysweb.swb.preprocess(
    start_date="2024-01-01", end_date="2024-01-14",
    extent=[148.0, -35.02, 148.02, -35.0], sm_res=0.01,
    rain_file="outputs/demo/source/rain.nc", rain_var="precipitation",
    et_file="outputs/demo/source/et.nc", et_var="ET", transpiration_var="E_t",
    soil_source="custom", soil_file="outputs/demo/source/custom_soil.nc",
    skip_reference_ssm=True, output_dir="outputs/custom-prepared",
)
```

Run `pysweb demo` first to generate those synthetic source files. `sm_res` is in degrees for the geographic preprocessing grid; finer output spacing does not create finer source information.

## Calibration and persistence

### WorldCover FANO inputs

SSEBop defaults to `tcold_method="worldcover_fano"`. `ssebop-prepare` downloads a native WorldCover v200 chip to `dem/worldcover_v200_2021.tif`, covering the same padded acquisition extent as Landsat. The native workflow passes this path automatically. For standalone execution, supply `--landcover <prepared>/dem/worldcover_v200_2021.tif`. Existing inputs without land cover require this additional preparation before retrieval.

An optional `[ssebop] landcover = "path/to/worldcover_v200_2021.tif"` selects an existing raster (resolved relative to the TOML). In the configured scene workflow, `forcing.retrieval.landcover_file` is also supported; `[ssebop].landcover` takes precedence. Without either override, the prepared file is placed beside `forcing.retrieval.dem_file`. Preparation preserves explicitly supplied existing land-cover rasters. They must contain WorldCover v200 class codes and cover all valid pixels of every downloaded scene; the loader reads only the required spatial window. Acquisition follows the existing bounded direct-download contract; requests exceeding Earth Engine's download limits must be split into smaller study regions.

Use `tcold_method="legacy"` explicitly when reproducing previous land-cover-unaware retrievals. `tcold_smooth_scale_m` applies only to that method. The new method retains the existing coefficient, NDVI threshold, fine-scale and coarse-scale options, and adds `tcold_smooth_resolution_m=90` and `tcold_smooth_radius_pixels=5`. Method/settings, code and land-cover contents participate in retrieval cache identity. Recompute SSEBop forcing and recalibrate after changing methods; do not treat old calibrated parameters as a fit to the new forcing. See [the algorithm and crosswalk](methods.md#land-cover-aware-fano-cold-boundary).

Calibration is opt-in. Set its dates, random seed and spin-up exclusion in `[calibration]`. A non-converged optimizer fails unless `allow_unconverged=true` is explicit; the saved manifest records convergence, objective, sample count and optimizer status. The native workflow uses GSSM cell-day errors. Individual legacy calibration calls retain optional `sm_res` block coarsening and `objective="domain_mean"` for deliberate reproduction; these options are not the native workflow defaults.

The workflow automatically supplies the calibrated CSV to the run. Its checksum is included in run provenance. The calibrated parameters are `diff_factor` and `root_beta`. `model.supply_tau_days` states the time scale of the supply limits in whole days (5 by default); the fit holds it fixed, and the run accepts the calibrated CSV only under the same value. Bounds and units are available in CLI help. Defaults are research starting values, and independent validation remains necessary.

NetCDF products are written to temporary files, read back and atomically promoted. Run manifests validate code, configuration and source checksums before reuse. Earth Engine downloads use checksums and readable raster/CRS checks before reuse; incomplete downloads fail the stage. Multi-collection same-day collisions retain the first successful collection in configured order, recorded in the download manifest.

The grid solver loads forcing arrays in memory and distributes rows over processes. Memory demand grows with dates × cells × layers, plus budget outputs. Begin with a small extent and one worker before larger runs. The API's `time_step` must be one day for gridded workflows; direct solver calls additionally check timestamp cadence.

Component outputs use `E_s` (soil evaporation), `E_t` (transpiration) and `f_t` (transpiration fraction). See the [notation migration and legacy-input policy](migration.md#component-notation-migration-11-october-2026).

## Native-grid configured runs

The current example uses the [native-grid workflow](native-grids.md): retain original download grids, calibrate on native GSSM cells, and simulate default/calibrated SWB on one Landsat UTM grid shared with the final SEB output. Its calibration scoring interval must be inside the continuous run interval. The earlier independent-window behavior described above remains the explicit legacy workflow for configurations with `run.resolution`.

The [revised SWB contract](swb-formulation.md) defines fixed GSSM references, physical storage limits and explicit rejection of old four-parameter fits.

## Resumable site composition

See [the station workflow guide](../pipeline/stations/README.md) for portable individual stages, a local launcher and an explicit Gadi submission adapter. The composition adds verified restart receipts and observation/figure deliverables; all scientific kernels remain in the package. It prepares native soil caches during acquisition so subsequent computation can enforce offline execution.

For an uncalibrated actual-prefix experiment, set `run.analysis_start` explicitly. The native planner retains earlier actual dates as initialisation and the simulation continues across `run.holdout_start`. Existing defaults are unchanged when the new setting is absent.

### Rerun of a delivered package with another reconstruction rule

A delivered package holds every scene-level field of its retrieval in `products/SSEBop_ET.nc`. When only the temporal reconstruction changes (`forcing.reconstruction.partition`), the plan can name that package:

```json
"rebuild_from_package": {"package": "/path/to/package", "output_manifest_sha256": "<sha256 of provenance/output_manifest.json>"}
```

Run it with `--stages all`. The stages then do the following.

1. `acquire` verifies the package against its manifest, compares the configuration (only the partition may differ), the scene catalogue and the physical reference, and unpacks the source container of the package into the working folder. Nothing is downloaded. The reference has to be the one of the package, with one exception: a record of the aridity rule for the same site (`pysweb dry-bound --name <site key> --aridity-index <index>`) may take its place, because the dry bound acts after the retrieval. `acquisition_inputs.json` then names both records under `replaced_reference`.
2. `retrieve` recomputes the daily fields from the stored scene fields with `pysweb.forcing.reconstruct`, first under the rule of the package (the result must equal the stored daily fields) and then under the rule of the plan, and writes the retrieval product on the chip grid. Scene, weather and static fields are copied as stored.
3. `preprocess` to `finalise` run unchanged. The chip window must equal the one of the package.

The plan sets no `derive_physical_reference` and no `reference_coverage_policy`: `model.reference_file` is a copy of `provenance/physical-reference.json` of the package. The reference depends on the forcing through the support mask only (cells with forcing on every development day); `forcing-rebuild.json` gives the number of such pixels on the chip before and after, so that a change of support is seen. `source_container` names the folder that holds `sources.tar` and its manifest when the package was set aside without its `inputs` folder.

A rebuild may also change what acts after the retrieval, with the partition unchanged: the precipitation file under `[forcing.retrieval.meteorology_files]` together with `[forcing.precipitation]` (product name and `effective_rainfall`), `model.extraction_threshold`, and `model.site_calibration_file`. Every other scientific setting must equal the one of the package. The run may start later than its package: `run.start` may lie between the first day of the package and `run.analysis_start`, for example where the new precipitation product begins later; `run.end` stays. The daily fields are then reconstructed on the calendar of the package and cut to the days of the plan, so each kept day holds the value that the full scene record gives it; `forcing-rebuild.json` records both first days under `calendar`. The scene fields, the reference demand and the daily ET fields then come back as stored, and preprocessing, simulation, evaluation, figures and packaging run under the new settings. With a site calibration record the product holds the scenarios `default` and `calibrated`, and the record is copied to `provenance/site-calibration.json`. The support of the run can change where the new precipitation file misses days that the earlier one held. `forcing-rebuild.json` counts the pixels with an ET fraction on every development day and does not see such a change; compare `expected_development_cells` in `product-validation.json` with the one of the package. The physical reference of the package was derived on the earlier support; a run on the wilting-point base does not use its factors, while a site record on the reference base uses its dry factor, as the scenario `default` does.
