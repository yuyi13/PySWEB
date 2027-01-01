# Station workflow

**Status: Runnable with external data.**

This workflow runs SWEB at one station with a record of evapotranspiration or soil moisture, such as a tower of FLUXNET or a station of the ISMN, and compares the model with that record. It wraps the stages of the [global workflow](../global/README.md) in 8 stages that can each be restarted, keeps a receipt with checksums for every stage, and ends with a delivered folder per station. The package holds all calculations; this folder holds the guide, an example plan, a launcher for one machine and an adapter for the NCI's Gadi.

## What comes out

One folder per station, named by `destination` in its plan:

| Folder or file | Content |
|---|---|
| `products/` | `SSEBop_ET.nc` (ET and its parts) and `SWEB_RZSM.nc` (soil moisture of 5 layers and the water budget), daily on one 30 m grid |
| `evaluation/` | The model series at the station, the pairs of model and observation, the scores, and monthly maps |
| `figures/` | The overview figure of the station |
| `inputs/` | One archive of the source files, with its manifest |
| `provenance/` | The plan, the configuration, the scene list, the receipts of the stages, a dictionary of the variables, and a manifest with the checksum of every file |
| `metadata.json` | The state of the station, which stays `numerically_validated_pending_visual_review` until a person has looked at its figures |

## What it needs

- **A Google Earth Engine account and project**, for the acquisition stage only. The 7 stages after it run without a network connection and refuse to download.
- **Python 3.12 or later** with PySWEB and the extra `stations`, which adds `pyarrow` to read the observation table (`python -m pip install ".[stations,plot]"` in a clone of the repository). The extra `speed` adds `numba`, which shortens the run.
- **A table of the station observations** (see [The observation table](#the-observation-table)). The scripts that prepared the tables of the SWEB studies from the FLUXNET and ISMN archives are not part of this repository yet.
- **A POSIX system** (Linux or macOS), because the stages lock their working folder.

## Where it runs

A station of the SWEB studies covers a square of 5.1 km (170 × 170 squares of 30 m) over 12 to 29 years, and its soil water balance holds the whole record in memory. These runs used the NCI's Gadi with the requests below. The requests are upper bounds; the use of the jobs was not collected for this guide.

| Job | Processors | Memory | Job storage | Walltime |
|---|---|---|---|---|
| Acquisition | 1 | 8 GiB | 4 GiB | 10 h |
| The 7 stages after it | 4 | 192 GiB | 128 GiB | 6 h |

A shorter period or a smaller square (`run.chip_size_m`) fits a workstation. Run one station with a short period first, and read its resource use before a campaign.

## Run one station

```bash
pysweb site --plan /path/to/site.json --dry-run
bash pipeline/stations/run_site.sh --plan /path/to/site.json --stages acquire
bash pipeline/stations/run_site.sh --plan /path/to/site.json --stages compute
# Individual stages use the same plan and receipts:
pysweb site --plan /path/to/site.json --stages retrieve,preprocess
pysweb site --plan /path/to/site.json --stages evaluate
pysweb site --plan /path/to/site.json --stages finalise
```

`run_site.sh` sets one thread per process and runs `pysweb site` with the package of this checkout, wherever it is started. Set `SWEB_PYTHON` to the interpreter to use. `--stages compute` (the default) runs every stage after the acquisition, and `--stages all` runs all 8.

| Stage | What it does | Network |
|---|---|---|
| `acquire` | Freezes the list of Landsat scenes and downloads scenes, weather, elevation, land cover, soil and the reference soil moisture | Yes |
| `retrieve` | Estimates ET for every scene (the ET module) and fills the days between scenes | No |
| `preprocess` | Puts rain, ET and soil on the 30 m grid | No |
| `references` | Checks or derives the dry and wet references of the surface layer | No |
| `simulate` | Runs the soil water balance and checks the products | No |
| `evaluate` | Compares the model with the station record | No |
| `figures` | Draws the overview figure | No |
| `finalise` | Copies the verified files to the delivered folder and writes its manifest | No |

A stage runs again only when its inputs, its settings or the code behind it have changed. A stage that failed leaves its record, and the same command continues from it.

## The site plan

A plan is a JSON file that names the configuration, the folders and the station record. [`site-plan.example.json`](site-plan.example.json) shows every required field. Paths resolve from the folder of the plan.

| Field | Meaning |
|---|---|
| `config` | The scientific TOML of the run: the tables of the [global workflow](../global/README.md) and the tables `[landsat]` and `[forcing]` of this workflow, which [`docs/configured-protocols.md`](../../docs/configured-protocols.md) describes. `run.root` and `run.name` name the working folder |
| `destination` | The delivered folder of the station. It has to differ from the working folder |
| `site_key`, `region` | Name of the station and of its group of stations |
| `run_id`, `scientific_baseline`, `implementation_commit` | Labels of the campaign, of its scientific settings and of the code, which the delivered folder records |
| `development_end` | Last day of the development period of the scores |
| `acquire_missing_sources` | `true` for a new station without inputs on disk: the acquisition stage then downloads them |
| `catalogue_start` | First day of the Landsat scene list |
| `retained_soil` | Folder of the soil predictors (clay, sand and organic carbon of OpenLandMap as NetCDF). The acquisition fills it when `acquire_missing_sources` is set |
| `derive_physical_reference` | `true` to derive the dry and wet references of the surface layer in the stage `references` |
| `observation_file`, `observation_sha256` | The table of the station observations and its SHA-256 |
| `observation_manifest`, `observation_manifest_sha256` | The record of how that table was made, and its SHA-256 |
| `observation_operator` | `source` (`FLUXNET` or `ISMN`), `location` (longitude and latitude of the station) and `utc_offset_hours` (standard time of the station, without daylight saving) |
| `label`, `map_year` | Title of the figure, and the year of the monthly maps (default 2025) |

`scene_workers` (default 2) sets the processes of the retrieval, and `run.workers` those of the simulation.

## The observation table

`observation_file` is a Parquet table with one row per day and series:

| Column | Content |
|---|---|
| `date` | Day of the observation |
| `variable` | `ET_from_LE_F_MDS` (daily ET in mm) or a name that starts with `SWC_` (soil water content) for FLUXNET; `soil_moisture` for ISMN |
| `value_clean`, `value_strict` | The value under the primary and under the strict quality rule; empty where a rule removes the day |
| `time_basis` | `local_standard_time_no_DST` for FLUXNET and `UTC` for ISMN |
| `depth_cm`, `deployment_group` | Depth of a FLUXNET probe, and the group of probes that it belongs to |
| `sensor_id`, `depth_from_cm`, `depth_to_cm`, `layer`, `support` | Sensor of the ISMN, its depth interval, and the kind of volume that it measures |

A probe at one depth is compared with the model layer that contains it, and a probe over a depth interval with the layers that it overlaps, weighted by the overlap. Sensors with an unknown depth, and sensors that measure a footprint (such as cosmic-ray sensors), are left out and listed with the reason.

## Settings of the stages

Set `acquire_missing_sources=true` for a new site without retained inputs. Its own acquisition invocation freezes the Landsat 8/9 L2SP metadata query at the configured centre/WRS, then calls the established native source APIs for meteorology, NASADEM, GSSM and OpenLandMap. The catalogue starts at `catalogue_start` and ends before 2026-01-01 for this 2014–2025 protocol. The catalogue's stated template supplies the grid, falling back to its first scene. Source receipts verify checksums before reusing completed acquisition substeps after failure. Acquired source files become outputs of the acquisition receipt, so offline stages verify them through the prerequisite chain. A temporary directory (controlled by `TMPDIR` locally and jobfs on Gadi) contains the daily meteorology expansion. The default retained-input workflow is unchanged.

Landsat 7 is opt-in. Retrieval uses Landsat 7 scenes only when `run.sensors` lists `LE07`, the frozen catalogue carries a `gap_mask_file` for each of them and the configuration holds a `[landsat.gapfill]` rule that covers every selected Landsat 7 scene (see [the scan-gap method](../../docs/landsat-gapfill.md)). The module then writes verified products under `l7_preprocessed` in the working directory, and they become outputs of the retrieval receipt. `[landsat].sensor_windows` limits a mission to a period. Without `LE07` in the plan nothing changes: the same Landsat 8 and 9 scenes are selected and no product is prepared. A back-dated simulation also needs forcing that covers its earlier years.

To convert Landsat 5 and 7 red and near-infrared reflectance to Landsat 8 OLI equivalents, set `cross_sensor = "roy2016"` in the site TOML's `[landsat]` table. The default is `"none"`. See [Landsat band handling](../../docs/landsat-quality.md#optional-conversion-to-landsat-8-oli-reflectance).

`run.analysis_start` explicitly separates actual-prefix initialisation from scoring even when calibration is disabled. For example, a 2014–2025 simulation with `analysis_start="2016-01-01"` and `holdout_start="2021-01-01"` retains 730 initialisation days, excludes them from scores and continues without resetting state at the evaluation boundary. Omitting the setting preserves the previous general-workflow defaults. Repeated spin-up and calibration settings cannot conflict with an explicit analysis start.

Stage receipts bind configuration, input contents, source identity, dependencies and output checksums. Kernel locks prevent concurrent site writers; failed attempts remain recorded. A retry reuses only receipts whose outputs still verify. Final dataset files are copied through temporary files and atomically promoted; previous runs remain external immutable evidence. A finalised site remains `numerically_validated_pending_visual_review` until its exported figure pages have been inspected and a separate review recorded. Missing observational support is recorded with reasons and zero sample counts.

An individual downstream stage verifies its complete prerequisite chain, including external inputs, observation operators and relevant evaluation/figure code. A stale ancestor must be resumed first. Use `compute` for an ordinary compute restart, or `all` when acquisition inputs changed. Files are verified once per invocation under the site lock. Plot-only changes retain valid numerical receipts. Changing `label` reruns figures and finalisation; changing `map_year` reruns evaluation and its downstream stages. A changed destination or exported plan/configuration metadata reruns finalisation. These options do not invalidate unchanged numerical stages.

The reuse of a download is keyed on the content of `pysweb/site_sources.py`. An edit to that file, a header line included, makes every station download its reference, weather and soil inputs again, so the file changes only with a change of the acquisition itself.

Calibration against the reference surface soil moisture remains available through the [global workflow](../global/README.md). This workflow runs the default parameters, and a site calibration record (`model.site_calibration_file`) adds a second scenario that is fitted to the station record. [`docs/swb-formulation.md`](../../docs/swb-formulation.md#optional-site-adjustments) describes that record. The workflow takes records of 2 bounds (versions 1 and 2); a six-value record is applied by `pysweb swb-run` and `pysweb collection-rerun`.

## Merge existing scene catalogues

Set `landsat.manifest_file` to a new catalogue path and include the historical missions in `run.sensors`. Set `catalogue_start` in the site plan to the earliest date to retain. Use the same path for `--output` and pass the original grid-defining scene as `--template`. For example, a site with coverage in every year from 2000 to 2025 can use these commands.

```bash
pysweb site-catalogue merge --plan /path/to/site.json \
  --source /data/site/landsat89/catalogue.json --source /data/site/landsat5/catalogue.json \
  --source /data/site/landsat7/catalogue.json --output /data/site/merged.json \
  --template /data/site/landsat89/original-template.tif \
  --sensor-window LE07=1999-01-01:2019-12-31 --required-years 2000:2025 [--accept-identity TEXT]

pysweb site --plan /path/to/site.json --prepare-gapfill
```

Full Landsat acquisition verifies the merged catalogue locally. The pre-run prepares the same products that retrieval checks in `l7_preprocessed` and records counts and timing in `gapfill-prepared.json`. Run the usual acquisition and compute stages for the site.

## Rerun a delivered folder

A plan with `rebuild_from_package` runs the model stages again from the scene fields that a delivered folder stores, without a new download or retrieval, for example with another rain input. [`docs/workflows.md`](../../docs/workflows.md#rerun-of-a-delivered-package-with-another-reconstruction-rule) describes it.

## On Gadi

The adapter in [`hpc/gadi/`](hpc/gadi/) writes one PBS job per station and stage for the NCI's Gadi and submits them on request. It needs an NCI account with a project to charge and the storage that holds the inputs.

```bash
python pipeline/stations/hpc/gadi/submit_sites.py \
  --execution /path/to/execution.json --sites SITE_A SITE_B
# Inspect the generated submission_plan.json and PBS files, then execute when authorised:
python pipeline/stations/hpc/gadi/submit_sites.py \
  --execution /path/to/execution.json --sites SITE_A SITE_B --submit
```

The default is a dry run. Execution JSON specifies the frozen `cohort`, `site_plans` directory, `operations`, `logs`, `ledger`, project, storage mounts, tested interpreter, modules, Gadi resource helper, frozen source archive and SHA-256, implementation commit and separate acquisition/compute resource requests. Requests contain queue, ncpus, mem_gib, jobfs_gib and walltime. [`execution.example.json`](hpc/gadi/execution.example.json) shows the fields. The adapter creates site-specific PBS scripts with explicit resources and verified allocations. It checks active jobs and serialises ledger writes. A pending submission intent requires reconciliation before retry to prevent duplicate jobs after an interrupted qsub transaction.

The source archive is the repository at one commit (`git archive --format=tar.gz <commit>`), and a job runs the package and the checker of that archive. Submit an archive with the adapter of the same commit: an archive from before 28 December 2026 holds its own adapter in `workflows/hpc/gadi/`.

Each compute job has at most its own acquisition prerequisite. There are no cross-site chains or cohort-wide barriers. Select sites explicitly from the frozen cohort; dataset directory discovery never expands scope. The site plan's implementation commit must match its execution archive configuration. Keep earlier execution configurations when a run contains more than one validated implementation. The coordinator should limit acquisition concurrency to the project and service allowances, examine initial telemetry, and update resource requests before broad dispatch.

At startup, the adapter verifies the small source archive and extracts its allocation checker before scientific execution. Scheduler lookup timeouts are retried up to four times, with ten seconds between attempts. Every report is retained in the site logs. Scientific stages start only after the checker verifies the allocated CPUs, memory, jobfs and required storage mounts; other verification failures stop immediately.

## Scientific and observational limits

Refactoring does not change retrieval thresholds, hydraulics, meteorology, reconstruction, or the solver. The finite FANO cold-reference/clipping limitation remains; no ET floor or rainfall correction is added. Static WorldCover represents one epoch. ET forcing and realised ET are labelled separately. Evaluation uses exact exported finite pairs for each variable, sensor/deployment, QC and phase. Point probes are approximated by containing layers; depth intervals use overlap weights. Unknown depths and footprint measurements without an appropriate operator are excluded. Signed-offset local-day alignment approximates unresolved subdaily behaviour. Offsets must be finite and strictly between -24 and 24 hours; use documented station standard time with daylight saving excluded. Negative offsets integrate the current and following UTC day; positive offsets retain the established previous/current-day arithmetic. Required neighbouring dates must be valid, and an unavailable boundary remains missing. Scoring phases refer to the observation date label. Additional regions require their own explicit time/operator configurations.

Missing physical references can be derived with `derive_physical_reference=true` using the baseline recipe: complete-development native GSSM support and native hydraulic predictors, temporal 2011–2020 p01/p99 per cell followed by area means. The preprocessing-only reference grid is generated without calibration or parameter fitting. Existing reference artifacts remain fixed. Derived artifacts are frozen before simulation and retained with source hashes.

A station takes the aridity rule, the default dry bound of the global workflow, through a record of its own. `pysweb dry-bound --name <site key> --aridity-index <index> --output-dir <folder>` writes `reference.json` for the aridity index of the station, or reads the index at `--point` from Earth Engine. Name that file as `model.reference_file` in the configuration of the station and leave `derive_physical_reference` out: the stage `references` then checks the record and takes it as it is, and the record enters the identity of the plan through its content. A rebuild from a delivered package takes such a record in the place of the reference of the package, where the name of the record is the site key of the plan; the ET of the package stays. Where the released files of a station are at hand, `pysweb collection-rerun` gives them another dry bound without a rebuild ([Repeat a released run](../../docs/collection-rerun.md)). No station has been run with such a record yet; the tests cover the stages `acquire` and `references` and a model run under a named record on synthetic data.

An explicit `reference_coverage_policy` in the site JSON can relax the all-cells requirement for a new, versioned reference derivation:

```json
"reference_coverage_policy": {
  "minimum_valid_fraction": 0.99,
  "minimum_area_fraction": 0.50
}
```

This example retains cells with at least 99% valid days over the unchanged 2011–2020 calendar (3,653 days), excludes deficient cells without filling them, and requires at least 50% of the original candidate spherical area to remain. GSSM quantiles and native hydraulic means use exactly the same retained footprint. Empty support always fails. The `gssm-native-p01-p99-support-v2` artifact records every candidate cell, valid-day count, exclusion and retained-area fraction. Existing strict v1 artifacts remain readable, and omitting the policy preserves the previous strict derivation byte for byte. This is an explicit scientific support-selection change, not calibration or a solver change. Freeze a new artifact and preserve the original run records; policy changes invalidate affected workflow receipts. It does not establish that the retained subset represents excluded land.

Adding `"exclude_cells_without_hydraulics": true` to the policy also excludes every candidate cell that contains a native soil pixel without hydraulic estimates: pixels where OpenLandMap has no data (for example open water) and pixels whose organic matter exceeds the 8% applicability limit of the Saxton and Rawls functions (organic and peat soils). The same minimum area fraction applies to the cells that remain. It is measured against the candidate cells, which are the cells of the prepared support mask (`calibration_inputs/development_support.nc`): GSSM cells with complete development forcing and valid aggregated soil fields. A cell whose aggregated soil fields are missing is outside the candidate set before this rule counts, so the fraction does not bound the share of the chip that is retained, and a site with extensive organic or unmapped soils can pass on the cells that remain (DK-Vng, 7 December 2026: 16 of 31 candidate cells retained, which is 16 of the 60 cells touching the chip). The site campaigns therefore apply a separate eligibility condition before retrieval, soil fields at the station pixel and on at least half of the 30 m chip; it is a selection step of the campaign and the package does not enforce it. Organic matter is never capped and missing soil is never filled; the simulation grid keeps those pixels missing. The artifact records policy `available-native-cells-v2`, the number of cells excluded for this reason and the reason for each candidate cell. Finite hydraulic values outside physical bounds remain an error, because they indicate a data fault.

Adding `"partial_hydraulic_area_tolerance": 0.9` (a number above 0 and below 1, with `exclude_cells_without_hydraulics`) gives the rule a second step. The strict rule is applied first, and when it retains the minimum area fraction the result is unchanged: the same `available-native-cells-v2` artifact, byte for byte. When it retains less, a candidate cell is also retained if at least the tolerated share of its area has hydraulic estimates. A 1 km GSSM cell overlaps about sixteen native 250 m soil pixels, so a tolerance of 0.9 admits a cell in which about one native pixel, or the edges of several, lacks an estimate. The hydraulic means then integrate over the area that has estimates, the GSSM quantiles use the full retained cells, and the minimum area fraction applies to the combined set. The artifact records policy `available-native-cells-v3`, the tolerance, the fraction retained under the strict rule, the cells retained with partial estimates (reason `retained_partial_native_hydraulics`), the share of every candidate cell with estimates, and the area of the footprint without estimates. Organic matter is still never capped and missing soil is never filled; the simulation grid keeps those pixels missing. The second step is conditional by design: it leaves the reference of every site that passes the strict rule untouched, so the two groups of sites follow different cell tests, which the policy version of each artifact identifies.

Yanco can explicitly include its documented Cheverelis storage comparison through `observation_operator.additional_storage`, supplying the accepted `contract`, `contract_sha256` and processed `observations` CSV. The contract and its native observation inputs are checksum-verified. The 0–90 cm profile is evaluated at the separate Cheverelis pixel in UTC, with primary/strict QC and exact pairs; it is not inherited by other sites.

### Tested so far

- The SWEB studies ran this workflow on Gadi at several hundred stations of FLUXNET and ISMN in November and December 2026, with the launchers of that time in `workflows/`.
- The tests of the repository run all 8 stages on synthetic data without a network connection (`tests/workflows/`, `tests/test_protocols.py`).
- The launchers in this folder call the same package command as before. Since their move here on 28 December 2026, the tests run the local launcher and a generated Gadi job in a sandbox with a stand-in source archive, and the adapter in its dry-run form; no station has been run on Gadi from this layout yet.
- The station workflow has been run over squares of 5.1 km only. Its configuration reads `run.point` and a smaller `run.chip_size_m` as the [global workflow](../global/README.md#a-run-at-a-point) does, but a station run at a point has not been made: the stage `references` derives the dry bound of the upper soil over the GSSM1km squares that cover the area of the run, so a smaller area can change that bound and with it the results. In the global workflow, the bound from GSSM1km is an option, taken at the square of GSSM1km that holds the point or over the area of the run. For the series at a station or a probe inside a delivered square, `pysweb point` reads them from the product files.
- The repository holds no complete station configuration to try. [`site-plan.example.json`](site-plan.example.json) is a template: its fields in angle brackets have to be filled, and the configuration and the observation table that it names have to exist before a dry run reads the plan. The scripts that wrote the plans and configurations of the SWEB studies are not part of this repository yet.
