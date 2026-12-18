# Validation

## Site calibration of the storage bounds and GSMaP precipitation — 2026-12-19

- **Tests.** `tests/swb/test_site_adjustments.py`, `tests/met/test_gsmap.py` and `tests/workflows/test_site_calibration_workflow.py`. The central one, `test_adjusted_column_equals_the_direct_kernel_call`, requires the adjusted column to equal a direct call of the kernel with the bounds and the length written out, value for value. 821 local tests pass (interpreted and compiled backends). Compiled-backend runs on Gadi: 812 tests on `6416cd8` (job 187149896), 814 on `7d53503` (job 187150093), the source of the rerun below, and 821 on `a096e8b` (job 187153160), which holds the package code after the corrections. Continuous integration passed on `7d53503` (Ubuntu with and without Numba, macOS). One test of the corrections reached Earth Engine for a missing reference file and failed in the compiled-test job of `52b6616`; it now runs with network access refused, as do the three new test files.
- **Faults that the tests catch.** 16 deliberate faults in the first version (factor ignored, length taken after the porosity factor, options lost in worker processes, wilting-point base ignored, scenario bounded by the mapped porosity, record absent from the identity, and others) each made a test fail. An independent read of the branch (a second reader given the diff and a list of failure classes) then found 12 faults that the tests of that version did not catch and ten defects of low to medium severity, none of which changes the values of a run; the corrections are listed in `CHANGELOG.md`, and the 21 faults tried against the corrected version each make a test fail. `finalise` copying the record to the package has no test of its own; the 31 packages below hold it.
- **Unchanged defaults.** The second reader compared the demo and a native paired run under `26c8958` and `7d53503`: identical values in every variable and identical attributes apart from code hash, fingerprint and paths. A small site-calibrated native run under `7d53503` and under the corrected source gives 74 identical variables; the corrected source adds the attribute `physical_upper_bound_calibrated`.
- **Real data: rerun of the 31 site packages of the model paper** (run `20261219_gsmap_site_calibration`, source `7d53503`, `rebuild_from_package`, GSMaP rain without the effective-rain factor, scenario `default` on the wilting-point base and scenario `calibrated` from a site record). All 31 jobs passed every stage and the package checks. The scene fields gave back the stored daily fields exactly at every site, the footprint of the original retrieval was found from the stored demand at 31 of 31 (the first pilot attempt under `6416cd8` stopped on this check, which led to the footprint correction), and the model support equals the one of the delivered package at every site.
- **Parity with an independent column run.** At the station pixel of each of the 31 packages, both scenarios were compared with a run of the frozen v5 kernel (`07922f6`) outside the workflow, with the bounds and the length written out as in the fits. Rain, ET forcing and soil values are identical; soil moisture differs by at most 3e-8 m3 m-3 and realised ET by at most 5e-7 mm per day (single-precision storage).
- **What the calibration does** (24 rainfed sites; values fitted on 2016 to 2020, scored on 2021 to 2025, medians of paired changes with 95% intervals over sites). Against the scenario `default` of the same package: correlation unchanged (Fisher z +0.008 [-0.015, +0.073] at 0 to 5 cm, -0.000 [-0.034, +0.031] at 5 to 100 cm, +0.000 [-0.012, +0.017] for ET); combined error in correlation, variability and level lower by 0.093 [0.054, 0.173] at 0 to 5 cm (12 of 13 sites) and by 0.110 [0.046, 0.177] at 5 to 100 cm (19 of 21); absolute bias lower by 0.022 and 0.015 m3 m-3; unmet demand lower by 2.0 points [0.2, 4.3]; ET bias higher by 0.053 mm per day [0.006, 0.067], towards zero. The gain in correlation of these packages over the delivered ones comes from the rain input (+0.068 and +0.105 in Fisher z for the scenario `default`).
- **Limits.** One station pixel fixes the two factors of a whole chip. The factors are at a bound of the search at 12 of 31 sites. The evaluation and figure stages still describe the scenario `default`. The acquisition of missing sources does not yet fetch GSMaP; the files of the rerun were written with `pysweb.met.gsmap` and supplied through the configuration.

## Continuous reconstruction of the daily ET fraction — 2026-12-18

- Tests: `test_reconstruction_without_partition_is_continuous_across_the_boundary` (the split reconstruction leaves a step of 0.6 where the first accepted value comes two months after the boundary; the continuous one does not; the default equals the earlier behaviour exactly) and `test_continuous_reconstruction_judges_a_long_gap_across_the_boundary`. A mutation that ignores the key makes both fail. 771 local tests pass (interpreted backend).
- Real data, US-ARM (back-dated package, 1,021 scenes): the split rebuild from the scene values of the package equals the delivered ET fraction to 4e-7. At the station pixel the delivered ET fraction steps by 0.62 on 1 January 2021 and the continuous one by 0.01. The two differ only between the last accepted retrieval of 2020 and the first of 2021 (80 and 32 days from the boundary).
- The option has not finished a run of the complete site workflow (retrieval included); a trial at US-ARM was queued on 18 December 2026.

### Rerun of a delivered package from its scene fields (`rebuild_from_package`)

- Tests: `tests/workflows/test_site_rebuild.py` (14). The scene fields give back the stored daily fields exactly, and a changed value, a lost value and a changed flag are found; a rebuilt product differs from its source in the daily fields only and holds the values that `reconstruct` gives for one series; the package, its manifest, the configuration (partition only), the scene catalogue, the physical reference and the reference demand are verified, each with a refusal test; a scene gap across the boundary that the rule does not admit stops the stage before a product is written; a pixel that becomes complete on every development day is counted; the workflow sends `acquire` and `retrieve` to the package and checks the chip window. 785 local tests (interpreted backend) and 785 tests with the compiled backend on Gadi (job `187102758`).
- Real data, 18 December 2026 (run `20261218_rebuild_pilot`; package code of `cb67469`, which differs from `189a4b1` in the change record and the optional `source_container` only). At AU-Ync, HOBE 1857 and DE-Kli the stored scene fields give back the stored daily fields without one differing value.
  - AU-Ync (Landsat 8 and 9, 2014 to 2025), rule of the package kept: the new package equals the delivered one in every scene, weather, static and daily field, in every model variable on every day and in every score. This shows that the source container, the reused physical reference and the unchanged later stages reproduce a delivered run.
  - HOBE 1857 (back-dated record), `partition = "none"`: all fields and all model variables are equal before the first changed day (8 August 2019). Afterwards soil moisture differs by at most 0.14 m3 m-3, until January 2022.
  - DE-Kli (Landsat 8 and 9), `partition = "none"`: the daily ET fraction changes between 6 July 2020 and 8 April 2023. One pixel of 28,900 held two accepted values before the boundary and four after it; the split record left it without forcing, and one series fills it, so that it is simulated for the first time.
- Scene gaps across the boundary (536 delivered packages, scene dates and chip-mean reference demand): within `acquisition_max_gap_days` at 476, admitted as low-demand gaps at 60 (at most 144 days and 45 mean-demand days), refused at none.
- Limit of the rebuild: the physical reference of the package is reused. It depends on the forcing through the support mask, and the package holds the chip only, so a reference cell that would join the support in a run from the scenes is not seen. `forcing-rebuild.json` counts the chip pixels that become complete on every development day (`pixels_newly_complete_in_development`); where the count is zero the chip gives no sign of a changed support, and where it is above zero the site should be compared with a complete run.


## Landsat 7 gap-fill test scene — 2026-12-16

- New test `test_l7_gate_tests_first_scorable_scene`: with an unscorable least cloudy scene, the earlier rule fails and records 0 scored pixels; the new rule tests the next scene and passes, records the skipped scene, records the least cloudy scene's failed check when no scene can be scored, and refuses an unknown `test_scene`. Two mutations (the earlier rule as default; the wrong check recorded when no scene can be scored) make the test fail.
- Evidence on real scenes (read-only diagnostic of 15 December 2026, run `20261213_backdate_record_pilot`, `operations/gapfill_gate_diagnosis.py`): at the seven sites that stopped, every scene with at least 1,000 scored pixels met the limits (LST RMSE 0.5 to 2.5 K against 3 K, bias at most 0.21 K against 1 K, NDVI RMSE at most 0.10 against 0.15); six of six tests pass at the six Minnesota sites and five of six at NZ-Lau.
- Local tests and compiled tests on Gadi: see the branch record.
- Independent read before the merge (17 December 2026): the scene skip is decided on filled and scored pixels, so a scene whose donors fill too few withheld pixels is skipped like a snow scene (US-Ro5 and US-Ro6, January 2014 and 2018; read from the diagnostic output). Judged on observed pixels instead, both sites would fail (4 of 6 passes). Yi chose to keep the rule as coded and document it. A mutation that moves on until a scene passes, and one that changes `>=` to `>` in the skip test, survived the earlier tests; the new tests `test_l7_gate_accuracy_failure_is_not_shopped` and `test_l7_gate_skips_scene_whose_fill_fails` make both fail. Package code unchanged from `2221a9f`, so its 767 compiled tests on Gadi and the 16 real sites run with it apply.

## Thermal screen for Landsat 5 and 7 — 2026-12-11

The full offline suite passed with **702 passed, 28 skipped and 0 failed** (703 with the identity-spelling test added afterwards).
The following 27 cases include 26 new cases and one extended scene-workflow test.

| Test | Cases passed |
| --- | ---: |
| `test_screen_thermal_scenes` | 1 |
| `test_thermal_limits_are_inclusive` | 2 |
| `test_validate_thermal_screen` | 16 |
| `test_read_thermal_limits_preserve_scan_gaps` | 1 |
| `test_landsat8_without_thermal_limits` | 1 |
| `test_prepare_l7_thermal_limits` | 1 |
| `test_process_landsat_scene_thermal_limits` | 2 |
| `test_thermal_screen_plan_validation` | 1 |
| `test_site_thermal_screen_filters_and_reuses` | 1 |
| `test_screened_scene_workflow_offline` (extended) | 1 |

Synthetic rasters cover cold and hot plateaus, mixed scenes, QA failures,
missing air temperatures, and scenes with too few valid pixels. Tests check
the raw and gap-filled temperatures entering the cold-boundary calculation,
the per-scene cache receipt in a mixed-mission run, and the reuse of decisions
for retrieval targets and donor-only scenes. An independent replay against
brief A (`d187354`) produced byte-identical Landsat 8 auxiliary NetCDF, ET
fraction and NDVI files for an unscreened scene.

Omitting `lst_limits` and passing `None` on this revision give the same
gap-fill identity and product bytes. Across revisions, PySWEB includes the
entire Python package source hash in its provenance fingerprints. Four
unscreened Landsat 7 gap-fill products replayed against brief A had identical
fields, coordinates and metadata apart from the embedded `gapfill_identity`.

## Merged scene catalogues for back-dated runs — 2026-12-11

| New test | Cases passed |
| --- | ---: |
| `test_merge_catalogues` | 1 |
| `test_merge_rejects_invalid_input` | 18 |
| `test_existing_merged_catalogue` | 1 |
| `test_merge_accepts_listed_identity_spelling` | 1 |
| `test_catalogue_grid_template` | 2 |
| `test_merge_cli_offline` | 1 |
| `test_verify_merged_acquisition` | 1 |
| `test_verify_rejects_without_writes` | 11 |
| `test_online_acquisition_dispatch` | 2 |
| `test_prepare_gapfill_reuses_verified_products` | 1 |

The full suite passed with **676 passed, 28 skipped and 0 failed**. The 38 new cases use local synthetic inputs. The merge CLI test blocks Earth Engine imports in a fresh interpreter. The gap-fill pre-run test counts calls to the fill routine and checks that a second selection reuses every product with its original modification time.

Independent read, 11 December 2026 (second agent; differential run of main against the branch, 82 single-line mutations, experiments on scratch copies): runs without the new keys are unchanged (244 identical values in a differential run of `prepare_l7` and `process_landsat_scene`), the gap-fill pre-run and the retrieval share one identity with and without the thermal screen and `cross_sensor`, and no stale reuse was found apart from the points corrected afterwards: gap-mask receipts were not compared with their contract, the stored screen ignored the run centre, the merge was more lenient than the verification, and the native workflow accepted the screen table without applying it. Afterwards the merge moved to `pysweb/site_catalogue.py`, so that `pysweb/site_sources.py` stays identical to the previous release (its checksum is part of the acquisition receipts of every site); 712 passed, 28 skipped. Known and unchanged: the identity of gap-fill products includes the software revision, so the pre-run and the retrieval have to run from the same source tree. Without a test: the no-overwrite path of the merge under a race, the resolved-path lookup of limits inside `prepare_l7` and the scene workflow, and the refusal of the screen table by the native retrieval stage (asserted on its source text only).

Review, 11 December 2026: every changed line was read; 22 single-line mutations (10 on the catalogue code, 12 on the thermal screen) and one on the identity spelling each made a new test fail. Real catalogues (FLUXNET AmeriFlux US-Ne1, tree `d187354`): 690 scenes merged with records equal to their sources, 1,019 scene and gap-mask files verified by checksum in 89 s without importing Earth Engine, no scene file changed.

Weather record ahead of the climatology period, 13 and 14 December 2026 (`forcing.retrieval.meteorology_start`, tree `2d14478`): 766 passed in the compiled environment on Gadi (PBS job `186742200`). Read again before the merge: without the key the calendar check of the acquisition is the earlier one; the dT climatology takes its period from `climatology_start` and `climatology_end` and the scene cache identity names the same two days, so longer stacks leave both unchanged; `pysweb/site_sources.py` equals the previous release. Real sites, complete workflow with weather stacks from the year before the simulation start (1996 at the earliest) to 30 June 2026: ISMN SCAN 5044 and ten FLUXNET sites passed every stage. Their Landsat 8 and 9 scene products equal those of the delivered runs exactly on Cascade Lake nodes (six sites, 264 to 368 scenes each) and within 2e-11 in ET fraction on Broadwell nodes (five sites), with no change of validity. Not exercised: the acquisition of missing sources together with the key, which builds stacks from `climatology_start` and then stops at the calendar check.

## Landsat cross-sensor reflectance, 10 and 11 December 2026

| Test | Cases passed |
| --- | ---: |
| `test_cross_sensor_reflectance` | 4 |
| `test_cross_sensor_raw_scene` | 2 |
| `test_cross_sensor_gapfill_products_and_retrieval` | 1 |
| `test_cross_sensor_plan_validation` | 1 |
| `test_landsat7_enters_retrieval_only_through_the_gap_rule` | 1 |
| `test_screened_scene_workflow_offline` | 1 |
| `test_explicit_none_cross_sensor_keeps_calibration_identity` | 1 |

The full suite has 638 passed, 0 failed and 28 skipped with the interpreted backend (11 December).

Real scenes, 10 December (run `20261210_cross_sensor_roy2016`, retrieval stage of the site workflow with Landsat 7 added to the end of 2019 and `cross_sensor = "roy2016"`): the scene products of Landsat 8 and 9 are identical to the delivered ones in 361 of 361 scenes at FLUXNET OzFlux AU-Lon and 247 of 247 at FLUXNET ICOS DK-Vng. The NDVI difference of Landsat 7 to its partner scene at AU-Lon falls from -0.043 to -0.005 (49 pairs); its ET fraction stays 0.053 lower (0.085 without the conversion). The residual was traced on 11 December (run `20261211_l7_offset_diagnosis`) to the NDVI of the green reference pixels and measured at 210 sites; the table is in `docs/landsat-quality.md`.

Independent read, 11 December. A second reader compared the branch with `main` by reading, by a differential run of both revisions on synthetic scenes, by an end-to-end run of the scene workflow that switched the key against one shared cache, and by 18 single-line mutations. No double conversion, no missing conversion on the site and native workflow paths, no change to Landsat 8 or 9 values, no stale reuse of cached results and identical default numerics were found. The findings were corrected the same day: the method attribute was written by default (default products were not byte-identical to `main`); Landsat 8 and 9 cache entries depended on the key and their auxiliary files were labelled with it; an explicit `"none"` changed the calibration identity and the direct manifest fingerprint; the key was validated late in two direct entry points; the direct scene interface left a file with generic band names unconverted while labelling it; and four hand-overs of the key had no test that failed without them. Six mutations, each of which the earlier tests survived, now make a test fail: the scene workflow does not forward the key; the manifest of the daily product ignores the key; the Landsat 8 cache identity depends on the key; the default writes the attribute; generic band names are accepted with a conversion; an explicit `"none"` changes the calibration identity. Not covered by a test: the hand-over of the key inside `pysweb.workflow_native` and through the worker context of `run_ssebop_workflow`; the site workflow does not use these paths.

Real scenes after the corrections, 11 December (run `20261211_l7_offset_diagnosis`, PBS job `186609577`, tree `c859d1f`; retrieval stage of the site workflow at FLUXNET ICOS DK-Vng with 247 Landsat 8 and 9 scenes and 89 Landsat 7 scenes to the end of 2019, `cross_sensor = "roy2016"`): all 336 scene products are numerically identical to those of the run of 10 December, and the daily ET is identical; the 247 Landsat 8 and 9 scene products are identical to the delivered ones; no Landsat 8 or 9 auxiliary file or cache receipt carries the key, every Landsat 7 one carries `roy2016`, and the daily product is labelled `roy2016`. Compiled tests on Gadi: 689 passed (job `186609568`). CI passed on the branch.

Known behaviour, kept as published: the conversion raises the NDVI of dark pixels and can change its sign (`docs/landsat-quality.md`).

## Site overview figure and storage map depth, 10 December 2026

Status: on branch `feat/site-overview-figure-20261210`. The figure was drawn for all 322 delivered sites of the SWEB global collection and reviewed by Yi Yu in a first and a revised version. The 322 figures have not been inspected one by one.

Overview figure (`pysweb.visualisation.site_overview`; run `20261210_site_overview_figures`, PBS job `186534251`):

- 322 sites rendered as PNG and PDF without a failed site. Before drawing, the function recomputed the score of every probe and phase from the exported pairs and found them equal to `observation_metrics.csv` at every site.
- The statistics printed in the figures were recomputed with separate code from the pairs files for 54 sites (40 random sites and 15 with a root-zone panel): 212 panels, 17 of them root-zone, equal pair counts, largest difference in R 9e-16.
- The index of the collection gives pairs for a soil layer at 289 sites, for tower ET at 82 and for none at 23, the counts of the score tables. The root-zone comparison (an observation in every layer on the same day) exists at 36 sites.
- Figures drawn from four packages after their map files had been replaced are identical, pixel by pixel, to the figures drawn from the recomputed map files.
- A first version spaced unit superscripts badly under matplotlib 3.10 on Gadi while it was correct under 3.11 on macOS (mathtext with a custom font set); units are now Unicode superscripts with a fallback font, checked on Gadi at full resolution.

Storage map depth (`pysweb.site_evaluation.export_maps`):

- With the whole-column default the maps of all 322 sites were recomputed from the delivered products. At every site the ET maps, the day counts and the grid equal the delivered map file, and storage is larger at every pixel (smallest increase 12 mm). The median storage across sites is 274 mm for 0 to 1000 mm and 196 mm for 30 to 750 mm, a ratio of 1.39, as 1000 to 720.
- At FLUXNET OzFlux AU-Lon the delivered storage map was reproduced exactly with `storage_interval_mm=[30, 750]`.

Tests: `tests/visualisation/test_site_overview.py` (five tests) and `tests/test_storage_map_depth.py` (one test); 629 passed and 28 skipped with the interpreted backend on macOS. Compiled suite on Gadi: see the merge record.

## Landsat 7 scan-gap module, 9 December 2026

Status: on branch `feat/landsat7-scan-gap-20261209`. The module has been run on the downloaded Landsat 7 scenes of six pilot sites. No site has run the complete workflow with Landsat 7, and the accuracy of the retrieved evapotranspiration over filled pixels has not been evaluated.

Withheld-pixel comparison of the candidate methods (run `20261209_landsat7_full_life`, PBS jobs `186427366`, `186428139` and `186430131`). Complete Landsat 7 scenes from before the failure of the scan-line corrector serve as truth: 192 scenes at 16 sites (12 per site, at least 85% clear pixels inside the footprint, spread over 1999 to 2003; cropland, grassland, tree cover, shrubland and sparse cover in Australia, the United States, China, Japan, Korea and Senegal). The scan-gap mask of a later scene of the same site is imposed on the central 768 by 768 pixel window of each target (5% to 39% of the window, median 20%), and each Landsat 7 donor loses the mask that follows the target's in the real sequence of scenes, so that donors carry shifted stripes as they do after 2003. Landsat 5 scenes, eight days from Landsat 7, act as the complete donors that Landsat 8 and 9 provide after 2013; 128 of the 192 targets have one. Scores are computed on 22.4 million withheld pixels for land surface temperature (LST), NDVI and a thermal index normalised with the 2nd and 98th percentiles of the complete scene, which stands for the retrieved evaporative fraction. The time interpolation that the workflow applies to the retrieved fraction is emulated by linear interpolation in time of the index and of NDVI between the nearest valid scenes before and after the target.

| Method | Gap pixels filled | LST RMSE (K) | NDVI RMSE | Index RMSE |
|---|---|---|---|---|
| No fill in the scene, time interpolation, Landsat 7 scenes only | 96.5% | – | 0.118 | 0.187 |
| No fill in the scene, time interpolation, all missions | 98.1% | – | 0.088 | 0.174 |
| Interpolation inside the scene | 98.1% | 1.25 | 0.070 | 0.112 |
| Local linear matching, Landsat 7 donors, then interpolation inside the scene | 99.5% | 1.14 | 0.059 | 0.106 |
| Local linear matching, all missions, then interpolation | 99.6% | 1.08 | 0.049 | 0.101 |
| Similar pixels, Landsat 7 donors, then interpolation | 99.8% | 0.99 | 0.049 | 0.097 |
| Similar pixels, all missions, then interpolation | 99.9% | 0.96 | 0.044 | 0.094 |

All donor methods use up to five donors within 64 days and the donor screen described below. The similar-pixel fill with donors of all missions has a lower index RMSE than the time interpolation at 188 to 191 of the 192 targets, than interpolation inside the scene at 133 and than the local linear matching with Landsat 7 donors at 105. Its index RMSE by land cover is 0.096 for cropland, 0.105 for grassland, 0.080 for tree cover, 0.042 for shrubland, 0.109 for bare or sparse cover and 0.101 for built-up land. By stripe width it is 0.087 (1 to 3 pixels, 3% of the withheld pixels), 0.082 (4 to 7, 34%), 0.084 (8 to 11, 42%) and 0.128 (12 or more, 21%); interpolation inside the scene gives 0.064, 0.092, 0.110 and 0.146, so it is the better estimator only for the narrowest stripes. By distance to the donor the similar-pixel error is 0.073 at 8 days, 0.099 at 16 days, 0.108 at 32 days and 0.138 at 48 days. The kernel takes 0.8 s for one target window with all its donors on one core. Tables and the figure are in `/g/data/ym05/sweb_analysis/20261209_landsat7_full_life/results/`.

Donor screen. Without a screen, four targets gave LST errors of 9 to 39 K with local linear matching from Landsat 5 donors, and three of them 5.5 to 7.6 K with similar pixels. Their donors (Landsat 5 scenes of 2001 and 2002 over China and Korea) hold surface temperatures between 150 and 373 K inside the window under clear quality flags, and the standard deviation of their LST difference from the target is 17 to 69 K, against 1 to 6 K for the other donors examined. The screen `donor_lst_sd_max_K = 8` removes them; it rejected at least one donor at 131 of the 192 targets (1.35 donors per target, which includes donors with too few common pixels), and the share of filled pixels stayed at 99.9%. The table above is from the run with the screen. Such scenes would also enter the retrieval as observations, and a plausibility screen for the scene itself is a to-do.

Grid codes. In the downloaded archives of 31 of 91 sites, all in the southern hemisphere, part of the Landsat 5 scenes carry the northern definition of their UTM zone (1,818 scenes as EPSG:326zz, 2,064 as EPSG:327zz) while every Landsat 7 scene carries the southern one. The two differ by the false northing only, and the donor reader now applies it. Before the change the module stopped at these sites on the first such donor.

Pilot processing, 9 December 2026 (PBS jobs `186433465`, `186433957` and `186437414`; rule: `similar_pixel`, donors of all missions within 64 days, at most five, `donor_lst_sd_max_K = 8`, `spatial_max_run = 24`, `partition = "both"`, `skip_complete`). The module ran on the downloaded Landsat 7 scenes of six sites for 1999 to March 2013 (US-MN1, US-Ne1, KR-CRK, DK-Vng, AU-Lon and OzNet 1436; donors Landsat 5 and 7; 937 products) and of DK-Vng and AU-Lon for March 2013 to January 2024 (donors Landsat 7, 8 and 9; 337 products). The acceptance check (four years per period; limits 3 K for the LST RMSE, 1 K for the bias and 0.15 for the NDVI RMSE) passed at all eight site-periods. In the 60 checks with at least 1,000 scored pixels the LST RMSE is 0.35 to 2.51 K (median 1.03 K) and the NDVI RMSE 0.011 to 0.149 (median 0.056). With an NDVI limit of 0.10, as configured for two Australian sites in October 2026, DK-Vng would fail in the earlier period (five of eight scenes between 0.105 and 0.149). A comparison with real masks on complete scenes at that site gave an NDVI RMSE of 0.06 to 0.18 for the fill and 0.07 to 0.35 for the time interpolation on the same pixels, so the limit of 0.15 keeps a site where the fill is the smaller error; the limit is a campaign setting that awaits confirmation.

An independent check of every fourth product (322 products, `verify_products.py` of the run folder, with its own reader of the raw scenes) found the original pixels equal to the raw values in every product, no changed pixel outside the scan-gap mask, every filled value inside the physical limits, the three bands filled together and every receipt bound to its acceptance record. In scenes with at least 90% of the pixels outside the gaps observed, 99.3% (earlier period, 108 scenes) and 99.6% (later period, 43 scenes) of the gap pixels are filled; over all scenes the share is 72% and 77%, because gap pixels under cloud stay missing. In the later period Landsat 8 and 9 supply 97% of the filled pixels at AU-Lon and 66% at DK-Vng, with a mean distance to the donor of 8 and 12 days; in the earlier period Landsat 5 supplies 50% to 78% at five sites and nothing at US-Ne1, whose catalogue holds one Landsat 5 scene after May 2003, and the mean distance is 11 to 23 days. Interpolation inside the scene supplies 0.2% to 23% of the filled pixels. One product takes 3.5 to 10 s on one core and 6 to 18 MB. Tables: `/g/data/ym05/sweb_analysis/20261209_landsat7_full_life/results/pilot_*.csv`.

Retrieval stage of the site workflow, 9 December 2026 (PBS jobs `186446048`, `186446952` and `186460749`; AU-Lon; plan and configuration of the delivered run with Landsat 7 added to `run.sensors`, the Landsat 7 catalogue merged and the rule of the pilot processing). The first job stopped in the plan check, which refused a rule ending after the development boundary; the check now admits such a rule with `partition = "both"`. The stage then prepared 205 products (acceptance 8 of 8), retrieved 565 scenes and wrote the daily product; a repeated call reused every product and scene product by its receipt. All 360 Landsat 8 and 9 scene products equal those of the delivered run in evaporative fraction, NDVI and LST. In 35 pairs of a Landsat 7 scene with the Landsat 8 or 9 scene eight days away (at least 30% of the chip valid in both), the evaporative fraction differs from the partner by −0.082 on original pixels and by −0.080 on gap-filled pixels (difference between the two within a pair: median −0.001, quartiles −0.006 to +0.001), so the fill adds no offset. The daily evapotranspiration at the tower pixel, sampled with the operator of the delivered package, agrees with the tower as before (r 0.25 against 0.21, RMSE 2.02 against 2.05 mm/day over 1,800 days). Sensor offset: the Landsat 7 evaporative fraction is 0.081 lower than that of the partner (quartiles 0.052 to 0.108; pairs of Landsat 8 and 9: +0.004), with an NDVI 0.041 lower. The cold boundary lowers the fraction by 1.25 times an NDVI difference, and across the pairs the two differences correlate with r = 0.82 and a slope of 1.16. The lower NDVI of ETM+ against OLI is documented (Roy et al., 2016, Remote Sensing of Environment 185, 57–70). In the raw scenes of 2013 to 2019 (original pixels, pairs eight days apart) it is 0.040 lower at AU-Lon (202 pairs, sparse grassland, NDVI 0.16) and 0.009 lower at DK-Vng (19 pairs, cropland, NDVI 0.72). A cross-sensor adjustment of the reflectances is therefore required before Landsat 5 or 7 enter delivered products; it is not implemented. Negative NDVI: 0.36 per 10,000 original pixels and 2.40 per 10,000 filled pixels (similar-pixel estimate 0.30, fallback estimate 107, interpolation inside the scene 0.90), each of which the retrieval turned into an evaporative fraction of one. With `ndvi_sign_guard = true` on the same 205 scenes (PBS job `186464962`), 96,807 filled pixels of the product windows are withdrawn in 196 products and all but 4,407 are filled again by the interpolation inside the scene. Inside the site chip the filled pixels with a negative NDVI fall from 718 to 184 (0.61 per 10,000; none from the similar-pixel estimate, 157 from the fallback, 27 from the interpolation), each of them shown by its donor or by the observed pixels on both sides of the stripe, and the eight acceptance checks keep their results (LST RMSE 0.35 to 0.82 K). The stages after retrieval have not run with Landsat 7, and the evidence is one site.

Unit tests cover the similar-pixel estimate on three field classes with class-specific change (exact for reflectance, within 0.1 K for LST, and at least ten times closer than one regression per window), donor order and joint filling of the bands, rejection outside the physical limits, the fallback to the mean change, the support minimum, interpolation inside the scene (run limit, bounds, eligibility, both axes), donor order across missions and the development boundary, the donor screen with stable donor indices, products written from donors of another mission under either UTM definition on both sides of the boundary, the acceptance receipt, rejection of a changed donor file and of a donor of another zone, and the wiring of the site workflow (unchanged selection and no product for Landsat 8 and 9 plans; an error without a rule or outside its window; `sensor_windows`). Locally 611 tests passed with the interpreted backend (26 cases that need the compiler were skipped). The compiled suite passed on Gadi (660 tests, PBS job `186433880`).

## Upstream interface law and five-day supply scale, 9 December 2026

`swb-implicit-upstream-diffusivity-2p-v5` takes the diffusivity of the layer the water leaves for the diffusive exchange between layers and lengthens the supply time scale from three to five days. On Gadi, PBS job `186446969` passed the full suite of 659 tests with the compiled backend. The interpreted backend passed the suite locally (608 passed; 28 cases that need the compiler were skipped). The analytical Jacobian agrees with central differences within a relative difference of 1.2e-7 at 4,000 random column states per interface law away from the switches of the rate laws; 3,493 of these states hold an upward gradient at one interface or more.

The two settings come from the station-pixel pilot of 9 December 2026 at the 322 retained sites. The pilot replayed the evaluated pixel of every delivered package with a copy of the v4 kernel and compared two routes: calibration of two to six parameters per site against GSSM or against the station record of the years to 2020, and structural settings with one value for all sites. Calibrating `diff_factor` and `root_beta` per site against the GSSM RMSE changed the median correlation with surface probes in 2021–2025 by −0.006, and calibrating them against the station's own earlier record gained 0.011. The upstream law with a five-day supply scale gained the same amount with no fitted value. The pilot scripts and tables are in `/g/data/ym05/sweb_analysis/20261209_calibration_pilot`.

PBS job `186447088` replayed the same pixels with the kernel of this branch (1,411,247 site-days for 2014–2025, default parameters, forcing, soil, initial state and observation pairs of each delivered package). With the upper-layer law and a three-day scale the branch kernel returns the v4 states and budget terms of all 322 sites without any difference. With the upstream law, a five-day scale and the diffusivity scale of 1,000 mm that was the default when the job ran, it agrees with the kernel copy of the pilot within 8.8e-15 m³ m⁻³ in the states and 4.5e-13 mm in the budget terms. The table below and the full-chip runs that follow it use that scale; the default of 1,500 mm is recorded at the end of this section.

| Median over sites | v4 | v5 | Median change | Sites with a gain |
|---|---:|---:|---:|---:|
| R with surface probes, 2021–2025 (122 sites) | 0.650 | 0.669 | +0.011 | 80% |
| R with surface probes, to 2020 (169 sites) | 0.615 | 0.630 | +0.009 | 76% |
| R with deeper probes, 2021–2025 (196 sites) | 0.534 | 0.550 | +0.006 | 70% |
| R with GSSM, 2014–2018 (322 sites) | 0.706 | 0.711 | +0.005 | 64% |
| R with GSSM, 2019–2020 (322 sites) | 0.740 | 0.752 | +0.005 | 66% |
| R with tower ET, 2021–2025 (61 sites) | 0.742 | 0.751 | +0.008 | 82% |
| Tower ET bias, 2021–2025 (mm day⁻¹, 62 sites) | −0.213 | −0.194 | +0.016 | 84% |
| Unbiased RMSE against surface probes, 2021–2025 (m³ m⁻³) | 0.076 | 0.064 | −0.008 | 96% |
| Bias against surface probes, 2021–2025 (m³ m⁻³) | +0.022 | +0.037 | +0.011 | – |
| Standard deviation of the surface layer relative to GSSM | 1.89 | 1.59 | −0.26 | – |
| Unmet share of the requested ET | 18.2% | 16.7% | −0.8 points | 92% |
| Realised ET (mm yr⁻¹) | 463 | 467 | +4.8 | – |
| Drainage (mm yr⁻¹) | 197 | 191 | −4.7 | – |

Surface probes start at the surface and end within 10 cm; deeper probes start at 5 cm or below. A gain is a higher correlation, a smaller unbiased RMSE, a smaller unmet share, or an ET bias closer to zero by its sign (the absolute ET bias falls at 68% of the sites). Every site-day completed in one implicit step under both formulations. The largest profile and layer residuals under v5 were 8.2e-14 and 4.5e-14 mm, and states stayed within physical capacity.

The simulate and evaluate stages of the site workflow then ran under v5 over the full chip of five sites (PBS jobs `186447245` to `186447250`, 15,970 to 28,894 admitted columns per site), in separate work folders, from copies of the prepared inputs of the delivered v4 runs. The retrieval, the preprocessing and the physical reference of those runs were reused unchanged, so the forcing scores of the two evaluations are identical. Every run passed the simulation acceptance and the product validation of the workflow: no state outside physical bounds in 70 to 127 million valid cell-days per site, one implicit step on every cell-day, and an exported closure within 3e-6 mm. Scores are those of the workflow's own evaluation (clean pairs, mean over the operators of a site, v4 → v5).

| Site | Soil moisture R, to 2020 | Soil moisture R, 2021–2025 | Tower ET R, 2021–2025 | Unmet share of requested ET | Realised ET (mm yr⁻¹) |
|---|---:|---:|---:|---:|---:|
| AU-Lon (semi-arid grassland) | 0.22 → 0.35 (1 operator) | 0.19 → 0.24 (2) | 0.70 → 0.71 | 67.9% → 65.4% | 233 → 251 |
| US-Ne1 (irrigated maize) | 0.52 → 0.54 (4) | 0.54 → 0.56 (4) | 0.74 → 0.78 | 28.0% → 27.4% | 596 → 601 |
| DK-Vng (cropland, low-demand gap rule) | 0.20 → 0.21 (5) | 0.63 → 0.63 (5) | 0.64 → 0.64 | 5.2% → 4.4% | 427 → 431 |
| SCAN 5115 (driest ISMN station of the suite) | 0.20 → 0.26 (4) | 0.23 → 0.28 (3) | – | 73.3% → 72.7% | 181 → 186 |
| RISMA 3290 (tolerance step of the soil-support rule) | 0.25 → 0.29 (16) | 0.41 → 0.43 (15) | – | 24.6% → 23.7% | 390 → 394 |

The correlation rises at 49 of the 59 soil-moisture comparisons of the five sites. At AU-Lon and SCAN 5115 the requested ET exceeds the rain supply by a factor of two or more under both formulations.

Default diffusivity scale. PBS job `186450563` ran 60 settings under the upstream law at the same 322 station pixels (diffusivity scale 500, 1,000, 1,500, 2,000, 3,000, 4,500 and 7,000 mm, or 0.5, 1 and 2 times the value implied by the retention curve; supply scale 3, 4, 5, 6, 7 and 10 days) and scored each by correlation against cleaned station series, GSSM1km and tower evapotranspiration. The cleaned series hold one record per site and depth interval: probes at one depth are shifted to their common mean and combined by the daily median, after flat runs of ten days or more and values copied between sites were removed (875 series at 289 sites). A setting was selected on the years to 2020 at one half of the stations and scored on 2021–2025 at the other half, in 2,000 random splits (269 stations with a series).

| Diffusivity scale, supply scale | Surface probes, 2021–2025 | Deeper probes, 2021–2025 | GSSM1km, 2014–2018 | Tower ET, 2021–2025 | Unmet share of requested ET |
|---|---:|---:|---:|---:|---:|
| 1,000 mm, 5 days | +0.012 | +0.006 | +0.005 | +0.008 | −0.8 points |
| 1,500 mm, 5 days (default) | +0.019 | +0.011 | +0.001 | +0.009 | −1.3 points |
| 2,000 mm, 5 days | +0.021 | +0.013 | −0.003 | +0.010 | −1.6 points |
| 3,000 mm, 5 days | +0.023 | +0.014 | −0.013 | +0.009 | −2.1 points |
| Retention curve, 5 days | +0.020 | +0.011 | −0.019 | +0.011 | −2.8 points |

The entries are median changes in correlation over sites against v4. Selected on station correlation alone, the splits choose 7,000 mm, the retention-curve value or 4,500 mm with a ten-day scale (72% together); held out, this gains 0.025 at surface probes and 0.015 at deeper probes, lowers the correlation with GSSM1km by 0.035 and raises the unmet share by 0.8 points. Among the settings that do not lower the correlation with GSSM1km in the selecting half, 1,500 mm with five, six or seven days is chosen in 95% of the splits; held out, it gains 0.021 at surface probes (quartiles 0.017 to 0.024), 0.012 at deeper probes, 0.001 against GSSM1km and 0.010 against tower evapotranspiration. With the scale kept at 1,000 mm the held-out gains are 0.014, 0.007, 0.004 and 0.009. The default is therefore 1,500 mm with the five-day scale. Every upstream setting makes the surface layer wetter against the probes (bias +0.012 m³ m⁻³ at the default) while the unbiased RMSE falls (−0.009 m³ m⁻³). The stations that select a shared value no longer evaluate it independently, which is why stations and years are withheld in the splits.

PBS job `186474059` replayed the 322 station pixels with the kernel and the defaults of this version (`DEFAULT_DIFF_FACTOR`, `TAU_DAYS`, `INTERFACE_DIFFUSIVITY` and `DEFAULT_ROOT_BETA` read from the source; 1,411,247 site-days). The states agree with the kernel copy of the calibration at the same scale within 8.9e-12 m³ m⁻³ and the budget terms within 4.5e-10 mm, and the scores equal those stored by the calibration to the eight digits stored. The largest layer residual is 4.3e-14 mm and every state lies inside physical capacity. The compiled suite passed with the new default (660 tests, PBS job `186472768`). The simulate and evaluate stages over full chips have not run at 1,500 mm.

Four limits apply. The complete suite, the figures and the site packages were not regenerated under v5, and the full-chip check covers five sites. The two settings were chosen on these station comparisons, which include the years 2021–2025; the gain is of similar size in the years to 2020 (+0.009 at 169 sites) and afterwards (+0.011 at 122 sites). The surface layer is wetter under v5 by 0.009 m³ m⁻³ at the median site, and its bias against surface probes grows from +0.022 to +0.037 m³ m⁻³ while its unbiased error falls. The unmet share of the requested ET stays near 17%, so the cause of that shortfall lies outside these two settings. The scripts, tables and logs are in `/g/data/ym05/sweb_analysis/20261209_formulation_v5`.

## Tolerance step of the soil-support rule, 8 December 2026

Screen before the change (no package code changed): for the 36 sites excluded by the strict rule, the share of each candidate cell with hydraulic estimates was computed with the intersection weights of the reference derivation. At a tolerance of 1 the screen reproduces the retained fraction recorded by the run at all 19 sites that stopped on 7 December 2026 (largest difference 5e-7). A tolerance of 0.95 returns 8 eligible sites, 0.9 returns 15, 0.85 returns 17 and 0.8 returns 18; 13 sites stay below the minimum area at every tolerance. Table: `/g/data/ym05/sweb_analysis/20261208_soil_tolerance_screen/results/soil_tolerance_summary_20261208.csv`.

Dry check of the implementation, 8 December 2026. The reference step of the site workflow (`pysweb.site_workflow.references`) was run from the branch source with `partial_hydraulic_area_tolerance` of 0.9 added to each plan, writing into a separate folder, for the 98 sites of run `20261207_low_demand_gap_rule` that have a working directory. At all 79 delivered sites the derived artifact equals the delivered reference file exactly (policy `available-native-cells-v2`, identical `artifact_id`). Of the 19 sites that stopped under the strict rule, 16 pass with policy `available-native-cells-v3`: 50.0% to 71.4% of the candidate area is retained (18.2% to 48.7% under the strict rule), 5 to 16 cells per site are retained with partial estimates, and 0.7% to 3.6% of the reference area has no estimate. Two of them retain exactly the minimum (COSMOS-UK 4857 and HOBE 1857, 50.0%). One of the 16, COSMOS-UK 4870, fails the separate eligibility condition of the campaigns (no soil fields at its station pixel) and stays excluded. Three sites still stop: DE-RuR (25%), RISMA 4440 (41%) and RISMA 3306 (43%). The other 28 plans of that folder belong to sites that were never run and have no working directory; they were not checked. Table: `/g/data/ym05/sweb_analysis/20261208_soil_tolerance_rule/results/dry_tolerance_gap_run_20261208.csv`.

Unit tests cover the unused second step (artifact identical to the strict one), retention at the tolerated share with the reason and share recorded per cell, hydraulic means over the area with estimates, the minimum-area failure, rejection of finite invalid hydraulics, malformed tolerances, and the requirement of the soil rule. The full suite passed on Gadi with the compiled backend (648 tests, PBS job `186252132`) and locally with the interpreted backend (599 passed; 26 cases that need the compiler were skipped).

Site workflow pilots, 8 December 2026 (run `20261208_soil_tolerance_rule`, frozen source `ed63f73`, one site per network): COSMOS-UK 4856 (PBS compute job `186259380`), HOBE 1851 (`186259390`) and RISMA 3290 (`186259405`) passed every stage and delivered a package. Each delivered reference carries policy `available-native-cells-v3` and the same `artifact_id` as the dry check: 65.2%, 64.1% and 64.9% of the candidate area retained (26.1%, 48.7% and 48.7% under the strict rule), with 9, 6 and 6 cells retained on partial estimates. An independent check of the three packages found seven passed receipts with one software identity, no file older than the run, ET complete on 98.5% to 100% of the chip, soil moisture below porosity at every sampled block, a closed water balance and score rows equal to those recomputed from the exported pairs (20, 5 and 31 soil-moisture comparisons; median R 0.77, 0.62 and 0.33). Table: `/scratch/dt1/yy4778/sweb_analysis/20261208_soil_tolerance_rule/results/package_verification_20261208pilots.csv`.

Second-reader check before the merge, 8 December 2026: on 400 random patterns of missing native pixels, the 1,200 outputs or error messages of plans without the new key equal those of `main` (`be876c5`); with the key, all 597 cases that pass the strict rule give the identical v2 artifact, and the second step runs only where `main` stops. Every consumer of the reference artifact and of the policy was traced (`load_reference`, calibration, frozen support, `science_identity`, receipts, finalise, evaluation, figures); none reads a v3 field. Known limits, outside the setting in use (0.9 with a minimum area of 0.5): a tolerance below 1e-12 passes validation and would retain cells without estimates, and with a minimum area of 0 the second step is skipped, as on `main`. A lower bound for the tolerance is a to-do.

## Low-demand rule for long scene gaps, 7 December 2026

Status: run in the site workflow since 7 December 2026 with `max_gap_days = 160` and `max_demand_days = 64`; Yi Yu accepted these limits on the same day.

USGS does not process Landsat 8 and 9 scenes to surface reflectance when the solar zenith angle exceeds 76° (Landsat Collection 2 surface reflectance documentation), which explains the winter gaps in the scene catalogues at higher latitudes. The frozen catalogues of 141 sites hold 368 gaps above 64 days in 2014–2020 (80 to 144 days); 325 are centred within 1.5 months of the winter solstice.

The rule was applied to these catalogues with `pysweb.forcing.low_demand_gaps` and the stored ERA5-Land tall-crop reference evapotranspiration of each site (window mean, 2014–2020), with `max_gap_days = 160` and `max_demand_days = 64`. The 325 winter gaps hold 8 to 65 demand days (median 26); the 43 gaps in other seasons hold 20 to 160 (median 46). The rule admits 324 winter gaps and 26 others, and every gap is admitted at 126 of the 141 sites (24 FLUXNET, 102 ISMN). With 48 demand days the count is 100 sites, and with 32 it is 51. A catalogue lists scenes before retrieval, and scenes rejected during retrieval can lengthen a gap, so these counts are upper bounds until the workflow has run. Tables: `/scratch/dt1/yy4778/sweb_analysis/20261207_low_demand_gap_rule/results/gap_rule_catalogue_20261207.csv` and `gap_rule_sites_20261207.csv`.

Unit tests cover the decision per gap (calendar limit, demand limit, missing demand, invalid limits, demand calendar), interpolation inside admitted gaps only, linearity between the bounding scenes, the flag `low_demand_gap_extended`, identity with the previous reconstruction outside long gaps and without the table, the partition boundary, and the record written by `run_scene_workflow`. Locally 583 tests passed with the interpreted backend (26 cases that need the compiler were skipped). The compiled suite passed on Gadi (636 tests, PBS job `186161468`).

Dry check on stored retrievals (PBS job `186164603`). `reconstruct` was applied with the rule to the scene values stored by the October runs of 81 sites with long gaps. Without the rule no site has a pixel with complete 2014–2020 forcing. With 64 demand days 69 sites do, which is every site without a refused gap, and the forcing is complete over at least 99% of the chip at 56 of them; with 48 demand days the count is 58 sites and with 32 it is 30. Days inside admitted gaps carry a median of 1.3% of the annual evapotranspiration (maximum 6.7%). The check reads scene values back from the daily file, so pixels that the first run could not fill get a second filling attempt, and it is slightly optimistic for them. Table: `/g/data/ym05/sweb_analysis/20261207_low_demand_gap_rule/results/dry_gap_rule_20261207.csv`.

Site workflow, 7 December 2026 (commit `d13c58b`). Three pilot sites passed retrieval and preprocessing with all 15 of their long gaps admitted. US-MN1 and DK-Vng completed every stage, with complete development forcing on 99.9% of the chip pixels. On the filled days the forcing at the station pixel averaged 0.07 mm per day against 0.11 at the tower at US-MN1 (79 days) and 0.02 against 0.02 at DK-Vng (208 days with measurements); the filled days hold 0.2% and 4.8% of the total evapotranspiration of the two chips. COSMOS-UK 4870 stopped at the reference step under the soil-support policy, which is independent of this rule. A further 95 sites were submitted the same day, and 13 of them had completed every stage when this note was written. Tables: `/g/data/ym05/sweb_analysis/20261207_low_demand_gap_rule/results/pilot_verification_20261207.csv` and `site_status.csv`.

The catalogue check and the dry check concern the forcing only. The reference step and the station pixel are screened separately before retrieval (`reference_denominators.py` and `chip_soil_cover.py` in the same run folder).


## Soil-support rule for physical references, 6 December 2026

The reference derivation was run as a dry check, with the true forcing-support mask and corrected soil predictors, at 38 sites that had stopped with "Missing native hydraulic porosity within frozen footprint" (15 October and 4 December runs; four further sites lack a readable GSSM file). With `exclude_cells_without_hydraulics` and the unchanged 50% minimum area, 34 sites pass: 1 to 12 candidate cells are excluded for missing hydraulics, 61% to 98% of the candidate area is retained, and soil fields are valid at every station pixel. Four sites stop: CH-Aws (no cell with complete hydraulics), IT-MtM and IT-MtP (13% retained) and RISMA 3298 (8% retained); the maximum organic matter within these chips is 24% to 52%. Table: `/g/data/ym05/sweb_analysis/20261206_soil_support_sites/results/soil_rule_screen.csv`.

Unit tests cover exclusion with identical GSSM and hydraulic support, the reason recorded per cell, the minimum-area and empty-support failures, rejection of finite invalid hydraulics and of malformed flags, and numerical identity with the v1 policy when no cell lacks hydraulics. The full suite passed on Gadi with the compiled backend (633 tests, PBS job `186115615`) and locally with the interpreted backend (584 passed; 26 cases that need the compiler were skipped).

Site runs, 6 and 7 December 2026. All 34 sites completed every stage of the site workflow under the policy (run `20261206_soil_support_sites`, commit `4e6c500`, 3,875 SU). The artifacts record 61% to 100% of the candidate area retained. The fractions differ from the dry check at 10 sites, where preprocessing with the corrected soil predictors produced a different support mask from the stored October mask (fewer cells at nine sites). An independent read of the 34 packages found policy `available-native-cells-v2` in every artifact, porosity between 0.38 and 0.66, soil moisture within zero and porosity on 19 sampled days, and no simulated value at a pixel without soil fields. The candidate cells are those of the prepared support mask, which omits cells with incomplete aggregated soil fields or forcing. Measured against every GSSM cell touching the chip, five of the 34 sites retain 35% to 46%; soil fields cover 60% to 100% of each chip and every station pixel. Tables: `/g/data/ym05/sweb_analysis/20261206_soil_support_sites/results/harvest_verification_20261207.csv` and `soil_verification_20261207.csv`; `/g/data/ym05/sweb_analysis/20261207_low_demand_gap_rule/results/reference_denominators_soil34_20261207.csv` and `chip_soil_cover_soil34_20261207.csv`.

## OpenLandMap no-data encoding, 6 December 2026

Stored native predictors at 381 sites were scanned on 5 December 2026: 360 sites had organic-carbon zeros stored as missing and 137 had masked cells stored as 255 in clay, sand and organic carbon.

The corrected loader was run against Earth Engine on the SCAN 5021 soil footprint (5 layers, 37 × 50 native cells). The grid matched the stored cache exactly. For each predictor, the 500 masked cells are missing (stored as 255 before); 1,165 organic-carbon cells hold a true 0 (stored as missing before); maxima are clay 30, sand 90 and organic carbon 21 encoded units.

Chip soil fields were recomputed from the stored and the corrected predictors at three completed sites (HOAL 4577, HOAL 4574, SCAN 5094; 170 × 170 pixels, five layers). The stored predictors reproduce the delivered porosity exactly in every layer. With the corrected predictors, the pixels with porosity above 1 (27 and 108 in layers 4 and 5 at HOAL 4577; 19 and 100 at HOAL 4574) are missing, as are all pixels within one native cell of a masked cell; layers 1 and 2 are otherwise identical; deep-layer porosity changes by a median of up to −0.019 and at most 0.095 m³ m⁻³ at SCAN 5094, where true organic carbon replaces the default.

Regenerated predictors at 38 sites that had stopped at the reference step give the same cells without hydraulics at 37 sites. Those cells have organic matter above the 8% limit (36 sites) or no OpenLandMap data (21 sites), so the correction alone does not change those stops.

With regenerated caches at SCAN 5021, the offline cache resolution used by preprocessing returned both the reference-grid and the chip footprint without network access, and offered no legacy cache from the working directory. Unit tests cover a GeoTIFF tagged with nodata 0, the sentinel request, the range check, rejection of earlier caches, cache selection beside a larger legacy file, the two acquisition footprints and the source container. The full suite passed on Gadi with the compiled backend (629 tests, PBS job `186115241`) and locally with the interpreted backend (580 passed; 26 cases that need the compiler were skipped). Scripts and tables are in `/g/data/ym05/sweb_analysis/20261206_openlandmap_nodata`.

## Implicit daily step, 4 December 2026

`swb-implicit-depth-extraction-2p-v4` advances each day with one backward-Euler step. On Gadi, PBS job `185905067` passed the full suite of 619 tests with the compiled backend. The interpreted backend passed the suite locally (570 passed; 26 cases that need the compiler were skipped).

The same job replayed the evaluated station pixel of all 92 sites that held a delivered evaluation package on that date (403,236 site-days for 2014–2025, uncalibrated default parameters). Forcing, soil properties, initial state and settings came from each delivered package, and every variant was scored with the delivered observation pairs and operators. The reference solution used the explicit kernel of commit `162b9f1` at 96 steps per day, which agrees with 384 steps per day within 0.0004 m³ m⁻³.

| Median over sites or comparisons | Explicit daily update (v3) | Implicit daily step (v4) |
|---|---:|---:|
| RMSE to the fine-step reference, 0–5 cm (m³ m⁻³) | 0.149 | 0.004 |
| RMSE to the fine-step reference, 5–15 cm (m³ m⁻³) | 0.158 | 0.003 |
| Soil moisture R against in-situ observations (577 comparisons, 76 sites) | 0.22 | 0.56 |
| Soil moisture bias (m³ m⁻³) | −0.077 | −0.024 |
| Soil moisture unbiased RMSE (m³ m⁻³) | 0.083 | 0.054 |
| ET R, 2016–2020 / 2021–2025 (33 / 27 sites) | 0.66 / 0.71 | 0.74 / 0.75 |
| ET bias, 2016–2020 / 2021–2025 (mm day⁻¹) | −0.70 / −0.57 | −0.16 / −0.14 |
| Realised ET (mm yr⁻¹) | 285 | 432 |
| Drainage plus overflow (mm yr⁻¹) | 368 | 167 |

The largest surface-layer RMSE of the implicit step against the reference at any site was 0.006 m³ m⁻³, and its largest single-day difference was 0.038 m³ m⁻³. Every site-day completed in one implicit step. The largest profile and layer residuals were 6.8e-14 and 4.2e-14 mm, and states stayed within physical capacity. A 7 × 3 grid of `diff_factor` (10–10,000) and `root_beta` (0.92–0.985) added 8.06 million site-days, of which 39 used a refined interval. The compiled implicit kernel took 1.6 times the wall time of the explicit kernel per column.

Two design choices were checked on the same cohort. Marking saturated layers as an explicit set removed the six site-days on which an iteration that changed branch at pore capacity had stalled on near-saturated clay profiles. A supply coefficient `expm1(h/τ)`, which makes pure supply-limited drydown exactly exponential, gave the same median RMSE to the reference and larger upper quantiles (0–5 cm maximum 0.0064, 15–30 cm maximum 0.0078 against 0.0043); the backward-Euler coefficient `h/τ` was retained.

The comparison covers one column per site. Full 30 m grids, production calibration and site acceptance were not rerun for this revision, and the in-situ periods had been inspected in earlier evaluations. The scripts, tables and logs are in `/g/data/ym05/sweb_analysis/20261204_implicit_kernel_port`.

## Daily conservative SWB and actual-2013 initialization, 18 October 2026

The daily formulation uses one bounded update per day. On Gadi, PBS job `181507403` passed the full suite of 454 tests. After extending the initialization default to normal runs and adding output flags, job `181507474` passed 83 affected workflow/grid/protocol tests. Together these cover 458 distinct tests; unchanged solver evidence is reused.

The second job also checked all 48 Yanco and 37 Narrabri frozen GSSM cells with actual 2013–2020 forcing at three fixed diffusivity/beta combinations (255 column trajectories). Independent daily layer and profile balances passed; the largest layer residual was 6.14e-14 mm and the largest complete-trajectory residual was below 2.6e-12 mm. Every valid day used one update, states stayed within physical capacity, and actual plus unmet E/T reproduced requested E/T. Selected columns passed interpreted/compiled parity, exact restart continuity at 2014-01-01, and fixed-tau sensitivity balance checks.

Yanco used 276 actual warm-up days from 2013-03-31, and Narrabri used 251 from 2013-04-25. No artificial years were added. Independently reconstructed native-cell objectives matched the implementation at all three parameter combinations and excluded every 2013 observation. Warmed complete-objective timings were approximately 0.24–0.25 s for Yanco and 0.19 s for Narrabri. These are fixed-candidate timings, not measured optimizer convergence times.

The earlier subcycled production jobs were cancelled at the user's request. No production calibration, full fine-grid rerun or new observational-skill assessment was performed for this revision. Conservation and bounds checks do not establish equivalence to the subcycled equations, within-day flux accuracy, or independence from the assumed field-capacity start. Earlier calibration coefficients require refitting.

Post-push CI exposed unconditional imports of optional Numba in three tests. Those cases now skip when the optional dependency is absent, while a Linux CI job explicitly installs the `speed` extra and runs the compiled backend. The other Linux and macOS jobs continue to check the base installation. This correction changes test dependency handling, not model calculations.

## Native grids and paired products, 17 October 2026

The revision was exercised on Gadi with the existing Python 3.12.12 geospatial runtime, under explicit PBS CPU, memory and storage allocations.

- **355 tests passed.** New checks cover native CRS/affine preservation, integer-pixel export windows, mixed-band rejection, complete-footprint aggregation, cell–day errors that cannot cancel spatially, temporal holdout isolation and exact final SEB/SWB grid equality.
- The offline integration prepares native GSSM and 30 m UTM grids, fits two domain scalars, runs both scenarios and writes both consolidated products with soil, forcing and budget auxiliaries. It checks a synthetic European UTM domain; the fixture's zero-iteration candidate tests orchestration, not optimizer convergence or predictive skill.
- The source distribution and wheel built successfully using the installed `uv` and setuptools. The wheel was installed into an isolated job-local target, imported outside the checkout, and completed the two-worker offline demo with a maximum daily budget residual of **2.58 × 10⁻¹⁴ mm**. The shared runtime was unchanged.
- Bounded live Earth Engine downloads passed native-grid verification for Landsat, ERA5-Land, NASADEM, OpenLandMap clay/sand/organic carbon and GSSM. The live OpenLandMap transform used 0.002083333° spacing, illustrating why source metadata must be read rather than inferred from a nominal metre scale.
- Native NASADEM export was tested against its global source origin; explicit pixel dimensions avoid Earth Engine constructing an excessively wide crop. DEM preparation also requires complete native ERA5 pixel footprints.

The live test checks acquisition and georegistration, not a complete regional calibration. A full native-grid Yanco/Narrabri rerun and independent field validation remain separate work. Native-grid calibration can reduce solver cost; these software checks do not establish improved accuracy, exact coarse-to-fine equivalence or a measured GPU speedup. NetCDF dependency, alias-deprecation and TIFF band warnings were recorded; successful numerical and file checks are the evidence reported here.

## September 2026 update

The modernization was checked locally with Python 3.12.12:

- 231 pytest tests passed, including the existing numerical helpers and new solver, local soil, calendar, calibration-support, download-integrity and workflow tests.
- Source distribution and wheel built successfully. The wheel was installed and imported from `site-packages` outside the repository; the two-worker offline demo completed with a maximum daily water-budget residual of 2.58 × 10⁻¹⁴ mm.
- The demo exercised real NetCDF writing/reading, two-layer custom soil preparation, partial-window output using full-month rainfall, and final-state/QC/budget export.
- Wet, dry and saturation tests covered one-, two- and five-layer profiles. Restart and state-timing tests checked the complete direct-solver sequence.
- Real synthetic GeoTIFF tests exercised MLConstraints inputs and download-cache integrity. Invalid custom units, depths, CRS and hydraulic values were rejected.
- Shell launchers ran from an unrelated working directory; notebook Python cells compiled and the offline notebook client executed.
- Local documentation links, retired-namespace imports, undefined names and Git whitespace checks passed. A time-series diagnostic was rendered and visually inspected.

The local test environment emitted one NumPy binary-compatibility warning when loading its existing NetCDF dependency. NetCDF round-trip and installed-wheel demo checks completed successfully. CI performs the tests and wheel/demo checks on fresh Linux/macOS environments.

Live Earth Engine acquisition, a regional SSEBop-to-SWB run, MLConstraints RDS extraction through R, and independent observational validation were not performed as part of this verification. The download transport is mocked in integrity tests; raster and output validation use real local files. No predictive-skill claim follows from these software checks.
