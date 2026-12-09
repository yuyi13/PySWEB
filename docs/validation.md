# Validation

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
