# Changelog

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
