# Repeat a released run

A SWEB data collection gives the daily soil moisture and water fluxes of a site together with what the soil water balance started from: daily rain, the requested evapotranspiration (ET), the vegetation index NDVI, the soil layers, and the settings of the run in the headers of the files. `pysweb collection-rerun` computes the balance again from these files, for 2 purposes:

- **Check a release.** With the settings of the files, the command has to give back the released values.
- **Change the dry bound.** The run is computed again with another limit to which the upper soil can dry, while rain, requested ET and soil stay as they are.

The requested ET is an input here. It comes from Landsat images, which the files do not hold, so a change in the retrieval of ET needs the whole [workflow](workflows.md).

The data collections of the SWEB papers are in preparation. This page will name their address when they are public.

## The files of a run

| File | Option | What the command takes from it |
|---|---|---|
| `SWEB_<site>_soil_moisture.nc` | `--soil-moisture` | The settings of the run (attributes that begin with `sweb_`), its first day (`run_start`), and the released soil moisture for the comparison |
| `SWEB_<site>_water_fluxes.nc` | `--water-fluxes` | The released ET, transpiration, drainage and overflow for the comparison |
| `SWEB_<site>_forcing.nc` | `--forcing` | Daily rain, requested ET and NDVI from the first day of the run |
| `SWEB_<site>_soil_layers.nc` | `--soil-layers` | The hydraulic properties and the depths of the layers |

The 4 files have to belong together. The command compares their sites, grids, layers, days and settings first, and it refuses a file with a setting that this version of PySWEB does not know, or of another formulation of the model.

## Check a release

Install the package with its compiled solver (`python -m pip install "pysweb[speed]"`). Then:

```bash
pysweb collection-rerun \
    --soil-moisture SWEB_<site>_soil_moisture.nc --water-fluxes SWEB_<site>_water_fluxes.nc \
    --forcing SWEB_<site>_forcing.nc --soil-layers SWEB_<site>_soil_layers.nc \
    --output-dir outputs/rerun --workers 4
```

The command computes every square of the grid, compares the new values with the released ones, and writes new files if they agree. With `--check-only` it computes 100 squares in every part of the grid (`--check-squares`) and writes the report alone.

The files store whole numbers: soil moisture in steps of 0.0001 m³ m⁻³, NDVI in steps of 0.0001, and rain, requested ET and fluxes in steps of 0.001 mm. The released run had its inputs before this rounding, so a repeated value can differ by one step. After heavy rain on a wet soil, the rounding can also change the number of steps in which the solver passes a day, and the values then differ by more for a while. The comparison passes under 3 conditions:

- The same values are missing in both, and the same days have a solution.
- At most 1% of the values of each layer and each flux differ by more than one step.
- The mean of each layer and each flux agrees within 0.05 steps.

The mean is the sharp test. On 144 squares of each of 10 released runs, the rounding moved it by less than 0.005 steps. In the 8 runs that have a dry factor, a factor that was wrong by 0.0005 moved it by 0.12 steps or more ([the checks](validation.md)).

## Another dry bound

[The dry bound](swb-formulation.md) limits how far the upper 30 cm can dry. `pysweb dry-bound` writes the record of a bound that follows from the aridity index of a place, and the rerun takes this record:

```bash
pysweb dry-bound --name <site> --aridity-index 0.45 --output-dir outputs/bound
pysweb collection-rerun \
    --soil-moisture SWEB_<site>_soil_moisture.nc --water-fluxes SWEB_<site>_water_fluxes.nc \
    --forcing SWEB_<site>_forcing.nc --soil-layers SWEB_<site>_soil_layers.nc \
    --reference-file outputs/bound/reference.json --attributes texts.json \
    --output-dir outputs/rule --workers 4
```

- **The name** is the one in the attribute `site` of the files. A record of another site is refused.
- **The index** is stated in this example. With `--point <longitude> <latitude> --gee-project <project>` in its place, the command reads it from the Global Aridity Index, version 3, at the square that holds the station. The same station and index always give the same record, so its identifier can be compared with the attribute `sweb_reference_artifact_id` of a file.
- **The settings of the files come first.** They are tried on 100 squares in every part of the grid. New files are written only if the settings give back the released values in every part, so a difference between the new and the released files comes from the bound. Where the new bound has the dry factor of the files, as in many humid places, the values have to stay on the whole grid, and only the header changes.
- **Texts of the header.** A released file names the product behind its dry bound in texts such as `source` and `acknowledgement`. The command refuses to write a header that still names the former product, and it lists the attributes. `texts.json` holds their new texts as a JSON object, `{"source": "…", "acknowledgement": "…"}`, and the command takes them as they are; `null` removes an attribute. The settings, the site, the dry bound, the period and the checksums follow from the run, so they cannot be stated there.

Some files ask for more:

| Files | What they need |
|---|---|
| Site-calibrated mode (`mode = "calibrated"`) | Their site factors were fitted under the present dry bound and belong to it. A new bound goes in together with a new site calibration record (`--site-calibration-file`). This record names the new reference record and a fit with the daily rain as it is. If the period or the observations of the fit change, texts on the former fit are refused as well. The record holds 2 bounds (versions 1 and 2) or six values (`site-parameters-v3`): a six-value record also sets the root coefficient, the supply timescale in whole days, the diffusivity length with the fixed scale, and the drainage slope, and the new header states them in `sweb_root_beta`, `sweb_tau_days`, `sweb_diffusivity_factor`, `sweb_diffusivity_scale` and `sweb_drainage_slope`, with the version of the record in `sweb_site_calibration_version`. Files that hold six values take a six-value record only. The report repeats the rain product that the record names, for a comparison with the attribute `source` |
| Files with a label of their dry bound (`variant`), in the header and in the file names | The label of the new bound, `--variant LABEL` |
| Thresholds from the wilting point (`sweb_extraction_threshold = "wilting-point"`) | These runs have no dry factor, so they take no reference record |

## What is written

| File | Content |
|---|---|
| `…_soil_moisture.nc`, `…_water_fluxes.nc` | The new values in the form of the released files: the same variables, days, grid, rounding and storage. The header holds the new settings, the identity of the record, the checksums of the 4 input files, and one more line in `history` |
| `…_rerun.json`, or `…_check.json` with `--check-only` | Whether the run passed (`passed`) and why it did not (`problems`), the settings and records before and now, every setting that changed (`settings_changed`), the comparison on the squares that were tried (`trial`), the change of every layer and flux over the whole grid (`change`), the largest error of the daily water balance, the numbers of squares that were solved, that lack soil or forcing, and that the solver refused, and the checksums of all files |

New files receive their names after 4 checks:

- the settings of the files give back the released values in every part of the grid;
- every square and every day with a solution in the released files has one in the new files;
- the daily water balance of the new values closes within what their rounding can add up to, which is 0.1 mm for a profile of 1 m;
- each file, read again, holds what was written.

The report is written after these checks, and then both files receive their names. A run that fails or is stopped before that leaves no new file. The command replaces only files that it wrote itself, as the report beside them tells, and these stay until a new run has passed. It refuses a folder in which any other file has the name of a new one, so released files stay as they are.

The exit status is 0 for a run that passed, 1 when a check fails or an error stops the run, and 2 for a request that does not fit the files. The signals with which a terminal (Ctrl-C) or a batch system (SIGTERM) ends a program stop the workers and remove unfinished files first. `--skip-existing` leaves a finished run of the same request as it is, so a list of sites can be started again after an interruption.

## Time and memory

On a compute node with Linux, a site of 170 by 170 squares took 22 minutes and 4 GB of memory over 28 years with 1 worker, and 12 minutes and 3 GB over 12 years, while 6 other runs went on beside it. With 4 workers, the 28 years took 7 minutes. A laptop (Apple M3 Pro) needs about 8 minutes for 28 years with 1 worker, and about 4 minutes and 7.5 GB with 4, estimated from one quarter of such a grid. For many sites, 1 worker for each and several sites side by side take the least memory. Without `numba`, the interpreted solver takes over, which is about 100 times slower.

## From Python

```python
import pysweb

if __name__ == "__main__":
    report = pysweb.collection_rerun.rerun(
        soil_moisture="SWEB_<site>_soil_moisture.nc", water_fluxes="SWEB_<site>_water_fluxes.nc",
        forcing="SWEB_<site>_forcing.nc", soil_layers="SWEB_<site>_soil_layers.nc",
        output_dir="outputs/rerun", workers=4)
    print(report["passed"], report["problems"])
```

Worker processes start afresh and read the script again, which is why the call stands under `if __name__ == "__main__":`. `pysweb.io.collection.RunFiles` opens the 4 files on their own and gives the settings, the days, the soil and the stored numbers of any part of the grid.
