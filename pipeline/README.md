# Pipeline

The pipeline makes the product of SWEB for a place: daily evapotranspiration (ET) and the soil moisture of 5 layers down to 1 m, on the 30 m grid of Landsat. Its inputs come from public archives through Google Earth Engine, and its calculations are those of the package `pysweb`. Two workflows share them.

| Workflow | What it makes | Data | Where it runs | Status |
|---|---|---|---|---|
| [`global/`](global/README.md) | The product for a square around any place, with an optional calibration to reference surface soil moisture | Landsat, ERA5-Land, NASADEM, WorldCover, OpenLandMap and, for the calibration, GSSM1km, all from Google Earth Engine | A computer with 32 GB of memory for a month; a larger machine for long records | Runnable with external data |
| [`stations/`](stations/README.md) | The product at a station of FLUXNET or ISMN, compared with the station record and delivered as a folder with checksums | The same archives, GSMaP rain as an option, and a table of the station observations | A workstation, or the NCI's Gadi through its adapter | Runnable with external data |

*Runnable with external data* means that the code is maintained and the workflow downloads its inputs itself, with an account that the user provides.

## A new place

```bash
cp pipeline/global/workflow.toml my_place.toml     # then set center, start, end and gee_project
pysweb workflow --config my_place.toml --dry-run   # check the plan; needs no account
earthengine authenticate                           # once per machine
pysweb workflow --config my_place.toml
```

[Tutorial 5](../tutorials/05_plan_a_real_place.md) explains the configuration and the dry run step by step, [Tutorial 6](../tutorials/06_time_series_at_a_point.md) the run at a point and the table of daily series at a station or a probe, and the [guide of the global workflow](global/README.md) gives the requirements and the settings.

## The stages side by side

Both workflows estimate ET from Landsat with the ET module (SSEBop with a cold reference from land cover) and pass it to the soil water balance. The station workflow splits the chain into more stages, so that each can be checked and restarted on its own, and adds the comparison with the station.

| Step | `global/`: `pysweb workflow` | `stations/`: `pysweb site` |
|---|---|---|
| Download the inputs | `prepare` | `acquire` |
| Estimate ET for every Landsat scene and fill the days between scenes | `ssebop` | `retrieve` |
| Put rain, ET and soil on the 30 m grid | `preprocess` | `preprocess` |
| Dry and wet references of the surface layer | A reference file, when one is given | `references` |
| Fit parameters | `calibrate`: 2 parameters of the area against reference surface soil moisture, when enabled | A site calibration record, when one is given |
| Run the soil water balance | `run` | `simulate` |
| Compare with observations | – | `evaluate`, `figures` |
| Deliver | The 2 product files in the folder of the run | `finalise`: a folder with products, evaluation, figures, inputs and provenance |

The workflows differ in 3 inputs:

- **Scenes.** The global workflow asks Earth Engine for the scenes of its period when it runs. The station workflow first freezes a list of scenes, so that a later run uses the same ones.
- **Weather and rain.** Both take the weather of the ET module from ERA5-Land. The global workflow takes its rain from GSMaP unless the configuration names the rain of ERA5-Land; the station workflow reads the precipitation file that its configuration names, which was GSMaP in the station collections.
- **Network.** The global workflow downloads in `prepare` and in `preprocess`, which fetches the soil and, for a calibration, the reference soil moisture. The station workflow downloads in `acquire` only.

## The method

[`docs/methods.md`](../docs/methods.md) describes the ET module and its limits, [`docs/swb-formulation.md`](../docs/swb-formulation.md) gives the equations of the soil water balance, and [`docs/data.md`](../docs/data.md) lists the inputs with their versions and units.
