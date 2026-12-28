# Use your own data

By default, SWEB takes every input from a global public dataset, so that it runs at any place. A field with its own measurements is often described better by them: a soil survey, a rain gauge, a weather station. This page lists the inputs that your own files can replace, in which form, and where to name them.

The readers of your files are part of the package, beside the readers of the public datasets: `pysweb.soil` for soil and `pysweb.met` for weather. One setting selects the source, and the model treats every source alike after it has been read and checked.

## What you can replace

| Input | Default | Your own files | Named with |
|---|---|---|---|
| Soil hydraulic properties | OpenLandMap clay, sand and organic carbon, converted with the equations of Saxton and Rawls (2006) | The 5 properties of every layer as a NetCDF, as a folder of GeoTIFFs, or as a profile table (CSV) | `soil.source = "custom"` with `soil.file` or `soil.input_dir` |
| Rain | GSMaP, or ERA5-Land where the configuration names it | Daily rain as a NetCDF | `rain_file` and `rain_var` of `pysweb swb-preprocess`; the entry `precipitation` of `forcing.retrieval.meteorology_files` in the station workflow |
| ET and transpiration | The ET module of SWEB, from Landsat | Daily ET with its transpiration part as a NetCDF, from any source | `et_file`, `et_var` and `transpiration_var` of `pysweb swb-preprocess` |
| Weather of the ET module | ERA5-Land | Daily maximum and minimum temperature, solar radiation, vapour pressure and reference ET as NetCDF files | `--tmax`, `--tmin`, `--rs`, `--ea` and `--reference-et` of `pysweb ssebop-run`; `forcing.retrieval.meteorology_files` in the station workflow |
| Land cover of the ET module | ESA WorldCover of 2021 | A raster with the class codes of WorldCover | `ssebop.landcover`, or `--landcover` of `pysweb ssebop-run` |
| Reference surface soil moisture of a calibration | GSSM1km on Earth Engine | Daily volumetric soil moisture as a NetCDF | `soil.reference_file` and `soil.reference_var` |
| Aridity index, for the dry bound of the upper soil | Global Aridity Index, version 3 | One number for the place: mean annual rain over reference evapotranspiration | `model.aridity_index`, or `--aridity-index` of `pysweb dry-bound` |

## Where each form is explained

- **Soil.** [Tutorial 2](../tutorials/02_use_your_own_soil.md) runs the 3 file forms, and [soil-inputs.md](soil-inputs.md) gives the rules of every soil source, among them the adapter `mlcons` for the texture maps of one local product. Soil of your own takes the default dry bound of the upper soil, the aridity rule, which follows the climate of the place and holds no soil; the bound from GSSM1km (`dry_bound = "gssm1km"`) belongs to the OpenLandMap soil ([guide](../pipeline/global/README.md#rain-and-dry-bound)).
- **Rain and ET.** [Tutorial 3](../tutorials/03_use_your_own_rain_and_et.md) describes the 2 files and the options for the rain that enters the soil.
- **Dry bound of a run on files.** `pysweb swb-run` knows no place, so it cannot read an aridity index: without a reference record, the upper soil dries to half its wilting point. `pysweb dry-bound --name my_field --aridity-index 0.62 --output-dir dry_bound` writes the record of the aridity rule for the index of your place, and `--reference-file dry_bound/reference.json` gives it to the run.
- **Weather, land cover and Landsat files of the ET module.** [workflows.md](workflows.md) and [landsat-quality.md](landsat-quality.md) describe the files that `pysweb ssebop-run` reads, and [configured-protocols.md](configured-protocols.md) the tables of the station workflow.
- **Reference soil moisture.** [soil-inputs.md](soil-inputs.md#reference-surface-moisture) states its units and calendar.

## Rules that every file follows

- **Units are stated or fixed.** A NetCDF has to state the unit of each variable. A GeoTIFF and a table follow the units that the guide of the input gives. The run stops on a unit that it does not expect.
- **A grid needs a coordinate system.** A file on another grid is put on the model grid, and a value outside its coverage stays empty.
- **Days are complete.** Daily files hold one value per day. Rain covers whole calendar months.
- **Every file is recorded.** The manifest of a preparation lists each file that was read with its checksum, so a result can be traced to its inputs.
- **Your data stay yours.** The repository holds no data of users, and Git ignores every `outputs/` folder.

## Not yet available

- The soil source `slga` (Soil and Landscape Grid of Australia) is reserved and stops with a message.
- Weather of your own cannot yet replace ERA5-Land in the download stage of the global workflow. Run the ET module on your files with `pysweb ssebop-run`, or use the station workflow, which reads named weather files.
