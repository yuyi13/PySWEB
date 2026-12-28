# Soil inputs

## Custom hydraulic properties

Set `soil.source="custom"`. Provide exactly one of `soil.file` and `soil.input_dir`. CLI equivalents are `--soil-source custom`, `--soil-file` and `--soil-input-dir`. [Tutorial 2](../tutorials/02_use_your_own_soil.md) runs every form below.

| Variable | Filename in a folder | Required units |
|---|---|---|
| `porosity` | `soil_porosity.nc` or `.tif` | `m3 m-3` |
| `wilting_point` | `soil_wilting_point.nc` or `.tif` | `m3 m-3` |
| `available_water_capacity` | `soil_available_water_capacity.nc` or `.tif` | `m3 m-3` |
| `b_coefficient` | `soil_b_coefficient.nc` or `.tif` | `dimensionless` or `1` |
| `conductivity_sat` | `soil_conductivity_sat.nc` or `.tif` | `mm day-1` |

Three file forms hold these variables:

| Form | Setting | Layers | Units and coordinate system |
|---|---|---|---|
| One NetCDF with the 5 variables | `soil.file` | A `layer` dimension; the bottoms in `layer_bottoms_mm` metadata or in `soil.layer_bottoms_mm` | The attribute `units` of every variable and a CRS are required |
| A folder with one NetCDF or one GeoTIFF per variable | `soil.input_dir` | NetCDF as above. GeoTIFF: one band per layer, top layer first, and `soil.layer_bottoms_mm` is required | A GeoTIFF needs a CRS. Its values follow the units of the table; a unit that the file states itself has to agree, and a scale and an offset are applied |
| One profile table (CSV) | `soil.file` | One row per layer with the column `layer_bottom_mm` and the 5 variables as columns | The units of the table; the profile applies to every column of the grid and needs no coordinates |

A folder holds one file per variable: 2 files of one variable, such as a NetCDF and a GeoTIFF, are refused. The ending of a file name may be written in capitals (`.TIF`). A profile table is UTF-8 text with commas between the columns and points as decimal marks. It needs a finite number in every field of the 6 columns, further columns are ignored, and layer bottoms that are also given in `soil.layer_bottoms_mm` have to equal those of the table. The prepared soil files of a profile table state `soil_spatial_support = "one profile table applied to every column of the grid"` in the attributes of their variables. The manifest of the preparation lists the soil files that were read, each with its checksum, and no other file of the folder.

Each NetCDF variable requires a `layer` dimension, spatial coordinates and a CRS readable by rioxarray. Write CRS with `da.rio.write_crs(...)` before exporting. Use `layer_bottoms_mm` variable metadata or `soil.layer_bottoms_mm` in TOML (`--soil-layer-bottoms-mm` on the preprocess CLI). Depths are positive, strictly increasing cumulative bottoms in millimetres. All variables must share the same layers. The demonstration constructs a complete valid file in `pysweb.demo.prepare_demo`.

A NetCDF whose coordinates equal those of the model grid is retained as it is. A GeoTIFF that lies on the model grid is retained as well, whichever way its rows run and however far it reaches beyond the grid; its coordinates follow from a transform, so they may differ from those of the grid by a millionth of the spacing. Every other grid is resampled to the model grid, bilinearly by default and by the area average in the preparation for the calibration grid. With bilinear resampling, a missing value of the source also leaves the neighbouring columns of the grid without a value. A GeoTIFF is read for the area of the run only, with a margin of 3 of its squares, or of one square of the grid and 2 of its own where it is finer than the grid. A raster of a region or a country can therefore be given as it is, and so can the soil of one square as a raster of one row and one column. A raster that does not reach the model grid is refused. A NetCDF is read whole, so cut a large one to the area of the run first. Values must satisfy `0 <= wilting_point < porosity <= 1`, `0 <= available_water_capacity <= porosity-wilting_point`, `b > 0` and `Ksat >= 0`. Missing soil values exclude the affected profile from simulation. Inputs with missing units, CRS or depth information fail explicitly. Preserve source measurement metadata and document how point or horizon observations became spatial layers; reprojection alone does not solve this representativeness problem.

## MLConstraints adapter

Set `soil.source="mlcons"` and `soil.mlcons_dir` to a local directory containing:

```text
LegendModel_2.0.1_Clay_4layers.tif
LegendModel_2.0.1_Sand_4layers.tif
LegendModel_2.0.1_OC_4layers.tif
```

These are multiband rasters with one depth per band, shallow to deep. Default bottoms are 150, 300, 600 and 1000 mm; override them for your actual data. Clay, sand and organic carbon use percentage inputs. The adapter preserves the historical pedotransfer implementation and records that convention. Its organic-matter conversion is `OM = 1.72 * OC * 0.01` for the existing coefficients. This convention requires a separately benchmarked scientific review before it is changed.

If only `LegendModel_2.0.1_output.RDS` is present, the adapter can extract rasters using `Rscript` with both `raster` and `terra`. It writes extracted products under the output directory's `mlcons_rasters/` directory, preserving the source directory. R is needed only for this conversion; the Python package does not install R. Direct GeoTIFF inputs avoid that dependency.

The MLConstraints adapter produces the same `SoilOutputs` contract as OpenLandMap and custom hydraulic inputs. Precipitation, reference observations, calibration and simulation all use the canonical package workflows. On the command line, `pysweb swb-preprocess --soil-source mlcons --soil-mlcons-dir /path/to/data` selects it.

## Reference surface moisture

A local reference NetCDF uses `soil.reference_file` / `soil.reference_var` in a configured workflow, or `reference_file` / `reference_var` in preprocessing. Supply daily volumetric moisture in `m3 m-3` with a CRS and timestamps covering the calibration interval. Select a surface depth and state timing appropriate to the observation. Calibration fits a domain-mean objective and does not establish spatial or depth-specific predictive accuracy.

## OpenLandMap organic-matter convention

OpenLandMap v02 SOC is stored in units of 5 g/kg. Its Saxton–Rawls
pedotransfer input is **organic matter mass percent**, computed as
`OM = 1.72 * (raw_SOC * 5) / 10`; sand and clay remain fractions.
This convention reproduces the rounded sand, loam and clay-loam examples
at 2.5% OM in Table 3 of
[Saxton and Rawls (2006)](https://doi.org/10.2136/sssaj2005.0117).
The earlier `/1000` conversion supplied a fraction and understated the
organic-matter term by 100. Recreate OpenLandMap hydraulics and all dependent
calibrations/simulations after this correction; old results are not interchangeable.
Output attributes record the corrected conversion. The existing missing-SOC
fallback remains explicit in `openlandmap_missing_soc_g_per_kg`; studies must
record its spatial/depth extent and assess that assumption. The original
regressions excluded OM above 8%, so high-carbon soils need a separate
applicability assessment. Point predictions at 0/10/30/60/100 cm still represent
layers ending at 50/150/300/600/1000 mm; this mapping is an approximation.
