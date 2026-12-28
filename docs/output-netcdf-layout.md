# SWB output storage

Time-dependent gridded SWB output variables use compressed NetCDF chunks of at most 32 days × 64 latitude cells × 64 longitude cells. Chunk lengths are capped by the actual output dimensions, including resampled grids. Final-state variables remain spatial fields.

This storage layout limits repeated decompression during daily/monthly quality checks, point extraction and maps on long records. It changes file layout and binary file hashes, while retaining the existing output precision, variables, dates and numerical results. It does not change the solver or remove the runner’s in-memory output arrays; simulation allocations must still cover those arrays.

## Configured native workflow

Two final products share exactly the same `x`/`y` values, UTM CRS and 30 m affine transform:

| Product | Main variables | Included auxiliaries |
|---|---|---|
| `products/SSEBop_ET.nc` | `ET`, `E_s`, `E_t`, `etf_interp`, `ndvi_interp`, `f_t` on `time,y,x` | Daily reference ET, tmax/tmin, solar radiation, vapour pressure; elevation; development dT climatology; scene-time LST, cold temperature, dT, observed NDVI/ETf, reflectance, QA and validity; optional water mask |
| `products/SWEB_RZSM.nc` | `rzsm_default` and `rzsm_calibrated` on `time,layer,y,x`, in m³ m⁻³ | Raw/effective precipitation, ET/transpiration/soil-evaporation forcing, NDVI, all five hydraulic fields, layer bottoms, scenario-specific profile storage, daily budgets, valid-forcing flags and final states |

Scene retrieval auxiliaries use `scene_time`; dT climatology uses `dayofyear`. These temporal dimensions differ from the daily model time axis without changing the spatial grid. Scenario-specific variables receive `_default`/`_calibrated` suffixes. Calibration-disabled runs have no calibrated variable, unless a site calibration record (`model.site_calibration_file`) defines the calibrated scenario. Four scalar parameters for each scenario and the configuration are stored as attributes; a scenario with a site record also carries `porosity_factor`, `extraction_threshold_factor`, `diffusivity_scale`, `site_calibration_id`, `site_calibration_site` and `physical_upper_bound` with its scenario suffix, and the variable `diffusivity_length_calibrated` (mm) when the length comes from the retention curve; a run on the wilting-point base, and a scenario with a site record on either base, carries `extraction_threshold`; manifests retain input identity and software provenance.

Intermediate single-scenario SWB files retain the component API's `rzsm_layer_*` variables under `products/intermediate/`. They support diagnosis and are not additional consolidated final products. Native calibration inputs remain separate under `calibration_inputs/`; they intentionally have a different spatial grid. See [the full native-grid contract](native-grids.md).

Final grid checks compare the declared affine metadata and coordinate arrays exactly.
Auxiliaries must have exactly equal pixel centres and CRS before copying. Affine
differences confined to floating-point coordinate roundoff are recorded and
normalised to the output grid mapping, without resampling or changing values.
Larger affine differences, shifted coordinates and different CRS are rejected.
The NetCDF attribute `auxiliary_grid_metadata_json` and its provenance manifest
retain the source and output transforms and any adjustment. Newly prepared soil
files preserve the selected template affine directly.

## Tables at a point

`pysweb point` writes the daily variables of a product file at one place as a CSV table, and a run at a point (`run.point`) writes `products/point_series.csv` from `SWEB_RZSM.nc` itself.

| Part | Content |
|---|---|
| Rows | One per day of the file, in the order of time; the first column is `date`. A file that holds a day twice, days out of order or a time that is not stored as dates is refused |
| Columns | Every variable of numbers that changes from day to day, under its name in the file. A variable with layers gives one column per layer, named by the label of the layer: `rzsm_default_layer_1` to `rzsm_default_layer_5`. Two variables that would give one column are refused |
| Values | Those of the square of the grid that holds the place, in the precision of the file; nothing is interpolated or averaged |
| `<table>.manifest.json` | The place, the square (row, column, centre, size, coordinate system, distance of the place from the centre), the unit of every column, the values that do not change in time (`fixed_values`: soil properties, layer bottoms, elevation), the values on another time axis with their dates (`values_on_other_times`: the fields of each Landsat scene in `SSEBop_ET.nc`), the names of the variables that the table leaves out (`variables_left_out`: text, dates and variables with 2 further dimensions), and the source file with its checksum |

The grid of the file has to be regular. Its centres may lie up to a hundredth of a square beside their places, which covers coordinates that were rounded when they were stored, as the preprocessing rounds degrees to 6 decimals. In a table of points (`--points`), a name is taken as it is written and becomes the name of a file, so names have to differ apart from the case of their letters and may hold no path. The output may not be the source file.

## Streaming large records

Streamed daily and scene-dependent arrays use temporal chunks of at most
32 entries and spatial chunks of at most 64 pixels. This matches the bounded
copy operations used for final crops, scenario combination and initialization
trimming. Seasonal controls additionally align their y chunks with the row
blocks used to construct the control.

Older source files with large temporal chunks remain readable. Streaming copies
temporarily increase the current variable's read cache to retain chunk slabs,
capped at 512 MiB per variable, then restore its original cache settings.
Daily preprocessing uses the same bounded cache on the NetCDF handle read by
xarray, while retaining xarray's CF decoding and the existing daily reprojection.
Only the selected component's cache changes; global NetCDF defaults stay intact.
These storage choices preserve values, masks, coordinates, units and scientific
provenance; they do not change model or forcing parameters.
