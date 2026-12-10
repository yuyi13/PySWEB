# Landsat quality and pilot reuse

Default Landsat preparation downloads Collection 2 `ST_B10`, `SR_B4`, `SR_B5`,
`QA_PIXEL` and `QA_RADSAT`. It applies the pixel mask before export and retains
QA for local verification. SSEBop requires QA by default and checks it again
before estimating NDVI and ET fraction.

`QA_PIXEL` bits 0–5 and 7 exclude fill, dilated cloud, high-confidence cirrus,
cloud, shadow, snow and water. `QA_RADSAT` must be zero. There is no extra
cloud-distance buffer, scene cloud-cover cutoff or medium-confidence rejection.
Raw thermal, red and NIR values must be positive. Reflectance uses
`DN * 0.0000275 - 0.2`, temperature uses `DN * 0.00341802 + 149`, and NDVI
must lie in [-1, 1]. The reusable `pysweb.ssebop.quality.landsat_c2_qa_mask`
can retain water for other diagnostics through `exclude_water=False`.
The [official Landsat catalogue](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2)
defines the bits and scales. Temporal filling remains separate from masking.

## Download and local-input contracts

- Use `daily_strategy: first` when retaining QA; bitfields cannot be median-composited.
  Multiple same-day scenes need an explicit scene or mosaic design.
- Set `postprocess.maskval_to_na: false`: zero means no saturation in QA_RADSAT.
  The reader preserves raw QA even in older GeoTIFFs declaring nodata=0;
  missing radiometric inputs still exclude those pixels.
- Missing requested bands and missing enabled mask bands fail explicitly.
- Independently masked files without QA require `landsat_qa = "pre_masked"`
  in TOML, the equivalent API argument or `--landsat-qa pre_masked`.
  This declares externally established QA; it does not perform or verify
  cloud masking. Outputs record the mode.
- Custom download templates must retain both QA bands, use `first`, and
  preserve QA zeros to satisfy default scene processing.

## Package use in pilots

Use `pysweb workflow` or its preparation/SSEBop/soil/SWB APIs when their input
contract matches the experiment. The AU-Ync pilot already uses package
ERA5-Land stacking/reference ET, OpenLandMap pedotransfer, SSEBop physics,
temporal reconstruction, preprocessing, calibration and the reference solver.
Exact WRS/scene selection, padded projected grids, development-only climatology,
held-out reconstruction boundaries and extra retrieval-quality filters remain
explicit study orchestration. The generic daily downloader does not yet
reproduce that complete exact-scene experiment.

Use shared QA and scale helpers in study adapters. Preserve code and input
identities when moving operations into the package. Replaying QA against
retained scenes verifies mask equivalence; it is not a new calibration or
an observed-accuracy claim.

The sensor argument to `landsat_c2_qa_mask` now supports `LT05`, `LE07`,
`LC08` (default) and `LC09`. `landsat_c2_l2_bands` returns the corresponding
thermal/red/NIR mapping. Landsat 5/7 uses ST_B6, SR_B3 and SR_B4; QA_PIXEL
bit 2 is unused. Requiring QA_RADSAT zero excludes Landsat 7 dropped pixels.
The scene API recognises ST_B6 as the older-sensor QA convention. These rules
retain missing SLC/thermal support. See the official [Landsat 5 catalogue](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LT05_C02_T1_L2)
and [Landsat 7 catalogue](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LE07_C02_T1_L2).

`pysweb.io.ee_export.download_geotiff` downloads one explicit image using
an explicit region/CRS and scale or affine grid, preserving supplied band
identities and raw QA zero. It returns grid, source and checksum metadata
and atomically replaces the target only after raster validation. It does not
select a daily composite, persist signed URLs or silently retry authentication.
Use bounded requests within Earth Engine's direct-download limits; callers
remain responsible for immutable scene selection, tiling, cached provenance
and inspecting cross-sensor support.


## Thermal screen for Landsat 5 and 7

A census of 130,974 scenes at 322 sites found that in 98% of sound scenes the
median surface temperature was within −15 to +18 K of the daily maximum air
temperature. Some scenes had clear quality flags yet reported 150 K or a
plateau near 357 K. Corrupt scene medians lay 138–151 K below or 62–68 K above
the air temperature. The screen identified 117 scenes outside the limits,
mostly Landsat 5 acquisitions from 2001 and 2002.

The following optional site configuration screens Landsat 5 and 7 retrieval
scenes and gap-fill inputs. All eight settings are required.

```toml
[landsat.thermal_screen]
median_below_K = 35.0
median_above_K = 40.0
pixel_below_K = 45.0
pixel_above_K = 50.0
pixel_minimum_K = 200.0
pixel_maximum_K = 370.0
maximum_failed_share = 0.05
minimum_pixels = 100
```

For each whole scene, the screen counts positive `ST_B6` pixels that pass
`QA_PIXEL` and `QA_RADSAT`, then scales their temperatures to kelvin. It
uses the daily maximum air temperature at the meteorology grid cell nearest
the site centre. With the settings above, the allowed pixel range is
200–370 K intersected with the range from 45 K below to 50 K above that
day’s air temperature. Both endpoints are included.

1. Retain a scene with fewer than 100 quality-passed pixels and record
   `too few pixels to judge`. Its pixel limits still apply.
2. Reject a scene whose median is more than 35 K below or 40 K above the
   daily maximum air temperature.
3. Reject a scene if more than 5% of its quality-passed pixels fall outside
   the allowed range. A missing daily air temperature leaves only the absolute
   limits for this test and skips the median comparison.

Rejected scenes leave both the retrieval selection and the gap-fill pool.
In retained scenes, out-of-range pixels stay missing through gap filling.
Retrieval applies the temperature limits again to the raw or gap-filled
temperature before estimating the cold boundary. The site writes each
decision and its input manifest to `thermal-screen.json` and lists rejected
scene IDs in `selected-scenes.json`. Landsat 8 and 9 retain their usual QA.

## Optional conversion to Landsat 8 OLI reflectance

Set `cross_sensor = "roy2016"` in `[landsat]` to convert scaled Landsat 7 ETM+
surface reflectance before calculating NDVI. Roy et al. derived the following
ordinary least squares functions from pre-Collection data over the conterminous
United States. [Roy et al. (2016), *Remote Sensing of Environment* 185, 57–70, doi:10.1016/j.rse.2015.12.024](https://doi.org/10.1016/j.rse.2015.12.024)

| Band | OLI-equivalent surface reflectance |
| --- | --- |
| Red | `0.0061 + 0.9047 × ETM+ red` |
| Near infrared | `0.0412 + 0.8462 × ETM+ near infrared` |

PySWEB applies the same functions to Landsat 5 TM. Landsat 8 and 9 retain
their native reflectance. For gap filling, the conversion applies to the
Landsat 7 target and to Landsat 5 and 7 donors before withholding and filling.
Retrieval uses the reflectances stored in the verified product and requires
its method to match the request. The default is no conversion (`"none"`).

The method is recorded only where a conversion acted. Gap-filled products,
scene auxiliary files and daily products carry the attribute `cross_sensor`
when it is `"roy2016"`; an absent attribute means unconverted reflectance, so
default products are unchanged. Scene products and cache entries of Landsat 8
and 9 do not depend on the key. An explicit `"none"` is the same request as an
absent key. The direct scene interface refuses a conversion for a file whose
bands do not carry Collection 2 names, because the sensor cannot be identified.

Residual after the conversion (11,692 pairs of a Landsat 7 scene with the
Landsat 8 or 9 scene eight days before or after, 210 sites of the SWEB global
collection, 2013 to 2019, original Landsat 7 pixels, every site weighted
equally, stations within one scene window sharing their pairs; Landsat 7 minus
partner by NDVI level of the pixels):

| NDVI level | No conversion | `"roy2016"` |
| --- | ---: | ---: |
| 0.1 to 0.2 | -0.032 | +0.019 |
| 0.2 to 0.3 | -0.037 | +0.008 |
| 0.3 to 0.4 | -0.040 | -0.007 |
| 0.4 to 0.5 | -0.043 | -0.022 |
| 0.5 to 0.6 | -0.045 | -0.036 |
| 0.6 to 0.7 | -0.042 | -0.044 |
| 0.7 to 0.8 | -0.034 | -0.047 |

The functions are used as published. At one sparse grassland site (FLUXNET
OzFlux AU-Lon) the ET fraction of Landsat 7 stays 0.05 below its partner scene
with the conversion (0.08 without it), because the cold boundary of dry
reference-class pixels is taken from pixels with an NDVI of at least 0.4.

Dark pixels. The near-infrared intercept (0.0412) exceeds the red intercept
(0.0061), so the conversion raises the NDVI of dark pixels and can change its
sign: red 0.020 with near infrared 0.008 moves from -0.43 to +0.33. The
negative-NDVI rule of the cold boundary, the NDVI range test and the sign guard
of the gap fill act on the converted values. Water flagged by the Landsat
quality band or by the WorldCover water class is removed before these steps.
In the same scene pairs a negative NDVI occurs at 0.022% of the Landsat 8 and 9
pixels; Landsat 7 shows 577,484 such pixels without the conversion and 116,030
with it among 2.0 billion comparisons, and fewer at 201 of the 205 sites that
show any. This behaviour is a stated limitation of the published
functions; a wall-to-wall application over water or flooded cropland would
need the sign test taken from the unconverted reflectance.

## Mixed sensors and reference ET

OpenET SSEBop supports Landsat 5, 7, 8 and 9 Collection 2 Level 2.
Its FANO coefficients are shared across sensors. PySWEB uses the same 0.125,
0.9 and 0.4 defaults, with a local multiscale cold-boundary implementation.
The local method has different land-cover conditioning, grid and smoothing
behaviour from the full OpenET workflow. Band support and kernel agreement
establish implementation checks; field validation remains necessary.
Use `lst_band="auto"` to select ST_B6/SR_B3/SR_B4 or ST_B10/SR_B4/SR_B5
from each raw C2 raster. Both thermal bands in one raster are ambiguous and rejected.
Positive DN and QA masks apply before retrieval; Landsat 7 scan gaps remain missing.

Native SSEBop ET fraction is **alfalfa referenced**. The workflow now requires
matching reference ET. ERA5-Land stacking writes both `et_short_crop` (grass)
and `et_tall_crop` (alfalfa). For example, pass
`reference_et=".../et_tall_crop_daily_START_END.nc"`,
`reference_et_var="et_tall_crop"`, `et_reference_type="alfalfa"` in the
Python API or YAML run configuration. Historical short-reference multiplication
requires `allow_legacy_reference_mismatch=True`; it warns and labels the ET
output. It is retained for reproducibility of earlier results.
The CLI exposes the same options as `--reference-et`, `--reference-et-var`,
`--et-reference-type` and `--allow-legacy-reference-mismatch`.
A grass conversion must use a justified ETr/ETo ratio; no fixed conversion is assumed.

Sources: [OpenET model](https://github.com/Open-ET/openet-ssebop/blob/main/openet/ssebop/model.py),
[OpenET image processing](https://github.com/Open-ET/openet-ssebop/blob/main/openet/ssebop/image.py).
