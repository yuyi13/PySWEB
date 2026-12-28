# Data scope and provenance

The repository redistributes generated synthetic demo inputs only. Full applications depend on external data and their licences.

| Input | Source / version | Use and limitations |
|---|---|---|
| Landsat | [Collection 2 Level 2](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2), LC08/LC09 | Surface temperature and reflectance; QA masking and scaling in `pysweb.ssebop.landsat` |
| Meteorology | [ECMWF/ERA5_LAND/DAILY_AGGR](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR) | Daily forcing and reference ET; package conversion to model units |
| Precipitation | [JAXA/GPM_L3/GSMaP/v8/operational](https://developers.google.com/earth-engine/datasets/catalog/JAXA_GPM_L3_GSMaP_v8_operational), band `hourlyPrecipRateGC` | Hourly rates adjusted to daily gauge analyses, 0.1 degree, 60°S to 60°N, from 1998; `pysweb.met.gsmap` takes the mean of the valid hourly rates of each UTC day times 24 and leaves a day with fewer than 20 valid hours missing |
| Elevation | [NASA/NASADEM_HGT/001](https://developers.google.com/earth-engine/datasets/catalog/NASA_NASADEM_HGT_001) | Elevation correction and meteorological calculations; coverage limits apply |
| Global soil | [OpenLandMap](https://openlandmap.org/), clay/sand/SOC `v02` | Predictor assets listed below; hydraulic estimates require pedotransfer assumptions |
| Aridity index | `projects/sat-io/open-datasets/global_ai/global_ai_yearly`: the Global Aridity Index and Potential Evapotranspiration Database, version 3 ([Zomer et al., 2022](https://doi.org/10.1038/s41597-022-01493-1); CC BY 4.0) | Read for the default dry bound of the upper soil: mean annual precipitation over reference evapotranspiration of 1970 to 2000, on squares of 30 arc seconds, stored as whole numbers of the index times 10,000; an image of the community catalogue on Earth Engine, kept by its contributors; no value over the sea |
| Reference SSM (GSSM1km) | `users/qianrswaterr/GlobalSSM1km0509` | Read for the calibration and for the dry bound from GSSM1km, both options; a user-hosted GEE asset; access, coverage and scientific provenance must be checked for the study |
| Local soil/reference | User-supplied NetCDF, GeoTIFF or MLConstraints RDS | Record measurement methods, dates, depths, CRS, units and reuse permissions |

OpenLandMap asset identifiers:

```text
OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02
OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02
OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02
```

ERA5-Land daily flow variables are provided as daily sums; state variables use daily aggregates. The provider documents occasional negative accumulated values from packing artifacts. PySWEB retains its existing precipitation conversion and non-negative handling. Review unusual events against the source data. Source spatial resolution and uncertainty must be reported separately from the chosen output grid.

Prepared precipitation includes full calendar months, even for a shorter requested run. Raw input files remain external; preprocessing and output manifests record checksums of local files and identifiers of remote assets. Remote asset identifiers alone cannot freeze an upstream asset that changes in place: retain the downloaded/prepared inputs with your study archive.

No DOI is asserted for the software or its default user-hosted reference asset. A future release should archive a versioned package, configuration, provenance manifests and legally redistributable validation fixtures under a permanent identifier.

Component outputs use `E_s` (soil evaporation), `E_t` (transpiration) and `f_t` (transpiration fraction). See the [notation migration and legacy-input policy](migration.md#component-notation-migration-11-october-2026).
