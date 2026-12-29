<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/recap/readme-banner-dark.svg">
    <img alt="PySWEB · Sydney Soil Water-Energy Balance model" src="docs/assets/recap/readme-banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/yuyi13"><img alt="RECAP: Model" src="docs/assets/recap/recap-model.svg"></a>
  <a href="https://github.com/yuyi13"><img alt="RECAP: Pipeline" src="docs/assets/recap/recap-pipeline.svg"></a>
  <a href="https://doi.org/10.48550/arXiv.2608.19930"><img alt="Conference paper: GRDC Grains Research Update 2026" src="https://img.shields.io/badge/conference-GRDC%202026-007945"></a>
  <a href="https://www.python.org/"><img alt="Python: 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-3776AB"></a>
  <a href="https://pypi.org/project/pysweb/"><img alt="Package: PyPI" src="https://img.shields.io/badge/package-PyPI-3775A9"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-yellow"></a>
</p>

# PySWEB · Sydney Soil Water-Energy Balance model

The Sydney Soil Water-Energy Balance model (SWEB) estimates daily evapotranspiration (ET) and the soil moisture of the root zone together, on the 30 m grid of Landsat. It takes the ET that thermal satellite images indicate as the demand on a soil column of 1 m, supplies this demand as far as the water in the soil allows, and reports the part that stays unmet. PySWEB is the Python package of the model, and this repository is its home.

The package holds the 2 modules of the model, the readers of its inputs, and a command line. The repository adds 6 tutorials that run on synthetic data, and a pipeline that makes the product for any place from public archives, over an area or at the point of a station or a probe. [Yu et al. (2026)](https://doi.org/10.48550/arXiv.2608.19930) use SWEB for soil water nowcasting across paddocks. A full description of the model is in preparation; the scores that the records of changes of this repository quote are checks made during development.

## Scientific background

Crop water status depends on ET and on the root-zone soil moisture that sustains it. Thermal satellites resolve ET at the scale of single fields, whereas the root zone lies below the reach of any satellite, and estimates of both at this scale are rare. SWEB joins a surface energy balance, which reads the satellite, with a soil water balance, which keeps account of the water below.

The model works in 2 modules:

1. **Surface energy balance.** For every usable Landsat scene, SSEBop (Senay et al., 2013) places the land surface temperature between a cold and a hot reference and reads the ET fraction from its position. The cold reference follows the forcing and normalising operation of Senay et al. (2023), which SWEB applies by land cover class. The ET fraction is filled for the days between scenes and multiplied by a reference ET from weather data (ASCE-EWRI, 2005). The product is the requested ET, and the greenness of the surface (NDVI) divides it into soil evaporation and plant transpiration.
2. **Soil water balance.** A column of 5 layers ends at 5, 15, 30, 60 and 100 cm. Each day, rain enters the top layer. By default, the monthly rule of Smith (1992) first reduces the rain by a share that grows with the total of the month, because the model has no surface runoff. Gravity and moisture gradients move water between the layers, with a conductivity and a diffusivity that follow the retention curve of Campbell (1974). Soil evaporation is taken from the top layer, and transpiration from all layers by the root distribution of Jackson et al. (1996). The water that a layer holds limits what it supplies, and the limit of the upper soil follows the aridity of the place (Zomer et al., 2022). In a dry place, up to an aridity index of 0.4, evaporation and roots can dry the soil to half its wilting point down to 15 cm, the air-dry limit of FAO-56 (Allen et al., 1998), and to three quarters of it between 15 and 30 cm. From an aridity index of 0.5 the limit is the wilting point, with a straight line between the 2 indices. Below 30 cm the limit is the wilting point everywhere. A run on files knows no place and takes half the wilting point, unless a record states the aridity index of the field. The bottom layer drains, and water beyond the pore space leaves as overflow. One implicit step per day solves all layers together and closes the water balance to rounding error.

<p align="center">
  <img src="docs/assets/figures/sweb-architecture.jpg" width="100%" alt="Architecture of SWEB: Landsat and weather data give the ET of the surface energy balance, which a soil water balance of 5 layers supplies as far as its water allows">
  <br><em>Architecture of SWEB. The surface energy balance requests ET, the soil water balance supplies it, and the difference is the unmet demand.</em>
</p>

The hydraulic properties of the layers come from maps of clay, sand and organic carbon through the equations of Saxton and Rawls (2006), or from your own soil data. The requested ET that the column cannot supply is the unmet demand: it points to water that the model does not see, such as irrigation or groundwater, or to a request that is too high.

A run for a real place draws on these public datasets, all through Google Earth Engine (Gorelick et al., 2017):

| Input | Dataset | Resolution |
|---|---|---|
| Land surface temperature and reflectance | Landsat 5, 7, 8 and 9, Collection 2 Level 2 (Wulder et al., 2022) | 30 m, every 8 to 16 days |
| Weather of the ET module | ERA5-Land (Muñoz-Sabater et al., 2021) | 9 km, daily |
| Rain | GSMaP, adjusted to gauges (Kubota et al., 2020); ERA5-Land beyond 60° of latitude and before 1998 | 0.1°, hourly |
| Elevation | NASADEM (NASA JPL, 2020) | 30 m |
| Land cover | ESA WorldCover of 2021 (Zanaga et al., 2022) | 10 m |
| Soil texture and organic carbon | OpenLandMap (Hengl, 2018a, 2018b; Hengl and Wheeler, 2018) | 250 m |
| Aridity index, for the dry bound of the upper soil | Global Aridity Index, version 3 (Zomer et al., 2022) | 30 arc seconds, mean of 1970 to 2000 |
| Reference surface soil moisture, for a calibration | GSSM1km (Han et al., 2023) | 1 km, daily |

[`docs/methods.md`](docs/methods.md) describes the ET module and its limits, and [`docs/swb-formulation.md`](docs/swb-formulation.md) gives the equations of the soil water balance.

## Repository map

| Path | What it holds | Status |
|---|---|---|
| [`pysweb/`](pysweb/) | The Python package: the ET module (`ssebop`), the soil water balance (`swb`), the readers of soil, weather and elevation, the 2 workflows, the plots and the `pysweb` command | Runnable |
| [`tutorials/`](tutorials/) | 6 tutorials on synthetic data, each as a page and a script | Runnable |
| [`pipeline/global/`](pipeline/global/) | The workflow for any place, over a square or at a point, with its configurations | Runnable with external data |
| [`pipeline/stations/`](pipeline/stations/) | The workflow at stations with observations, with a launcher and an adapter for the NCI's Gadi | Runnable with external data |
| [`tests/`](tests/) | Tests of the package, the command line, the tutorials and the layout | Runnable |
| [`docs/`](docs/) | Guides to the methods, the inputs and the outputs, and the records of changes and checks | Documentation |

*Runnable* means that the command completes with the files in this repository. *Runnable with external data* means that the code is maintained and downloads its inputs itself, with an account that the user provides.

## Quick start

Install the package from [PyPI](https://pypi.org/project/pysweb/) and run its demonstration:

```bash
python -m pip install "pysweb[plot]"
pysweb demo
```

Python 3.12 or later is required, on Linux or macOS; Windows has not been tested. The demonstration needs no account and downloads nothing: it writes synthetic rain, ET and soil for a small grid, prepares them, runs the soil water balance for 14 days and checks that the water balance closes. Its files go to `outputs/demo/`, and the same run in Python is `pysweb.demo.run_demo()`.

### A year of the model

The repository holds the tutorials and the pipeline. In a clone, the first tutorial runs a synthetic year and draws the figure below:

```bash
git clone https://github.com/yuyi13/PySWEB.git
cd PySWEB
python tutorials/01_run_the_model.py
```

`python -m pip install ".[plot]"` in the clone installs the package as it stands there, which can be newer than the version on PyPI.

The run needs 3 inputs on a grid: daily rain, the requested ET with its transpiration part, and the soil. In SWEB the requested ET comes from Landsat; in the tutorials it is synthetic, so that the soil water balance runs on its own:

```python
import pysweb

pysweb.swb.preprocess(      # put rain, ET and soil on one grid and one calendar
    start_date="2024-01-01", end_date="2024-12-31", output_dir="prepared",
    extent=[149.80, -30.28, 149.82, -30.26], sm_res=0.01,
    rain_file="inputs/rain.nc", rain_var="precipitation",
    et_file="inputs/et.nc", et_var="ET", transpiration_var="E_t",
    soil_source="custom", soil_file="inputs/soil.nc", skip_reference_ssm=True,
)
output = pysweb.swb.run(    # one step per day, from field capacity
    precip="prepared/rain_daily_20240101_20241231.nc",
    effective_precip="prepared/effective_precip_daily_20240101_20241231.nc",
    et="prepared/et_daily_20240101_20241231.nc",
    transpiration="prepared/transpiration_daily_20240101_20241231.nc",
    soil_dir="prepared", output_dir="results",
)
```

The commands `pysweb swb-preprocess` and `pysweb swb-run` do the same, and `pysweb --help` lists every command.

<p align="center">
  <img src="docs/assets/figures/tutorial01_run_the_model.png" width="100%" alt="A synthetic year: daily rain entering the soil, requested and realised ET with the unmet demand, and the soil moisture of the 5 layers">
  <br><em>A synthetic year. While rain keeps the soil wet, the column supplies the requested ET (b). In the dry months, the upper layers empty first (c), the realised ET falls below the request, and the difference is the unmet demand.</em>
</p>

### Your own data

SWEB reads global datasets by default, so that it runs anywhere. Where you know a field better, give the model your own data:

- **Soil** as a NetCDF, as a folder of GeoTIFFs, or as a table of one soil profile (CSV): `soil_source="custom"` ([Tutorial 2](tutorials/02_use_your_own_soil.md)).
- **Rain and ET** as daily NetCDF files, for example from a rain gauge on the farm ([Tutorial 3](tutorials/03_use_your_own_rain_and_et.md)).
- **Weather, land cover and reference soil moisture** of a run for a real place ([`docs/own-data.md`](docs/own-data.md)).

## Tutorials

Each tutorial is a page and a Python script. A script runs from the repository root, for example `python tutorials/01_run_the_model.py`, on synthetic data, without an account or a download. The tests run every script.

| Tutorial | What it teaches | Script |
|---|---|---|
| [1. Run the model](tutorials/01_run_the_model.md) | Prepare rain, ET and soil, run the soil water balance, and read the water budget | [`01_run_the_model.py`](tutorials/01_run_the_model.py) |
| [2. Use your own soil](tutorials/02_use_your_own_soil.md) | Give the model your soil as a NetCDF, as GeoTIFFs or as a profile table | [`02_use_your_own_soil.py`](tutorials/02_use_your_own_soil.py) |
| [3. Use your own rain and ET](tutorials/03_use_your_own_rain_and_et.md) | Give the model your daily rain and ET, and choose how much rain enters the soil | [`03_use_your_own_rain_and_et.py`](tutorials/03_use_your_own_rain_and_et.py) |
| [4. Plot the results](tutorials/04_plot_the_results.md) | Draw a run with `pysweb heatmap` and `pysweb time-series` | [`04_plot_the_results.py`](tutorials/04_plot_the_results.py) |
| [5. Plan a real place](tutorials/05_plan_a_real_place.md) | Write the configuration of a run for a place on Earth and check it with a dry run | [`05_plan_a_real_place.py`](tutorials/05_plan_a_real_place.py) |
| [6. Time series at a point](tutorials/06_time_series_at_a_point.md) | Write the daily series of a run at a station or a probe as a table, and plan a run at a point | [`06_time_series_at_a_point.py`](tutorials/06_time_series_at_a_point.py) |

[`tutorials/README.md`](tutorials/README.md) describes the synthetic example and maps every task to its command and its function.

## Guides

The tutorials teach a task step by step. These guides explain how the parts work and are read when a question arises:

- **The model:** [the ET module and its limits](docs/methods.md), [the equations of the soil water balance](docs/swb-formulation.md), and [the inputs with their versions and units](docs/data.md)
- **Your own data:** [what you can replace](docs/own-data.md) and [the rules of every soil source](docs/soil-inputs.md)
- **Running:** [commands and configuration](docs/workflows.md), [the grids of a run](docs/native-grids.md), [the tables of the station workflow](docs/configured-protocols.md), [repeated spin-up years](docs/multiyear-spinup.md), [a faster calibration](docs/calibration-runtime.md) and [a released run computed again from its files](docs/collection-rerun.md)
- **Quality of the inputs:** [Landsat screening and the conversion between missions](docs/landsat-quality.md), [the scan gaps of Landsat 7](docs/landsat-gapfill.md) and [rain](docs/meteorology-quality.md)
- **Outputs:** [the variables of the product files](docs/output-netcdf-layout.md), [reading long records](docs/netcdf-time-reindex.md) and [the figures](docs/heatmaps.md)
- **Records:** [what changed between versions and how to carry a run forward](docs/migration.md), [the checks behind each change](docs/validation.md), the [changelog](CHANGELOG.md) and [contributing](CONTRIBUTING.md)

## Run the pipeline

The pipeline makes the product for a real place: `SSEBop_ET.nc` with the daily ET and `SWEB_RZSM.nc` with the soil moisture of the 5 layers and the daily water budget, on one 30 m grid. It has 2 workflows.

| Workflow | What it makes | Data | Where it runs |
|---|---|---|---|
| [`pipeline/global/`](pipeline/global/README.md) | The product for a square around any place, or the daily series at a point | The datasets of the table above, from Google Earth Engine | A computer with 32 GB of memory for a month; a larger machine for long records |
| [`pipeline/stations/`](pipeline/stations/README.md) | The product at a station of FLUXNET or ISMN, compared with the station record and delivered with checksums | The same datasets and a table of the station observations | A workstation, or the NCI's Gadi through its adapter |

A new place takes one configuration file and a Google Earth Engine account:

```bash
cp pipeline/global/workflow.toml my_place.toml     # then set center, start, end and gee_project
pysweb workflow --config my_place.toml --dry-run   # check the plan; needs no account
earthengine authenticate                           # once per machine
pysweb workflow --config my_place.toml
```

| Stage | `pysweb workflow` | `pysweb site` |
|---|---|---|
| 1. Download the inputs | `prepare` | `acquire` |
| 2. Estimate ET for every Landsat scene and fill the days between scenes | `ssebop` | `retrieve` |
| 3. Put rain, ET and soil on the 30 m grid | `preprocess` | `preprocess` |
| 4. Set the references and fit parameters, where asked | `calibrate` | `references` |
| 5. Run the soil water balance | `run` | `simulate` |
| 6. Compare with observations and deliver | – | `evaluate`, `figures`, `finalise` |

A station or a probe needs no map. With `point = [longitude, latitude]` in place of the centre, the run covers the one 30 m square that holds the point and writes its daily series as a table (`pipeline/global/point.toml`), and `pysweb point` writes such a table at any place inside the product files of a run over an area ([Tutorial 6](tutorials/06_time_series_at_a_point.md)). At a point, all rain enters the soil, where a run over an area reduces the monthly rain; the [guide](pipeline/global/README.md#rain-and-dry-bound) lists these settings and the choices for the dry bound.

Clouds remove many Landsat scenes, so a run needs a rule for the days between usable scenes. With the default rule of the global workflow, a month at the Narrabri University Farm held ET on 2 days only. [`pipeline/global/README.md`](pipeline/global/README.md#days-between-scenes) explains the rules and states what has been tested with real data; [`pipeline/README.md`](pipeline/README.md) compares the 2 workflows.

## Data and archives

| Item | Where | Licence | Status |
|---|---|---|---|
| Synthetic examples | Written by `pysweb demo` and the tutorials | MIT, with the code | Made on your machine |
| Inputs of a run for a real place | Google Earth Engine, as listed in [`docs/data.md`](docs/data.md) | Those of their providers | Downloaded by the pipeline |

The repository holds no observation data and no output files of the model. It has no archive with a DOI yet; a version with a DOI will accompany the model description.

## Citation

Until the model description is published, please cite the conference paper below, and give the version or commit of this repository that you used:

> Yu, Y., Tilse, M. J., Filippi, P. and Bishop, T. F. A., 2026. SoilWaterNow: Soil water nowcasting for mapping plant available water (PAW) across paddocks for improved on-farm decision-making. *GRDC Grains Research Update 2026*, Goondiwindi, 3–4 March 2026, 149–157. https://doi.org/10.48550/arXiv.2608.19930

```bibtex
@inproceedings{Yu2026_GRDC,
  author    = {Yi Yu and Mikaela J. Tilse and Patrick Filippi and Thomas F. A. Bishop},
  title     = {SoilWaterNow: Soil water nowcasting for mapping plant available water (PAW)
               across paddocks for improved on-farm decision-making},
  booktitle = {GRDC Grains Research Update 2026},
  address   = {Goondiwindi, Australia},
  pages     = {149--157},
  year      = {2026},
  doi       = {10.48550/arXiv.2608.19930}
}
```

Please also cite the methods and the datasets that your run uses, as listed below. The metadata of the software are in [`CITATION.cff`](CITATION.cff).

## References

- ASCE-EWRI, 2005. *The ASCE standardized reference evapotranspiration equation*. American Society of Civil Engineers, Reston, VA. https://doi.org/10.1061/9780784408056
- Allen, R. G., Pereira, L. S., Raes, D. and Smith, M., 1998. *Crop evapotranspiration: Guidelines for computing crop water requirements*. FAO Irrigation and Drainage Paper 56. Food and Agriculture Organization of the United Nations, Rome.
- Campbell, G. S., 1974. A simple method for determining unsaturated conductivity from moisture retention data. *Soil Science*, *117*(6), 311–314. https://doi.org/10.1097/00010694-197406000-00001
- Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D. and Moore, R., 2017. Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, *202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
- Han, Q., Zeng, Y., Zhang, L., Wang, C., Prikaziuk, E., Niu, Z. and Su, B., 2023. Global long term daily 1 km surface soil moisture dataset with physics informed machine learning. *Scientific Data*, *10*(1), 101. https://doi.org/10.1038/s41597-023-02011-7
- Hengl, T., 2018a. Clay content in % (kg / kg) at 6 standard depths (0, 10, 30, 60, 100 and 200 cm) at 250 m resolution. *Zenodo*. https://doi.org/10.5281/zenodo.1476854
- Hengl, T., 2018b. Sand content in % (kg / kg) at 6 standard depths (0, 10, 30, 60, 100 and 200 cm) at 250 m resolution. *Zenodo*. https://doi.org/10.5281/zenodo.1476851
- Hengl, T. and Wheeler, I., 2018. Soil organic carbon content in x 5 g / kg at 6 standard depths (0, 10, 30, 60, 100 and 200 cm) at 250 m resolution. *Zenodo*. https://doi.org/10.5281/zenodo.1475457
- Jackson, R. B., Canadell, J., Ehleringer, J. R., Mooney, H. A., Sala, O. E. and Schulze, E. D., 1996. A global analysis of root distributions for terrestrial biomes. *Oecologia*, *108*(3), 389–411. https://doi.org/10.1007/BF00333714
- Kubota, T., Aonashi, K., Ushio, T., Shige, S., Takayabu, Y. N., Kachi, M., et al., 2020. Global Satellite Mapping of Precipitation (GSMaP) products in the GPM era. In: Levizzani, V., Kidd, C., Kirschbaum, D. B., Kummerow, C. D., Nakamura, K. and Turk, F. J. (eds), *Satellite Precipitation Measurement: Volume 1*. Springer, Cham, 355–373. https://doi.org/10.1007/978-3-030-24568-9_20
- Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., et al., 2021. ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data*, *13*(9), 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
- NASA JPL, 2020. NASADEM Merged DEM Global 1 arc second V001. *NASA EOSDIS Land Processes DAAC*. https://doi.org/10.5067/MEaSUREs/NASADEM/NASADEM_HGT.001
- Saxton, K. E. and Rawls, W. J., 2006. Soil water characteristic estimates by texture and organic matter for hydrologic solutions. *Soil Science Society of America Journal*, *70*(5), 1569–1578. https://doi.org/10.2136/sssaj2005.0117
- Senay, G. B., Bohms, S., Singh, R. K., Gowda, P. H., Velpuri, N. M., Alemu, H. and Verdin, J. P., 2013. Operational evapotranspiration mapping using remote sensing and weather datasets: A new parameterization for the SSEB approach. *Journal of the American Water Resources Association*, *49*(3), 577–591. https://doi.org/10.1111/jawr.12057
- Senay, G. B., Parrish, G. E. L., Schauer, M., Friedrichs, M., Khand, K., Boiko, O., et al., 2023. Improving the operational simplified surface energy balance evapotranspiration model using the forcing and normalizing operation. *Remote Sensing*, *15*(1), 260. https://doi.org/10.3390/rs15010260
- Smith, M., 1992. *CROPWAT: A computer program for irrigation planning and management*. FAO Irrigation and Drainage Paper 46. Food and Agriculture Organization of the United Nations, Rome.
- Wulder, M. A., Roy, D. P., Radeloff, V. C., Loveland, T. R., Anderson, M. C., Johnson, D. M., et al., 2022. Fifty years of Landsat science and impacts. *Remote Sensing of Environment*, *280*, 113195. https://doi.org/10.1016/j.rse.2022.113195
- Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., et al., 2022. ESA WorldCover 10 m 2021 v200. *Zenodo*. https://doi.org/10.5281/zenodo.7254221
- Zomer, R. J., Xu, J. and Trabucco, A., 2022. Version 3 of the Global Aridity Index and Potential Evapotranspiration Database. *Scientific Data*, *9*, 409. https://doi.org/10.1038/s41597-022-01493-1

## Licence

The code is released under the [MIT licence](LICENSE). The datasets that a run downloads keep the licences of their providers.
