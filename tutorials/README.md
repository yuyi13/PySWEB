# Tutorials

Six short tutorials lead from a first run of the model to a run with your own soil and weather, to figures, to the plan of a run for a real place, and to the time series at a station or a probe. Each one is a page and a Python script that runs from the repository root. The scripts use synthetic inputs, need no account and download nothing, and the tests run every one of them, so the pages stay current.

| Tutorial | What it teaches | Script |
|---|---|---|
| [1. Run the model](01_run_the_model.md) | Prepare rain, ET and soil, run the soil water balance, and read the water budget | [`01_run_the_model.py`](01_run_the_model.py) |
| [2. Use your own soil](02_use_your_own_soil.md) | Give the model your soil as a NetCDF, as GeoTIFFs or as a profile table | [`02_use_your_own_soil.py`](02_use_your_own_soil.py) |
| [3. Use your own rain and ET](03_use_your_own_rain_and_et.md) | Give the model your daily rain and ET, and choose how much rain enters the soil | [`03_use_your_own_rain_and_et.py`](03_use_your_own_rain_and_et.py) |
| [4. Plot the results](04_plot_the_results.md) | Draw a run with `pysweb heatmap` and `pysweb time-series`, and export the plotted values | [`04_plot_the_results.py`](04_plot_the_results.py) |
| [5. Plan a real place](05_plan_a_real_place.md) | Write the configuration of a run for a place on Earth and check it with a dry run | [`05_plan_a_real_place.py`](05_plan_a_real_place.py) |
| [6. Time series at a point](06_time_series_at_a_point.md) | Write the daily series of a run at a station or a probe as a table, and plan a run at a point | [`06_time_series_at_a_point.py`](06_time_series_at_a_point.py) |

## Run a tutorial

Install the package as the [front page](../README.md#quick-start) describes, then run a script from the repository root:

```bash
python tutorials/01_run_the_model.py
```

Every script takes `--output-dir DIR` (default `tutorials/outputs/`, which Git ignores), `--workers N` (processes, default 1) and `--quick` (2 months in place of a year, which the tests use). The scripts draw the figures of these pages when `matplotlib` is installed (`python -m pip install ".[plot]"`). A year takes up to 15 seconds per tutorial on a laptop.

## The synthetic example

The tutorials share one example, written by [`tutorial_data.py`](tutorial_data.py). Its numbers are invented to show how the model behaves, and they describe no real place.

| Input | Content |
|---|---|
| Grid | 2 × 2 squares of 0.01° |
| Period | 1 January to 31 December 2024, daily |
| Rain | Events of 1 to 3 days, 591 mm in the year, with no rain in July and August |
| Requested ET | The demand of a winter crop, 650 mm in the year, highest in October |
| Transpiration | The share of the requested ET that passes through the crop, 281 mm in the year |
| Soil | A loam of 5 layers that end at 5, 15, 30, 60 and 100 cm; a sandy loam for the comparison in tutorial 2 and for the eastern half of the field in tutorial 6 |

In SWEB, the requested ET and its transpiration share come from the ET module, which reads Landsat images. The tutorials supply them as files, so that the soil water balance runs on its own. [Tutorial 5](05_plan_a_real_place.md) plans the whole chain for a real place.

## From task to command

| Task | Command | Python |
|---|---|---|
| Run the small offline demonstration | `pysweb demo` | `pysweb.demo.run_demo()` |
| Put rain, ET and soil on the model grid | `pysweb swb-preprocess` | `pysweb.swb.preprocess()` |
| Run the soil water balance | `pysweb swb-run` | `pysweb.swb.run()` |
| Fit the 2 domain parameters to reference surface soil moisture | `pysweb swb-calibrate` | `pysweb.swb.calibrate()` |
| Download Landsat, weather, elevation and land cover | `pysweb ssebop-prepare` | `pysweb.ssebop.prepare_inputs()` |
| Estimate daily ET from Landsat | `pysweb ssebop-run` | `pysweb.ssebop.run()` |
| Run the whole chain for one place | `pysweb workflow --config FILE` | `pysweb.workflow.run_config()` |
| Run the stages of one station | `pysweb site --plan FILE` | `pysweb.site_workflow.main()` |
| Plot soil moisture by depth with the water fluxes | `pysweb heatmap` | `pysweb.visualisation.plot_heatmap.plot_heatmap()` |
| Plot time series | `pysweb time-series` | `pysweb.visualisation.plot_time_series.main()` |
| Write the daily series at a point as a table | `pysweb point` | `pysweb.point_series.write_point_series()` |
| Compute a released run again from its files, or give it another dry bound | `pysweb collection-rerun` | `pysweb.collection_rerun.rerun()` |

Every command explains its options with `pysweb <command> --help`.
