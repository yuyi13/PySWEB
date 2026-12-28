# Tutorial 1: Run the model

This tutorial runs the soil water balance of SWEB for one synthetic year and reads its water budget. The inputs are daily rain, the evapotranspiration (ET) that the surface requests, and the hydraulic properties of 5 soil layers.

```bash
python tutorials/01_run_the_model.py
```

## Step 1: The inputs

The model takes 3 inputs, each as a file on a grid:

- **Rain** in mm per day.
- **Requested ET** in mm per day, with the share that is transpiration. In SWEB, the ET module derives both from Landsat images. Here they are synthetic.
- **Soil**: porosity, wilting point, available water capacity, the exponent `b` of the retention curve and the saturated conductivity of every layer. [Tutorial 2](02_use_your_own_soil.md) describes these files.

```python
import tutorial_data

tutorial_data.write_forcing("inputs", "2024-01-01", "2024-12-31")   # rain.nc and et.nc
tutorial_data.write_soil_netcdf("inputs/soil.nc")
```

## Step 2: Prepare

Preparation puts rain, ET and soil on one grid and one calendar, and it checks units, layers and dates. It writes one NetCDF per input and a manifest with the checksum of every file that it read.

```python
import pysweb

pysweb.swb.preprocess(
    start_date="2024-01-01",
    end_date="2024-12-31",
    extent=[149.80, -30.28, 149.82, -30.26],   # west, south, east, north
    sm_res=0.01,                               # grid spacing in degrees
    rain_file="inputs/rain.nc",
    rain_var="precipitation",
    et_file="inputs/et.nc",
    et_var="ET",
    transpiration_var="E_t",
    soil_source="custom",
    soil_file="inputs/soil.nc",
    skip_reference_ssm=True,                   # no calibration, so no reference soil moisture
    output_dir="prepared",
)
```

The same step on the command line:

```bash
pysweb swb-preprocess --date-range 2024-01-01 2024-12-31 \
  --extent 149.80 -30.28 149.82 -30.26 --sm-res 0.01 \
  --rain-file inputs/rain.nc --rain-var precipitation \
  --et-file inputs/et.nc --et-var ET --transpiration-var E_t \
  --soil-source custom --soil-file inputs/soil.nc \
  --skip-reference-ssm --output-dir prepared
```

## Step 3: Run

Every column of the grid starts at field capacity and takes one step per day. Rain enters the top layer, water moves between the layers, the bottom layer drains, and the requested ET is taken from the layers as far as their water allows.

```python
output = pysweb.swb.run(
    precip="prepared/rain_daily_20240101_20241231.nc",
    effective_precip="prepared/effective_precip_daily_20240101_20241231.nc",
    et="prepared/et_daily_20240101_20241231.nc",
    transpiration="prepared/transpiration_daily_20240101_20241231.nc",
    soil_dir="prepared",
    output_dir="results",
    start_date="2024-01-01",
    end_date="2024-12-31",
)
```

The same step on the command line:

```bash
pysweb swb-run --date-range 2024-01-01 2024-12-31 \
  --precip prepared/rain_daily_20240101_20241231.nc \
  --effective-precip prepared/effective_precip_daily_20240101_20241231.nc \
  --et prepared/et_daily_20240101_20241231.nc \
  --transpiration prepared/transpiration_daily_20240101_20241231.nc \
  --soil-dir prepared --output-dir results
```

`output` is the path of `results/SWEB_RZSM_2024-01-01_2024-12-31.nc`. A manifest beside it records the inputs, the settings and the code that made it.

## Result

<p align="center">
  <img src="../docs/assets/figures/tutorial01_run_the_model.png" width="100%" alt="Daily rain entering the soil, requested and realised ET with the unmet demand, and the soil moisture of the 5 layers in the synthetic year">
</p>

Rain keeps the column wet until late June (a), and the soil supplies almost all the ET that the surface requests (b). No rain falls in July and August. From mid-August the crop requests more, the upper layers dry (c), and the realised ET falls below the requested ET. The difference is the unmet demand. The script prints the budget of the year, as means over the grid:

| Term | Value (mm) |
|---|---|
| Rain | 591.4 |
| Rain entering the soil | 523.8 |
| Requested ET | 649.8 |
| Realised ET | 506.4 |
| Unmet demand | 143.4 |
| Drainage below 1 m | 139.6 |
| Overflow of a full column | 0.0 |
| Change of storage | −122.3 |

The rain that enters the soil equals the realised ET, the drainage, the overflow and the change of storage together. The largest daily residual of this balance is 4 × 10⁻¹⁴ mm. Less rain enters the soil than falls, because the default setting reduces the rain of wet months ([Tutorial 3](03_use_your_own_rain_and_et.md)). Evaporation and roots can dry the upper soil to half its wilting point, the air-dry limit of FAO-56: in full down to 15 cm, to three quarters of the wilting point between 15 and 30 cm, and to the wilting point below. A run on files takes this bound as it knows no place; a run for a real place sets it by the aridity of the place ([Tutorial 5](05_plan_a_real_place.md)). The run took 6 s on an Apple M3 Pro (28 December 2026).

## What the output holds

| Variable | Meaning | Unit |
|---|---|---|
| `rzsm_layer_1` to `rzsm_layer_5` | Soil moisture of each layer at the start of the day | m³ m⁻³ |
| `profile_sm` | Water in the whole column | mm |
| `precipitation`, `infiltration` | Rain, and the rain that enters the soil | mm per day |
| `requested_evaporation`, `requested_transpiration` | The 2 parts of the requested ET | mm per day |
| `actual_evaporation`, `actual_transpiration`, `actual_et` | The realised parts and their sum | mm per day |
| `unmet_evaporation`, `unmet_transpiration` | The requested ET that the soil could not supply | mm per day |
| `drainage`, `overflow` | Water that leaves the bottom layer, and water that a full column cannot hold | mm per day |
| `balance_residual` | Residual of the daily water balance | mm |
| `valid_forcing_fraction` | 1 on a day with complete inputs. A day without them holds the state and leaves the fluxes empty | – |

Set `state_timing="end"` in `pysweb.swb.run()` to store the soil moisture at the end of each day. [`docs/output-netcdf-layout.md`](../docs/output-netcdf-layout.md) describes the files of a run for a real place, which hold all layers in one variable.
