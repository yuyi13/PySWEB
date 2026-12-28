# Tutorial 3: Use your own rain and ET

A run for a real place takes its rain from ERA5-Land or GSMaP and its ET from the ET module of SWEB. The soil water balance also runs on rain and ET from any other source, for example a rain gauge on the farm or another ET product. This tutorial describes the 2 files, shows the rule on calendar months, and compares the 2 ways in which rain can enter the soil.

```bash
python tutorials/03_use_your_own_rain_and_et.py
```

## Step 1: The files

| File | Variables | Unit | Named with |
|---|---|---|---|
| Rain (NetCDF) | Daily rain | mm per day | `rain_file`, `rain_var` |
| ET (NetCDF) | The requested ET, and the part of it that is transpiration | mm per day | `et_file`, `et_var`, `transpiration_var` |

- Both files hold one value per day on a grid with a coordinate system. Preparation puts them on the model grid.
- The requested ET is the ET that the surface would release with enough water. The model takes the transpiration from the root zone and the remainder, the soil evaporation, from the top layer. A file that holds soil evaporation in place of the total ET is named with `soil_evaporation_var`.
- A day without rain or ET holds the soil moisture of the day before and leaves the fluxes of that day empty. The output marks such days in `valid_forcing_fraction`.

The script prints what the 2 synthetic files hold:

```text
rain.nc: {'precipitation': 'mm day-1'}, 366 days, grid 2 x 2
et.nc: {'ET': 'mm day-1', 'E_t': 'mm day-1'}, 366 days, grid 2 x 2
```

## Step 2: Whole calendar months of rain

The rain file has to cover every day of each calendar month that the run touches, because the reduction of Step 3 is calculated from monthly totals. A run from 10 January needs rain from 1 January. The script shows the refusal of a file that starts on 10 January:

```text
Refused, as expected: Precipitation data missing requested days: 2024-01-01, 2024-01-02, 2024-01-0 ...
```

## Step 3: How much rain enters the soil

SWEB moves water vertically and has no surface runoff. The option `effective_rainfall` sets how much of the rain enters the column:

| Option | Rule |
|---|---|
| `smith1992` (default) | The monthly rain `P` is reduced to `P (125 − 0.2 P) / 125` up to 250 mm and to `125 + 0.1 P` above (Smith, 1992), and every day of the month keeps its share |
| `none` | All rain enters |

```python
import pysweb

pysweb.swb.preprocess(
    ..., rain_file="inputs/rain.nc", rain_var="precipitation", effective_rainfall="none",
)
```

On the command line the option is `--effective-rainfall none`. The script runs the year of [Tutorial 1](01_run_the_model.md) under both options:

<p align="center">
  <img src="../docs/assets/figures/tutorial03_use_your_own_rain_and_et.png" width="100%" alt="Cumulative rain entering the soil and the soil water of the column under the 2 rain options over the synthetic year">
</p>

| Option | Rain (mm) | Entering the soil (mm) | Realised ET (mm) | Unmet demand (mm) | Drainage (mm) |
|---|---|---|---|---|---|
| `smith1992` | 591.4 | 523.8 | 506.4 | 143.4 | 139.6 |
| `none` | 591.4 | 591.4 | 518.9 | 131.0 | 188.9 |

The monthly rule keeps 68 mm of the year's rain out of the column (a). Most of this water would have drained: with all rain entering, the drainage rises by 49 mm and the realised ET by 12 mm, and the column holds more water in the wet months (b). The numbers belong to this synthetic year. The 2 runs took 9 s on an Apple M3 Pro (28 December 2026).

## In a run for a real place

The configuration of a run ([Tutorial 5](05_plan_a_real_place.md)) downloads its rain and derives its ET from Landsat. [`docs/own-data.md`](../docs/own-data.md) lists the inputs of such a run that you can replace with your own files.
