"""
Script: tutorial_data.py
Objective: Write the synthetic inputs of the tutorials: one year of daily rain and evapotranspiration over a small grid, and a five-layer soil.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: A folder, the period and a seed for the rain events.
Outputs: rain.nc and et.nc in the folder; the soil as a dictionary of layers, and writers for a NetCDF, a GeoTIFF folder and a profile table (CSV).
Usage: from tutorial_data import write_forcing, write_soil_netcdf  (imported by the tutorial scripts)
Dependencies: numpy, pandas, rasterio, rioxarray, xarray
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

# A grid of 2 x 2 squares of 0.01 degrees. The values are synthetic; the
# coordinates only give the files a place on Earth.
EXTENT = [149.80, -30.28, 149.82, -30.26]
RESOLUTION = 0.01
LATITUDES = np.array([-30.265, -30.275])
LONGITUDES = np.array([149.805, 149.815])

# Seed of the rain events of the example year.
SEED = 329

# The five layers of SWEB end at 5, 15, 30, 60 and 100 cm.
LAYER_BOTTOMS_MM = [50.0, 150.0, 300.0, 600.0, 1000.0]

# Hydraulic properties of a loam that grows denser with depth (synthetic).
LOAM = {
    "porosity": [0.46, 0.45, 0.44, 0.43, 0.42],
    "wilting_point": [0.13, 0.14, 0.15, 0.16, 0.17],
    "available_water_capacity": [0.17, 0.17, 0.16, 0.15, 0.14],
    "b_coefficient": [5.0, 5.5, 6.0, 6.5, 7.0],
    "conductivity_sat": [250.0, 200.0, 150.0, 100.0, 60.0],
}

# A sandy loam, for the comparison of two soils.
SANDY_LOAM = {
    "porosity": [0.44, 0.43, 0.42, 0.41, 0.40],
    "wilting_point": [0.07, 0.07, 0.08, 0.08, 0.09],
    "available_water_capacity": [0.11, 0.11, 0.10, 0.10, 0.09],
    "b_coefficient": [3.5, 3.5, 4.0, 4.0, 4.5],
    "conductivity_sat": [900.0, 800.0, 700.0, 600.0, 500.0],
}

UNITS = {
    "porosity": "m3 m-3",
    "wilting_point": "m3 m-3",
    "available_water_capacity": "m3 m-3",
    "b_coefficient": "dimensionless",
    "conductivity_sat": "mm day-1",
}


def daily_series(start: str, end: str, seed: int = SEED) -> pd.DataFrame:
    """Daily rain, requested evapotranspiration and requested transpiration in mm per day.

    The series imitate a winter crop in a climate with summer rain: the
    evaporative demand peaks in January, the crop is green from July to
    November, and rain falls in events of a few days, more often in summer.
    """
    days = pd.date_range(start, end, freq="D")
    day_of_year = days.dayofyear.to_numpy()
    # RandomState keeps its stream in every version of NumPy, so the example
    # and the numbers on the tutorial pages stay the same.
    rng = np.random.RandomState(seed)

    # Rain: an event starts on about one day in ten, more often in summer, and
    # lasts 1 to 3 days.
    rain = np.zeros(days.size)
    wetter = 1.0 + 0.4 * np.cos(2 * np.pi * (day_of_year - 30) / 365.25)
    day = 0
    while day < days.size:
        if rng.random_sample() < 0.10 * wetter[day]:
            length = int(rng.randint(1, 4))
            wet = min(length, days.size - day)
            rain[day:day + wet] = rng.gamma(shape=1.5, scale=6.0, size=wet)
            day += length + 1
        else:
            day += 1

    # Reference evapotranspiration of the Southern Hemisphere: high in January.
    reference_et = 5.0 + 3.5 * np.cos(2 * np.pi * (day_of_year - 15) / 365.25)
    # Green cover of a winter crop, between 0 (fallow) and 1 (full cover in early September).
    cover = np.exp(-0.5 * ((day_of_year - 250) / 45.0) ** 2)
    # Requested ET is the product of an ET fraction and the reference ET, as in the ET module.
    et = (0.20 + 0.75 * cover) * reference_et
    # Share of transpiration in ET, as the ET module derives it from NDVI.
    transpiration = (0.15 + 0.70 * cover) * et
    return pd.DataFrame(
        {"precipitation": rain, "ET": et, "E_t": transpiration}, index=days.rename("time")
    ).round(3)


def _grid(values: np.ndarray, days: pd.DatetimeIndex, name: str) -> xr.DataArray:
    data = np.broadcast_to(values[:, None, None], (days.size, LATITUDES.size, LONGITUDES.size)).copy()
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": days, "lat": LATITUDES, "lon": LONGITUDES},
        name=name,
        attrs={"units": "mm day-1"},
    ).rio.write_crs("EPSG:4326")


def write_forcing(folder: Path, start: str, end: str, seed: int = SEED) -> pd.DataFrame:
    """Write rain.nc (precipitation) and et.nc (ET and E_t), and return the daily series."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    series = daily_series(start, end, seed)
    days = pd.DatetimeIndex(series.index)
    _grid(series["precipitation"].to_numpy(), days, "precipitation").to_dataset().to_netcdf(folder / "rain.nc")
    xr.Dataset(
        {name: _grid(series[name].to_numpy(), days, name) for name in ("ET", "E_t")}
    ).to_netcdf(folder / "et.nc")
    return series


def write_soil_netcdf(path: Path, soil: dict = LOAM, east: dict | None = None) -> Path:
    """Soil as one NetCDF: five variables with units, a layer dimension and the layer bottoms.

    With `east`, the eastern half of the grid takes that soil and the western half
    keeps `soil`: a field with 2 soils, for the tutorial on points.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.arange(1, len(LAYER_BOTTOMS_MM) + 1)
    variables = {}
    for name, values in soil.items():
        data = np.broadcast_to(
            np.asarray(values, dtype=float)[:, None, None],
            (layers.size, LATITUDES.size, LONGITUDES.size),
        ).copy()
        if east is not None:
            data[:, :, LONGITUDES > LONGITUDES.mean()] = np.asarray(east[name], dtype=float)[:, None, None]
        variables[name] = xr.DataArray(
            data,
            dims=("layer", "lat", "lon"),
            coords={"layer": layers, "lat": LATITUDES, "lon": LONGITUDES},
            attrs={"units": UNITS[name], "layer_bottoms_mm": LAYER_BOTTOMS_MM},
        ).rio.write_crs("EPSG:4326")
    xr.Dataset(variables).to_netcdf(path)
    return path


def write_soil_geotiffs(folder: Path, soil: dict = LOAM) -> Path:
    """Soil as a folder of GeoTIFFs: one file per property, one band per layer, top layer first."""
    import rasterio
    from rasterio.transform import from_origin

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    transform = from_origin(EXTENT[0], EXTENT[3], RESOLUTION, RESOLUTION)
    for name, values in soil.items():
        data = np.broadcast_to(
            np.asarray(values, dtype="float32")[:, None, None],
            (len(values), LATITUDES.size, LONGITUDES.size),
        ).copy()
        with rasterio.open(
            folder / f"soil_{name}.tif",
            "w",
            driver="GTiff",
            height=LATITUDES.size,
            width=LONGITUDES.size,
            count=len(values),
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dataset:
            dataset.write(data)
    return folder


def write_soil_profile(path: Path, soil: dict = LOAM) -> Path:
    """Soil as a profile table (CSV): one row per layer, applied to every column of the grid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"layer_bottom_mm": LAYER_BOTTOMS_MM, **soil})
    table.to_csv(path, index=False)
    return path


def run_case(
    folder: Path,
    name: str,
    start: str,
    end: str,
    *,
    soil: dict,
    effective_rainfall: str = "smith1992",
    workers: int = 1,
) -> Path:
    """Prepare the inputs and run the model: the 2 calls that tutorial 1 explains.

    `folder/inputs` holds rain.nc and et.nc. `soil` holds the soil options of the
    preparation: `soil_file`, or `soil_input_dir` with `soil_layer_bottoms_mm`.
    The prepared inputs go to `folder/<name>_prepared` and the output to
    `folder/<name>_results`. The path of the output file is returned.
    """
    import pysweb

    folder = Path(folder)
    prepared, results = folder / f"{name}_prepared", folder / f"{name}_results"
    tag = f"{start.replace('-', '')}_{end.replace('-', '')}"
    pysweb.swb.preprocess(
        start_date=start,
        end_date=end,
        extent=EXTENT,
        sm_res=RESOLUTION,
        rain_file=str(folder / "inputs" / "rain.nc"),
        rain_var="precipitation",
        effective_rainfall=effective_rainfall,
        et_file=str(folder / "inputs" / "et.nc"),
        et_var="ET",
        transpiration_var="E_t",
        soil_source="custom",
        skip_reference_ssm=True,
        output_dir=str(prepared),
        workers=workers,
        **soil,
    )
    output = pysweb.swb.run(
        precip=str(prepared / f"rain_daily_{tag}.nc"),
        effective_precip=str(prepared / f"effective_precip_daily_{tag}.nc"),
        et=str(prepared / f"et_daily_{tag}.nc"),
        transpiration=str(prepared / f"transpiration_daily_{tag}.nc"),
        soil_dir=str(prepared),
        output_dir=str(results),
        start_date=start,
        end_date=end,
        workers=workers,
    )
    return Path(output)


def period(quick: bool) -> tuple[str, str]:
    """The year of the tutorials, or its first 2 months for the tests."""
    return ("2024-01-01", "2024-02-29") if quick else ("2024-01-01", "2024-12-31")
