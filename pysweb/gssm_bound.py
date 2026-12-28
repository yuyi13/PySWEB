"""
Script: gssm_bound.py
Objective: Derive the dry bound of a run from GSSM1km, where the configuration asks for it (model.dry_bound = "gssm1km"): the dry reference factor from the whole record of GSSM1km and from the OpenLandMap soil, over the squares of GSSM1km that the area of the run touches, or over the one square that holds the point of a run at a point.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: The grid of the run, or the point (longitude, latitude) of a run at a point; an Earth Engine project, which serves GSSM1km and OpenLandMap.
Outputs: A folder with reference.json (the reference record that the run stage reads), derivation.json (the place, the squares and the result in short), the GSSM1km series and the soil predictors.
Usage: Called by the workflow (pysweb workflow) when the configuration names dry_bound = "gssm1km" under [model]; from Python, pysweb.gssm_bound.derive(directory, gee_project=..., name=..., point=[lon, lat]) or with grid=<grid of the run>
Dependencies: numpy, pandas, rasterio, rioxarray, xarray, earthengine-api; pysweb
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.warp import transform_bounds

from pysweb.io.grids import intersecting_cells, open_template, spatial
from pysweb.io.provenance import atomic_json, sha256
from pysweb.swb.references import FULL_CLIMATOLOGY

# Margin of the GSSM1km download around the area of a run (m) and around a point (degrees, a little more than
# one square of GSSM1km), and of the soil download around the squares of GSSM1km (degrees).
REFERENCE_MARGIN_M = 2500
POINT_MARGIN_DEGREES = 0.012
SOIL_MARGIN_DEGREES = 0.01
# Rule of the station collections for the squares of GSSM1km that enter the factor. A square needs values on
# 99% of the days and soil estimates on all of its area; where that leaves less than half of the area, a square
# with estimates on 90% of its area also enters; at least half of the area has to remain.
COVERAGE_POLICY = dict(minimum_valid_fraction=0.99, minimum_area_fraction=0.5,
                       exclude_cells_without_hydraulics=True, partial_hydraulic_area_tolerance=0.9)
# Organic matter above this share has no estimate in the pedotransfer functions (station collections: 8%).
MAXIMUM_ORGANIC_MATTER_PERCENT = 8.0
# Yearly requests to Earth Engine that run side by side, and how often one is asked again after a fault of the
# service or the connection, with a pause that grows by this many seconds each time.
DOWNLOADS = 4
ATTEMPTS = 4
RETRY_PAUSE_SECONDS = 20
WAY_OUT = ('Leave model.dry_bound out for the default bound, the aridity rule, or set it to "half-wilting-point" or '
           '"wilting-point"; a record of your own is named as model.reference_file.')


def _reference_series(directory, extent, gee_project, climatology=FULL_CLIMATOLOGY):
    """GSSM1km of the reference years around the place, downloaded once per request, one year per request."""
    from pysweb.swb.preprocess import GSSM_ASSET, _initialize_ee, _load_reference_ssm, write_dataarray

    first, last = (pd.Timestamp(day) for day in climatology)
    series = directory / f"reference_ssm_native_{first.year}_{last.year}.nc"
    receipt = directory / "request.json"
    request = dict(asset=GSSM_ASSET, start=str(first.date()), end=str(last.date()), extent=[float(v) for v in extent])
    if series.exists() and receipt.exists() and json.loads(receipt.read_text()) == request:
        return series
    _initialize_ee(gee_project)

    def year(number):
        days = pd.date_range(max(first, pd.Timestamp(f"{number}-01-01")), min(last, pd.Timestamp(f"{number}-12-31")))
        for attempt in range(ATTEMPTS):
            try:
                return _load_reference_ssm(extent=tuple(request["extent"]), dates=days, reference_ssm_asset=GSSM_ASSET,
                                           gee_project=gee_project)
            except ValueError:
                # The product holds no such year or place; asking again does not change that.
                raise
            except Exception:  # Earth Engine reports faults of the service and the connection as plain exceptions
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))

    with ThreadPoolExecutor(DOWNLOADS) as pool:
        parts = list(pool.map(year, range(first.year, last.year + 1)))
    for part in parts[1:]:
        if part.rio.crs != parts[0].rio.crs or any(not np.array_equal(part[k], parts[0][k]) for k in ("x", "y")):
            raise ValueError("The yearly downloads of GSSM1km do not share one grid")
    values = xr.concat(parts, dim="time").sortby("time")
    values.attrs.update(parts[0].attrs)
    write_dataarray(values, series)
    atomic_json(receipt, request)
    return series


def _native_hydraulics(directory, bounds, gee_project, maximum_organic_matter_percent):
    """Hydraulic properties on the squares of OpenLandMap, before any averaging, with the files they come from."""
    from pysweb.soil.openlandmap import (_load_openlandmap_predictors, current_predictor_caches,
                                         process_soil_properties_from_openlandmap)

    left, bottom, right, top = bounds
    margin, cache = SOIL_MARGIN_DEGREES, directory / "soil_native"
    asked = _load_openlandmap_predictors((left - margin, bottom - margin, right + margin, top + margin), gee_project,
                                         cache_dir=cache)
    predictors, files = {}, []
    for key in ("clay", "sand", "soc"):
        # The values are read from the cache file of this request, as the station workflow reads them. A folder
        # can hold the files of an earlier point, so the file is the one on the squares of this request.
        for _, path in current_predictor_caches(cache, key):
            with xr.open_dataset(path, decode_coords="all") as dataset:
                stored = dataset[key]
                if (dict(stored.sizes) == dict(asked[key].sizes) and np.array_equal(stored.x, asked[key].x)
                        and np.array_equal(stored.y, asked[key].y)):
                    predictors[key] = stored.load()
                    files.append(path)
                    break
        if key not in predictors:
            raise FileNotFoundError(f"No {key} of OpenLandMap for this request in {cache}")
    xr.align(*predictors.values(), join="exact")
    native = predictors["clay"]
    grid = SimpleNamespace(lat_dim="y", lon_dim="x", latitudes=native.y.values, longitudes=native.x.values)
    hydraulics = process_soil_properties_from_openlandmap(
        SimpleNamespace(dtype="float64", openlandmap_maximum_om_percent=float(maximum_organic_matter_percent)),
        grid, predictors, reproject_to_template=lambda da, *a, **k: da)
    for key in hydraulics:
        hydraulics[key] = hydraulics[key].rio.write_crs(native.rio.crs).rio.write_transform(native.rio.transform())
    hydraulics["field_capacity"] = hydraulics["wilting_point"] + hydraulics["available_water_capacity"]
    return hydraulics, native, files


def _squares(series, grid, point):
    """The squares of GSSM1km that enter: the one that holds the point, or those that the grid of the run touches."""
    template = open_template(series, "reference_ssm")
    if point is None:
        return intersecting_cells(template, [float(v) for v in grid.rio.bounds()], str(grid.rio.crs))
    x, y = np.asarray(template.x.values, dtype=float), np.asarray(template.y.values, dtype=float)
    step_x, step_y = (abs(float(value)) for value in template.rio.resolution())
    column, row = int(np.abs(x - point[0]).argmin()), int(np.abs(y - point[1]).argmin())
    if abs(x[column] - point[0]) > step_x / 2 or abs(y[row] - point[1]) > step_y / 2:
        raise ValueError("GSSM1km has no square at the point")
    mask = xr.zeros_like(template, dtype=bool)
    mask.values[row, column] = True
    return mask


def derive(directory, *, gee_project, name, point=None, grid=None, climatology=FULL_CLIMATOLOGY,
           maximum_organic_matter_percent=MAXIMUM_ORGANIC_MATTER_PERCENT):
    """Derive the dry reference factor of a run from GSSM1km and write it as a reference record.

    The steps are those of the station workflow (pysweb.site_sources and pysweb.site_workflow): the 1st
    percentile of GSSM1km in every square that enters, and the wilting point of the upper 50 mm from the
    OpenLandMap soil over the same squares. The factor is the ratio of the two area means, at most 1.

    Three things differ from a station run. The years are the whole record of GSSM1km, from 5 March 2000 to
    the end of 2020, where a station run takes 2011 to 2020. A run at a point (`point`) takes the one square
    of GSSM1km that holds the point; a run over an area (`grid`, the grid of the run) takes every square that
    its area touches. And no square is left out for incomplete ET or rain, because this run has no development
    period by which a station run judges that.
    """
    import pysweb.soil.openlandmap as openlandmap
    from pysweb.swb.formulation import load_reference
    from pysweb.swb.references import derive_reference
    from pysweb.workflow_native import buffered_extent

    if (point is None) == (grid is None):
        raise ValueError("Give the point of a run at a point, or the grid of a run over an area")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if point is not None:
        point = [float(value) for value in point]
        margin = POINT_MARGIN_DEGREES
        extent = [point[0] - margin, point[1] - margin, point[0] + margin, point[1] + margin]
        place = dict(point=point)
    else:
        bounds = transform_bounds(grid.rio.crs, "EPSG:4326", *grid.rio.bounds(), densify_pts=21)
        extent = buffered_extent(list(bounds), REFERENCE_MARGIN_M)
        place = dict(area_bounds=[float(v) for v in grid.rio.bounds()], area_crs=str(grid.rio.crs))
    try:
        series = _reference_series(directory, extent, gee_project, climatology)
        mask = _squares(series, grid, point)
        chosen = mask.where(mask, drop=True)
        with xr.open_dataset(series, decode_coords="all") as dataset:
            gssm = spatial(dataset.reference_ssm).sel(x=mask.x, y=mask.y).load()
        # The soil is asked for over the squares that enter, with their own half squares around the centres.
        step_x, step_y = (abs(float(value)) for value in mask.rio.resolution())
        soil_bounds = (float(chosen.x.min()) - step_x / 2, float(chosen.y.min()) - step_y / 2,
                       float(chosen.x.max()) + step_x / 2, float(chosen.y.max()) + step_y / 2)
        hydraulics, native, soil_files = _native_hydraulics(directory, soil_bounds, gee_project,
                                                            maximum_organic_matter_percent)
        inputs = [series, *soil_files]
        record = derive_reference(
            gssm, mask, {key: spatial(value.isel(layer=0, drop=True)) for key, value in hydraulics.items()},
            site=name, sources=[dict(path=str(path), sha256=sha256(path)) for path in inputs],
            hydraulic_provenance=dict(
                method="Native Saxton–Rawls before area averaging",
                maximum_organic_matter_percent=float(maximum_organic_matter_percent),
                soc_missing_g_per_kg=openlandmap.OPENLANDMAP_MISSING_SOC_G_PER_KG,
                source_module_sha256=sha256(Path(openlandmap.__file__)),
                predictor_crs=str(native.rio.crs), predictor_transform=list(native.rio.transform())[:6]),
            coverage_policy=dict(COVERAGE_POLICY), climatology=climatology)
    except ValueError as error:
        # GSSM1km or the soil does not support a factor here; the message names the reason and the way out.
        where = f"at {point}" if point is not None else "for the area of the run"
        raise ValueError(f"The dry bound cannot be derived from GSSM1km {where}: {error}. {WAY_OUT}") from error
    output = directory / "reference.json"
    atomic_json(output, record)
    load_reference(output)
    atomic_json(directory / "derivation.json", dict(
        bound="gssm1km", **place, squares_touched=int(mask.values.sum()), squares_retained=len(record["spatial_support"]["cells"]),
        dry_reference_factor=record["dry_reference_factor"],
        area_mean_gssm_p01=record["area_mean_gssm_p01"],
        area_mean_wilting_point=record["hydraulic_support"]["means"]["wilting_point"],
        coverage_policy=COVERAGE_POLICY, climatology=[str(pd.Timestamp(day).date()) for day in climatology],
        recipe="pysweb.swb.references.derive_reference on the square of GSSM1km that holds the point"
               if point is not None else
               "pysweb.swb.references.derive_reference on every square of GSSM1km that the area of the run touches",
        soil="OpenLandMap", reference=str(output), reference_sha256=sha256(output), artifact_id=record["artifact_id"]))
    return record
