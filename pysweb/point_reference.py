#!/usr/bin/env python3
"""
Script: point_reference.py
Objective: Derive the dry bound of a run at a point with the recipe of the station collections: the dry reference factor from GSSM1km of 2011 to 2020 and from the OpenLandMap soil, over the square of 5.1 km around the point.
Author: Yi Yu (with assistance from Claude)
Created: 2026-12-28
Last updated: 2026-12-28
Inputs: The point (longitude, latitude); the Landsat grid of the run (the grid of its ET file); an Earth Engine project, which serves GSSM1km and OpenLandMap.
Outputs: A folder with reference.json (the reference record that the run stage reads), derivation.json (the point, the square and the result in short), the GSSM1km series and the soil predictors.
Usage: Called by the workflow for a run at a point (pysweb workflow --config pipeline/global/point.toml); from Python, pysweb.point_reference.derive(point, landsat_template, directory, gee_project=..., name=...)
Dependencies: numpy, pandas, rasterio, rioxarray, xarray, earthengine-api; pysweb
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.warp import transform_bounds

from pysweb.io.grids import centered_template, chip_extent, intersecting_cells, open_template, spatial, subset_template
from pysweb.io.provenance import atomic_json, sha256

# Side of the square around a station in the station collections: 170 squares of 30 m.
FOOTPRINT_M = 5100.0
# Years of GSSM1km behind the dry reference factor; pysweb.swb.references accepts no other years.
CLIMATOLOGY = ("2011-01-01", "2020-12-31")
# Margin of the GSSM1km download around the square (m) and of the soil download around the GSSM1km squares
# (degrees), both as in the station workflow.
REFERENCE_MARGIN_M = 2500
SOIL_MARGIN_DEGREES = 0.01
# Rule of the station collections for the squares of GSSM1km that enter the factor. A square needs values on
# 99% of the days and soil estimates on all of its area; where that leaves less than half of the area, a square
# with estimates on 90% of its area also enters; at least half of the area has to remain.
COVERAGE_POLICY = dict(minimum_valid_fraction=0.99, minimum_area_fraction=0.5,
                       exclude_cells_without_hydraulics=True, partial_hydraulic_area_tolerance=0.9)
# Organic matter above this share has no estimate in the pedotransfer functions (station collections: 8%).
MAXIMUM_ORGANIC_MATTER_PERCENT = 8.0
WAY_OUT = ('To run with the wilting point as the dry bound, set model.extraction_threshold = "wilting-point"; '
           'to use a record of your own, name it as model.reference_file.')


def footprint_of(landsat_template, point):
    """The square of 5.1 km around a point on the Landsat grid of the run, chosen as the chip of a station is."""
    try:
        return centered_template(landsat_template, point, FOOTPRINT_M)
    except ValueError as error:
        if "does not cover" not in str(error):
            raise
        raise ValueError("The ET of the run does not cover the square of 5.1 km around the point, over which "
                         "the dry bound is derived: keep run.processing_buffer_m at 2550 or more. " + WAY_OUT) from error


def _reference_series(directory, extent, gee_project):
    """GSSM1km of 2011 to 2020 around the square, downloaded once per request."""
    from pysweb.swb.preprocess import GSSM_ASSET, _load_reference_ssm, write_dataarray

    series, receipt = directory / "reference_ssm_native_2011_2020.nc", directory / "request.json"
    request = dict(asset=GSSM_ASSET, start=CLIMATOLOGY[0], end=CLIMATOLOGY[1], extent=[float(v) for v in extent])
    if not (series.exists() and receipt.exists() and json.loads(receipt.read_text()) == request):
        values = _load_reference_ssm(extent=tuple(request["extent"]), dates=pd.date_range(*CLIMATOLOGY),
                                     reference_ssm_asset=GSSM_ASSET, gee_project=gee_project)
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


def derive(point, landsat_template, directory, *, gee_project, name,
           maximum_organic_matter_percent=MAXIMUM_ORGANIC_MATTER_PERCENT):
    """Derive the dry reference factor for a point and write it as a reference record.

    The steps are those of the station workflow (pysweb.site_sources and pysweb.site_workflow), applied to the
    square of 5.1 km around the point: the squares of GSSM1km that this square touches, the 1st percentile of
    2011 to 2020 in each of them, and the wilting point of the upper 50 mm from the OpenLandMap soil over the
    same squares. The factor is the ratio of the two area means, at most 1.

    One step of the station workflow has no counterpart here. A station run keeps a square of GSSM1km only where
    the ET and the rain of its development period are complete. A run at a point has no such period, so every
    square that the square of 5.1 km touches is a candidate.
    """
    import pysweb.soil.openlandmap as openlandmap
    from pysweb.swb.formulation import load_reference
    from pysweb.swb.references import derive_reference
    from pysweb.workflow_native import buffered_extent

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    point = [float(value) for value in point]
    footprint = footprint_of(landsat_template, point)
    bounds, crs = [float(v) for v in footprint.rio.bounds()], str(footprint.rio.crs)
    # The envelope of the square in degrees, as run.extent of a station run of 5.1 km.
    extent = chip_extent(point, FOOTPRINT_M)
    try:
        series = _reference_series(directory, buffered_extent(extent, REFERENCE_MARGIN_M), gee_project)
        coarse = subset_template(open_template(series, "reference_ssm"), extent)
        mask = intersecting_cells(coarse, bounds, crs)
        with xr.open_dataset(series, decode_coords="all") as dataset:
            gssm = spatial(dataset.reference_ssm).sel(x=mask.x, y=mask.y).load()
        hydraulics, native, soil_files = _native_hydraulics(
            directory, transform_bounds(coarse.rio.crs, "EPSG:4326", *coarse.rio.bounds(), densify_pts=21),
            gee_project, maximum_organic_matter_percent)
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
            coverage_policy=dict(COVERAGE_POLICY))
    except ValueError as error:
        # GSSM1km or the soil does not support a factor here; the message names the reason and the way out.
        raise ValueError(f"The dry bound cannot be derived at {point}: {error}. {WAY_OUT}") from error
    output = directory / "reference.json"
    atomic_json(output, record)
    load_reference(output)
    atomic_json(directory / "derivation.json", dict(
        point=point, footprint_m=FOOTPRINT_M, footprint_bounds=bounds, footprint_crs=crs,
        squares_touched=int(mask.values.sum()), squares_retained=len(record["spatial_support"]["cells"]),
        dry_reference_factor=record["dry_reference_factor"],
        area_mean_gssm_p01=record["area_mean_gssm_p01"],
        area_mean_wilting_point=record["hydraulic_support"]["means"]["wilting_point"],
        coverage_policy=COVERAGE_POLICY, climatology=list(CLIMATOLOGY),
        recipe="pysweb.swb.references.derive_reference on every square of GSSM1km that the square of 5.1 km "
               "around the point touches; soil of OpenLandMap",
        reference=str(output), reference_sha256=sha256(output), artifact_id=record["artifact_id"]))
    return record
