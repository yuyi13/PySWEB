#!/usr/bin/env python3
"""
Script: quality.py
Objective: Map Landsat Collection 2 bands, decode pixel quality and convert scaled optical reflectance.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-16
Last updated: 2026-12-11
Inputs: Landsat 5/7/8/9 sensor code, QA arrays or scaled red and near-infrared reflectance.
Outputs: Band names, valid-pixel mask or red and near-infrared surface reflectance.
Usage: from pysweb.ssebop.quality import landsat_c2_qa_mask
Dependencies: numpy
"""
import numpy as np


# Intercept and slope for scaled surface reflectance (Roy et al. 2016, ETM+ to OLI OLS).
CROSS_SENSOR_COEFFICIENTS = {
    "roy2016": {"red": (0.0061, 0.9047), "nir": (0.0412, 0.8462)},
}


def landsat_c2_l2_bands(sensor):
    """Return thermal/red/NIR band names for a verified Collection 2 sensor."""
    sensor = str(sensor).upper()
    names = {'LT05': ('ST_B6','SR_B3','SR_B4'), 'LE07': ('ST_B6','SR_B3','SR_B4'),
             'LC08': ('ST_B10','SR_B4','SR_B5'), 'LC09': ('ST_B10','SR_B4','SR_B5')}
    if sensor not in names:
        raise ValueError(f'Unsupported Landsat Collection 2 sensor: {sensor}')
    return names[sensor]


def validate_cross_sensor(method):
    if method not in ("none", *CROSS_SENSOR_COEFFICIENTS):
        raise ValueError(f"Unknown Landsat cross_sensor method: {method!r}")


def scene_cross_sensor(sensor, method):
    """Return the conversion that acts on a sensor: none for OLI, the requested method for TM and ETM+."""
    thermal, _, _ = landsat_c2_l2_bands(sensor)
    if method is None:
        method = "none"
    validate_cross_sensor(method)
    return "none" if thermal == "ST_B10" else method


def convert_landsat_reflectance(red, nir, sensor, method="none"):
    """Convert scaled TM/ETM+ red and NIR reflectance to the OLI equivalent."""
    method = scene_cross_sensor(sensor, method)
    if method == "none":
        return red, nir
    coefficients = CROSS_SENSOR_COEFFICIENTS[method]
    red_intercept, red_slope = coefficients["red"]
    nir_intercept, nir_slope = coefficients["nir"]
    return red_intercept + red_slope * red, nir_intercept + nir_slope * nir


def landsat_c2_qa_mask(qa_pixel, qa_radsat, *, exclude_water=True, sensor="LC08"):

    """Keep finite integer QA with no fill, cloud, cirrus, shadow, snow or saturation.

    QA_PIXEL bits 0–5 reject fill, dilated cloud, high-confidence cirrus,
    cloud, shadow and snow. Bit 7 optionally rejects water. No additional
    buffer or confidence threshold is applied. QA_RADSAT must equal zero.
    On Landsat 5/7 bit 2 is unused, not cirrus. QA_RADSAT=0 also
    rejects Landsat 7 dropped pixels (bit 9); SLC gaps stay missing.
    Raw zero is a valid QA value, especially for QA_RADSAT, not nodata.
    Optical/thermal availability and NDVI bounds are checked by the caller.
    """
    landsat_c2_l2_bands(sensor)
    sensor = str(sensor).upper()
    qa = np.asarray(qa_pixel)
    sat = np.asarray(qa_radsat)
    if qa.shape != sat.shape:
        raise ValueError("QA_PIXEL and QA_RADSAT must have identical shapes.")
    valid = (np.isfinite(qa) & np.isfinite(sat) & (qa >= 0) & (qa <= 65535)
             & (sat >= 0) & (sat <= 65535))
    # Reject noninteger QA rather than turning a median of flags into a new flag.
    valid &= (qa == np.floor(qa)) & (sat == np.floor(sat))
    values = np.where(valid, qa, 0).astype(np.uint16)
    rejected_bits = (63 if sensor in ("LC08", "LC09") else 59) | (128 if exclude_water else 0)
    return valid & ((values & rejected_bits) == 0) & (sat == 0)
