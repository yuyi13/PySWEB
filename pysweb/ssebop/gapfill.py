#!/usr/bin/env python3
"""
Script: gapfill.py
Objective: Fill explicit scan-gap masks with similar-pixel prediction or local radiometric matching, with provenance.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2026-12-09
Inputs: Coregistered floating-point primary/donor bands and an explicit eligible-gap mask.
Outputs: Gap estimates, donor indices, support counts, windows and estimator flags.
Usage: from pysweb.ssebop.gapfill import similar_pixel_gapfill, stripe_interpolation, local_linear_gapfill
Dependencies: numpy; numba when installed (the same kernel runs interpreted without it).

Based on the public-domain USGS Landsat 7 SLC-off Phase Two Methodology,
version 2.0 (2004-10-07). This implementation requires the minimum common
support even at the maximum window, uses original observed target pixels
for every donor fit, and leaves values in their supplied physical units.
It does not apply the original 8-bit DN clipping. These conservative
adaptations require application-specific validation, especially for LST.
"""
import numpy as np


def _integral(values):
    return np.pad(np.cumsum(np.cumsum(values, axis=0), axis=1), ((1, 0), (1, 0)))


def _sum_at(integral, rows, cols, radius, shape):
    top = np.maximum(rows - radius, 0)
    bottom = np.minimum(rows + radius + 1, shape[0])
    left = np.maximum(cols - radius, 0)
    right = np.minimum(cols + radius + 1, shape[1])
    return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]


def local_linear_gapfill(primary, donors, gap_mask, *, min_common=144,
                         max_window=31, gain_limits=(1 / 3, 3), value_limits=None):
    """Fill only eligible missing pixels using ordered, already-masked donors.

    Inputs are a single 2-D band in consistent units/grid. Donors may be an
    iterable to bound memory. Cloud/shadow/snow/saturation must already be NaN.
    The caller owns donor dates, sensor compatibility and eligibility masks.
    Original finite values are preserved exactly. Residual missing pixels
    remain NaN. Donor index 0 denotes residual missing, 1 original, 2+ donor.
    Method 1 is OLS, 2 standard-deviation matching, and 3 mean-offset matching.
    No spatial registration, spectral harmonisation or time interpolation is
    implied. Per-band provenance should be retained when assembling products.
    """
    original = np.asarray(primary, dtype=np.float64)
    gaps = np.asarray(gap_mask, dtype=bool)
    if original.ndim != 2 or gaps.shape != original.shape:
        raise ValueError('Primary and gap mask must be identically shaped 2-D arrays')
    if not isinstance(max_window, int) or max_window < 3 or max_window % 2 != 1:
        raise ValueError('max_window must be an odd integer >= 3')
    if not isinstance(min_common, int) or not 2 <= min_common <= max_window ** 2:
        raise ValueError('min_common must be an integer from 2 to max_window squared')
    low, high = gain_limits
    if not 0 < low <= high or not np.isfinite([low, high]).all():
        raise ValueError('Gain limits must be finite, positive and ordered')
    if value_limits is not None and not value_limits[0] < value_limits[1]:
        raise ValueError('Value limits must be ordered')
    result = original.copy()
    observed = np.isfinite(original)
    provenance = observed.astype(np.uint16)
    window = np.zeros(original.shape, dtype=np.uint16)
    support = np.zeros(original.shape, dtype=np.uint32)
    method = np.zeros(original.shape, dtype=np.uint8)
    eligible = gaps & ~observed
    for donor_number, donor in enumerate(donors, start=2):
        if donor_number > np.iinfo(np.uint16).max:
            raise ValueError('Too many donors for uint16 provenance')
        donor = np.asarray(donor, dtype=np.float64)
        if donor.shape != original.shape:
            raise ValueError('All donors must match the primary shape')
        rows, cols = np.nonzero(eligible & ~np.isfinite(result) & np.isfinite(donor))
        if rows.size == 0:
            continue
        common = observed & np.isfinite(donor)
        if common.sum() < min_common:
            continue
        # Centre temperature/reflectance before squared integrals to reduce
        # cancellation, retaining exact affine matching in physical units.
        x_origin = np.mean(donor[common])
        y_origin = np.mean(original[common])
        x = np.where(common, donor - x_origin, 0)
        y = np.where(common, original - y_origin, 0)
        totals = [_integral(a) for a in (common.astype(float), x, y, x*x, x*y, y*y)]
        pending = np.ones(rows.size, dtype=bool)
        for radius in range(max_window // 2 + 1):
            indices = np.flatnonzero(pending)
            if indices.size == 0:
                break
            rr, cc = rows[indices], cols[indices]
            count = _sum_at(totals[0], rr, cc, radius, original.shape)
            sufficient = count >= min_common
            indices, rr, cc, count = indices[sufficient], rr[sufficient], cc[sufficient], count[sufficient]
            if indices.size == 0:
                continue
            pending[indices] = False
            sx, sy, sxx, sxy, syy = [_sum_at(t, rr, cc, radius, original.shape) for t in totals[1:]]
            mx, my = sx / count, sy / count
            vx, vy = np.maximum(sxx / count - mx*mx, 0), np.maximum(syy / count - my*my, 0)
            cov = sxy / count - mx*my
            gain = np.divide(cov, vx, out=np.full_like(vx, np.nan), where=vx > 1e-14)
            kind = np.ones(gain.shape, dtype=np.uint8)
            bad = ~np.isfinite(gain) | (gain < low) | (gain > high)
            ratio = np.sqrt(np.divide(vy, vx, out=np.full_like(vx, np.nan), where=vx > 1e-14))
            gain[bad] = ratio[bad]
            kind[bad] = 2
            bad = ~np.isfinite(gain) | (gain < low) | (gain > high)
            gain[bad] = 1
            kind[bad] = 3
            prediction = gain * (donor[rr, cc] - x_origin - mx) + y_origin + my
            valid = np.isfinite(prediction)
            if value_limits is not None:
                valid &= (prediction >= value_limits[0]) & (prediction <= value_limits[1])
            rr, cc = rr[valid], cc[valid]
            result[rr, cc] = prediction[valid]
            provenance[rr, cc] = donor_number
            window[rr, cc] = radius * 2 + 1
            support[rr, cc] = np.rint(count[valid]).astype(np.uint32)
            method[rr, cc] = kind[valid]
    return dict(values=result, provenance=provenance, window=window, common_count=support, method=method)


# Provenance value of a pixel estimated inside its own scene, without a donor.
SPATIAL_PROVENANCE = int(np.iinfo(np.uint16).max)


def _similar_pixel_kernel(target, donor, need, scale, halves, min_similar, threshold, low, high):
    """Predict every band of the pixels in ``need`` from similar pixels of one donor.

    A similar pixel is a pixel of the window that is observed in the target
    and in the donor, with donor values within ``threshold`` scaled units of
    the donor value at the gap pixel in every band. The estimate combines the
    weighted target values of the similar pixels with the donor value plus
    their weighted change; both parts are weighted by the inverse of their
    mean spectral and temporal distance. The window grows through ``halves``
    until ``min_similar`` pixels are found. Without three similar pixels in
    the largest window, the donor value plus the mean change of at least 30
    common pixels is used. Estimates outside ``low``/``high`` are rejected.
    """
    bands, height, width = target.shape
    out = np.full((bands, height, width), np.nan)
    kind = np.zeros((height, width), np.uint8)
    size = np.zeros((height, width), np.uint16)
    count_out = np.zeros((height, width), np.uint32)
    centre = np.zeros(bands)
    first = np.zeros(bands)
    change = np.zeros(bands)
    shift = np.zeros(bands)
    estimate = np.zeros(bands)
    for r in range(height):
        for c in range(width):
            if not need[r, c]:
                continue
            usable = True
            for b in range(bands):
                centre[b] = donor[b, r, c]
                if not np.isfinite(centre[b]):
                    usable = False
            if not usable:
                continue
            for step in range(halves.shape[0]):
                half = halves[step]
                count = 0
                common = 0
                weights = 0.0
                spectral = 0.0
                temporal = 0.0
                for b in range(bands):
                    first[b] = 0.0
                    change[b] = 0.0
                    shift[b] = 0.0
                for rr in range(max(r - half, 0), min(r + half + 1, height)):
                    for cc in range(max(c - half, 0), min(c + half + 1, width)):
                        observed = True
                        for b in range(bands):
                            if not (np.isfinite(target[b, rr, cc]) and np.isfinite(donor[b, rr, cc])):
                                observed = False
                                break
                        if not observed:
                            continue
                        common += 1
                        similar = True
                        distance = 0.0
                        moved = 0.0
                        for b in range(bands):
                            difference = target[b, rr, cc] - donor[b, rr, cc]
                            shift[b] += difference
                            apart = abs(donor[b, rr, cc] - centre[b]) / scale[b]
                            if apart > threshold:
                                similar = False
                            distance += apart * apart
                            moved += (difference / scale[b]) ** 2
                        if not similar:
                            continue
                        distance = np.sqrt(distance / bands)
                        weight = 1.0 / ((distance + 1e-3) * (1.0 + np.sqrt(float((rr - r) ** 2 + (cc - c) ** 2)) / half))
                        count += 1
                        weights += weight
                        spectral += distance
                        temporal += np.sqrt(moved / bands)
                        for b in range(bands):
                            first[b] += weight * target[b, rr, cc]
                            change[b] += weight * (target[b, rr, cc] - donor[b, rr, cc])
                last = step == halves.shape[0] - 1
                method = 0
                if count >= min_similar or (last and count >= 3):
                    near = 1.0 / (spectral / count + 1e-3)
                    steady = 1.0 / (temporal / count + 1e-3)
                    share = near / (near + steady)
                    for b in range(bands):
                        estimate[b] = share * first[b] / weights + (1.0 - share) * (centre[b] + change[b] / weights)
                    method = 1
                elif last and common >= 30:
                    for b in range(bands):
                        estimate[b] = centre[b] + shift[b] / common
                    method = 2
                if method:
                    inside = True
                    for b in range(bands):
                        if not (np.isfinite(estimate[b]) and low[b] <= estimate[b] <= high[b]):
                            inside = False
                    if inside:
                        for b in range(bands):
                            out[b, r, c] = estimate[b]
                        kind[r, c] = method
                        size[r, c] = 2 * half + 1
                        count_out[r, c] = count if method == 1 else common
                    break
    return out, kind, size, count_out


try:
    from numba import njit
    _similar_pixel_compiled = njit(cache=True, fastmath=False)(_similar_pixel_kernel)
    SIMILAR_PIXEL_BACKEND = "numba"
except ImportError:  # The interpreted kernel executes the same statements.
    _similar_pixel_compiled = _similar_pixel_kernel
    SIMILAR_PIXEL_BACKEND = "python"


def similar_pixel_gapfill(primary, donors, gap_mask, *, min_similar=20, max_window=31, threshold=0.4,
                          min_common=144, value_limits=None):
    """Fill eligible missing pixels of a band stack from similar pixels of ordered donors.

    ``primary`` and every donor are (band, row, column) stacks on one grid in
    consistent units, with cloud, shadow, snow and saturation already NaN. All
    bands of a pixel are estimated together from the first donor in the given
    order that observes the pixel and yields an estimate inside
    ``value_limits`` (one (low, high) pair per band); a pixel never mixes
    donors between bands. The method follows the neighbourhood similar pixel
    interpolator of Chen et al. (2011, Remote Sensing of Environment 115,
    1053-1064): similarity is judged in the donor, with ``threshold`` in units
    of the donor's standard deviation per band over the common pixels, and
    the prediction blends the similar pixels' target values with the donor
    value corrected by their change. Original finite values are preserved
    exactly and residual pixels remain NaN. Provenance is 0 for missing, 1
    for original and 2 onward for the donor used; method is 1 for the
    similar-pixel estimate and 2 for the donor value plus the mean change of
    the window; ``window`` and ``common_count`` give the window width and the
    number of similar (method 1) or common (method 2) pixels. The caller owns
    donor dates, sensor compatibility, grid registration and the gap mask.
    """
    original = np.asarray(primary, dtype=np.float64)
    gaps = np.asarray(gap_mask, dtype=bool)
    if original.ndim != 3 or gaps.shape != original.shape[1:]:
        raise ValueError('Primary must be a (band, row, column) stack matching the 2-D gap mask')
    if not isinstance(max_window, int) or max_window < 3 or max_window % 2 != 1:
        raise ValueError('max_window must be an odd integer >= 3')
    if not isinstance(min_similar, int) or min_similar < 3:
        raise ValueError('min_similar must be an integer >= 3')
    if not threshold > 0 or not np.isfinite(threshold):
        raise ValueError('threshold must be finite and positive')
    bands = original.shape[0]
    if value_limits is None:
        low, high = np.full(bands, -np.inf), np.full(bands, np.inf)
    else:
        if len(value_limits) != bands or any(not pair[0] < pair[1] for pair in value_limits):
            raise ValueError('Value limits must be one ordered pair per band')
        low = np.array([pair[0] for pair in value_limits], dtype=np.float64)
        high = np.array([pair[1] for pair in value_limits], dtype=np.float64)
    largest = max_window // 2
    halves = np.array(sorted({min(h, largest) for h in (5, 8, 11, largest)}), dtype=np.int64)
    result = original.copy()
    observed = np.isfinite(original).all(axis=0)
    provenance = observed.astype(np.uint16)
    window = np.zeros(gaps.shape, dtype=np.uint16)
    support = np.zeros(gaps.shape, dtype=np.uint32)
    method = np.zeros(gaps.shape, dtype=np.uint8)
    # A pixel observed in some bands only is left as it is: mixing original and
    # estimated bands in one pixel would break the joint estimate.
    eligible = gaps & ~np.isfinite(original).any(axis=0)
    for donor_number, donor in enumerate(donors, start=2):
        if donor_number >= SPATIAL_PROVENANCE:
            raise ValueError('Too many donors for uint16 provenance')
        donor = np.asarray(donor, dtype=np.float64)
        if donor.shape != original.shape:
            raise ValueError('All donors must match the primary shape')
        usable = np.isfinite(donor).all(axis=0)
        need = eligible & (provenance == 0) & usable
        common = observed & usable
        if not need.any() or common.sum() < min_common:
            continue
        scale = np.array([max(float(np.std(donor[b][common])), 1e-9) for b in range(bands)])
        values, kind, size, count = _similar_pixel_compiled(original, donor, need, scale, halves,
                                                            min_similar, float(threshold), low, high)
        done = kind > 0
        result[:, done] = values[:, done]
        provenance[done] = donor_number
        method[done], window[done], support[done] = kind[done], size[done], count[done]
    return dict(values=result, provenance=provenance, window=window, common_count=support, method=method,
                backend=SIMILAR_PIXEL_BACKEND)


def stripe_interpolation(primary, eligible, *, max_run=24, axis=0):
    """Interpolate linearly across short runs of eligible missing pixels inside one scene.

    Each run of missing pixels along ``axis`` (rows by default, across the
    near-horizontal scan gaps) is filled when it is bounded by observed
    pixels on both sides and holds at most ``max_run`` pixels. Only pixels in
    ``eligible`` are filled; observed values are returned unchanged. The
    second return value marks the filled pixels. No donor is used, so the
    estimate carries no information on features narrower than the gap.
    """
    values = np.asarray(primary, dtype=np.float64)
    mask = np.asarray(eligible, dtype=bool)
    if values.ndim != 2 or mask.shape != values.shape or axis not in (0, 1):
        raise ValueError('Primary and eligibility mask must be identically shaped 2-D arrays; axis is 0 or 1')
    if not isinstance(max_run, int) or max_run < 1:
        raise ValueError('max_run must be a positive integer')
    if axis == 1:
        result, filled = stripe_interpolation(values.T, mask.T, max_run=max_run)
        return result.T, filled.T
    result = values.copy()
    filled = np.zeros(values.shape, dtype=bool)
    length = values.shape[0]
    position = np.arange(length)
    for column in range(values.shape[1]):
        series = values[:, column]
        observed = np.isfinite(series)
        need = mask[:, column] & ~observed
        if observed.sum() < 2 or not need.any():
            continue
        before = np.maximum.accumulate(np.where(observed, position, -1))
        after = np.minimum.accumulate(np.where(observed, position, 2 * length)[::-1])[::-1]
        fine = need & (before >= 0) & (after < length) & (after - before - 1 <= max_run)
        result[fine, column] = np.interp(position[fine], position[observed], series[observed])
        filled[fine, column] = True
    return result, filled
