#!/usr/bin/env python3
"""
Script: test_gapfill.py
Objective: Verify adaptive matching, similar-pixel prediction, missing-data restrictions and fill provenance.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-17
Last updated: 2026-12-09
Inputs: Deterministic synthetic reflectance and temperature fixtures.
Outputs: Pytest assertions.
Usage: pytest tests/ssebop/test_gapfill.py
Dependencies: numpy, pytest, PySWEB.
"""
import numpy as np
import pytest
from pysweb.ssebop.gapfill import (local_linear_gapfill, similar_pixel_gapfill, stripe_interpolation,
                                   SIMILAR_PIXEL_BACKEND)


@pytest.mark.parametrize('offset,scale', [(0.05, 1.3), (280, 1.1)])
def test_affine_stripes_preserve_primary_and_do_not_fill_clouds(offset, scale):
    y, x = np.indices((51, 61))
    donor = (x + y * 0.2) / 100
    expected = donor * scale + offset
    primary = expected.copy()
    gaps = (x % 11) < 3
    primary[gaps] = np.nan
    primary[23:26, 23:26] = np.nan  # cloud outside eligible stripes
    result = local_linear_gapfill(primary, [donor], gaps)
    filled = result['provenance'] == 2
    assert filled.sum() > 500
    np.testing.assert_allclose(result['values'][filled], expected[filled], atol=1e-10)
    np.testing.assert_array_equal(result['values'][np.isfinite(primary)], primary[np.isfinite(primary)])
    assert np.isnan(result['values'][24, 25])
    assert np.all(result['common_count'][filled] >= 144)
    assert np.all(result['window'][filled] <= 31)
    assert np.all(result['method'][filled] == 1)


def test_constant_band_and_ordered_donor_provenance():
    primary = np.full((41, 41), 300.)
    gaps = np.zeros(primary.shape, bool)
    gaps[20, 19:22] = True
    primary[gaps] = np.nan
    first = np.full(primary.shape, 290.)
    first[20, 20:] = np.nan
    second = np.full(primary.shape, 310.)
    result = local_linear_gapfill(primary, [first, second], gaps)
    np.testing.assert_allclose(result['values'], 300.)
    np.testing.assert_array_equal(result['provenance'][20, 19:22], [2, 3, 3])
    assert np.all(result['method'][gaps] == 3)


def test_insufficient_support_and_rejected_physical_values_stay_missing():
    primary = np.full((5, 5), np.nan)
    primary[0, 0] = 300
    result = local_linear_gapfill(primary, [np.ones((5, 5))], np.ones((5, 5), bool))
    assert np.isfinite(result['values']).sum() == 1
    primary = np.full((41, 41), 400.)
    primary[20, 20] = np.nan
    result = local_linear_gapfill(primary, [np.full((41, 41), 400.)], np.isnan(primary), value_limits=(200, 370))
    assert np.isnan(result['values'][20, 20])


def test_excessive_gain_uses_mean_offset():
    yy, xx = np.indices((41, 41))
    donor = xx.astype(float)
    primary = donor * 10 + 3
    primary[20, 20] = np.nan
    result = local_linear_gapfill(primary, [donor], np.isnan(primary))
    assert result['method'][20, 20] == 3
    assert result['values'][20, 20] == pytest.approx(203.)


@pytest.mark.parametrize('kwargs', [dict(max_window=30), dict(min_common=1), dict(gain_limits=(-1, 3))])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        local_linear_gapfill(np.ones((3, 3)), [], np.zeros((3, 3), bool), **kwargs)


def field_scene():
    """Three interleaved field classes; the middle class cools while the others warm between the dates."""
    y, x = np.indices((41, 45))
    field = np.array([1.0, 2.0, 3.0])[(x // 9) % 3]
    donor = np.array([290 + 5 * field + 0.01 * y, 0.05 * field, 0.2 + 0.1 * field])
    truth = np.array([donor[0] + np.where(field == 2, -4.0, 1.0), donor[1] * 1.2, donor[2] * 0.9 + 0.05 * (field == 2)])
    gaps = (y % 14) >= 9
    return donor, truth, gaps


def test_similar_pixels_recover_class_specific_change_and_preserve_original():
    donor, truth, gaps = field_scene()
    primary = truth.copy()
    primary[:, gaps] = np.nan
    primary[:, 3:5, 20:22] = np.nan  # cloud outside the eligible stripes
    eligible = gaps.copy()
    eligible[3:5, 20:22] = False
    result = similar_pixel_gapfill(primary, [donor], eligible, min_common=100)
    filled = result['provenance'] == 2
    assert filled.sum() == eligible.sum()
    # The reflectance of each class changes by one factor, so the estimate is exact; the
    # temperature keeps its small along-track gradient from the similar pixels of the window.
    np.testing.assert_allclose(result['values'][1:, filled], truth[1:, filled], atol=1e-12)
    assert np.abs(result['values'][0][filled] - truth[0][filled]).max() < 0.1
    observed = np.isfinite(primary)
    np.testing.assert_array_equal(result['values'][observed], primary[observed])
    assert np.isnan(result['values'][:, 3:5, 20:22]).all()
    assert set(np.unique(result['method'][filled])) == {1}
    assert result['window'][filled].max() <= 31 and result['common_count'][filled].min() >= 20
    assert result['backend'] == SIMILAR_PIXEL_BACKEND
    # One regression per window cannot follow a change that differs between three classes.
    blurred = local_linear_gapfill(primary[0], [donor[0]], eligible, min_common=100)
    worse = np.abs(blurred['values'][filled] - truth[0][filled]).max()
    assert worse > 1.0 and worse > 10 * np.abs(result['values'][0][filled] - truth[0][filled]).max()


def test_similar_pixels_take_donors_in_order_and_keep_bands_together():
    donor, truth, gaps = field_scene()
    primary = truth.copy()
    primary[:, gaps] = np.nan
    first = donor.copy()
    first[:, :, :20] = np.nan  # the nearest donor observes only part of the scene
    result = similar_pixel_gapfill(primary, [first, donor], gaps, min_common=100)
    assert set(np.unique(result['provenance'][gaps & (np.indices(gaps.shape)[1] < 20)])) == {3}
    assert (result['provenance'][gaps][np.isfinite(first[0][gaps])] == 2).all()
    complete = np.isfinite(result['values'])
    assert (complete.all(axis=0) | ~complete.any(axis=0)).all()
    # An estimate outside the limits of any band leaves every band of the pixel missing.
    limited = similar_pixel_gapfill(primary, [donor], gaps, min_common=100,
                                    value_limits=((200, 370), (-.2, 1.6), (-.2, .43)))
    rejected = gaps & (truth[2] > .43)
    assert rejected.any() and np.isnan(limited['values'][:, rejected]).all()
    assert (limited['provenance'][gaps & (truth[2] <= .43)] == 2).all()


def test_similar_pixels_fall_back_to_mean_change_and_respect_support():
    y, x = np.indices((41, 41))
    donor = np.array([280 + x * 1.0, 0.1 + x * 0.01, 0.3 + x * 0.01])  # no pixel resembles another along x
    truth = donor + np.array([2.0, 0.02, -0.01])[:, None, None]
    gaps = np.zeros((41, 41), bool)
    gaps[:, 20] = True
    primary = truth.copy()
    primary[:, gaps] = np.nan
    result = similar_pixel_gapfill(primary, [donor], gaps, threshold=0.001, min_common=100)
    assert set(np.unique(result['method'][gaps])) == {2}
    np.testing.assert_allclose(result['values'][:, gaps], truth[:, gaps], atol=1e-10)
    scarce = similar_pixel_gapfill(primary, [donor], gaps, min_common=41 * 41)
    assert np.isnan(scarce['values'][:, gaps]).all() and (scarce['provenance'][gaps] == 0).all()


def test_stripe_interpolation_fills_only_short_bounded_eligible_runs():
    y, x = np.indices((30, 8))
    truth = 290 + 0.5 * y + x
    gaps = np.zeros(truth.shape, bool)
    gaps[5:9] = True      # four rows, bounded on both sides
    gaps[14:26, :4] = True  # twelve rows, longer than the limit
    gaps[27:] = True      # touches the edge, so it has no lower bound
    primary = truth.copy()
    primary[gaps] = np.nan
    primary[11, 6] = np.nan  # missing outside the eligible mask
    values, filled = stripe_interpolation(primary, gaps, max_run=6)
    assert filled[5:9].all() and not filled[14:26].any() and not filled[27:].any() and not filled[11, 6]
    np.testing.assert_allclose(values[filled], truth[filled], atol=1e-12)
    assert np.isnan(values[11, 6]) and np.isnan(values[14:26, :4]).all()
    np.testing.assert_array_equal(values[np.isfinite(primary)], primary[np.isfinite(primary)])
    across, done = stripe_interpolation(primary.T, gaps.T, max_run=6, axis=1)
    np.testing.assert_array_equal(done, filled.T)


@pytest.mark.parametrize('kwargs', [dict(max_window=4), dict(min_similar=2), dict(threshold=0), dict(value_limits=((0, 1),))])
def test_invalid_similar_pixel_configuration_fails(kwargs):
    with pytest.raises(ValueError):
        similar_pixel_gapfill(np.ones((3, 5, 5)), [], np.zeros((5, 5), bool), **kwargs)
