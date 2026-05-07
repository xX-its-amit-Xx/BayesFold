"""Tests for evaluation metrics and uncertainty utilities."""

from __future__ import annotations

import numpy as np
import pytest

from bayesfold import metrics
from bayesfold.uncertainty import (
    PosteriorPredictive,
    calibration_curve,
    coverage,
    credible_interval,
    hdi,
    uncertainty_aware_ranking,
)


def test_rmse_and_mae_zero_for_identity():
    y = np.array([1.0, 2.0, 3.0])
    assert metrics.rmse(y, y) == 0.0
    assert metrics.mae(y, y) == 0.0


def test_r2_perfect():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.r2(y, y) == pytest.approx(1.0)


def test_r2_negative_for_constant_prediction():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    pred = np.zeros_like(y) + 100.0
    assert metrics.r2(y, pred) < 0.0


def test_credible_interval_contains_target_fraction():
    rng = np.random.default_rng(1)
    samples = rng.normal(size=(20000, 3))
    lo, hi = credible_interval(samples, level=0.9)
    inside = np.mean((samples >= lo) & (samples <= hi), axis=0)
    np.testing.assert_allclose(inside, 0.9, atol=0.02)


def test_hdi_narrower_than_equal_tailed_for_skewed_distribution():
    rng = np.random.default_rng(2)
    samples = rng.lognormal(mean=0.0, sigma=1.0, size=20000)
    lo_eq, hi_eq = credible_interval(samples, level=0.9)
    lo_h, hi_h = hdi(samples, level=0.9)
    assert (hi_h - lo_h) <= (hi_eq - lo_eq) + 1e-6


def test_coverage_basic():
    y = np.array([0.0, 1.0, 2.0])
    lo = np.array([-1.0, 0.5, 3.0])
    hi = np.array([1.0, 1.5, 4.0])
    assert coverage(y, lo, hi) == pytest.approx(2 / 3)


def test_calibration_curve_well_calibrated_for_gaussian_model():
    rng = np.random.default_rng(3)
    n_obs = 400
    # Latent means; observations are noisy realisations around them.
    latent = rng.normal(size=n_obs)
    y_true = latent + rng.normal(0.0, 1.0, size=n_obs)
    # Predictive distribution: N(latent_i, 1) — well-calibrated by construction.
    posterior_samples_X = latent[None, :] + rng.normal(0.0, 1.0, size=(2000, n_obs))
    nominal, empirical = calibration_curve(y_true, posterior_samples_X)
    ece = metrics.expected_calibration_error(nominal, empirical)
    assert ece < 0.05


def test_posterior_predictive_summary_shapes():
    rng = np.random.default_rng(4)
    posterior = rng.normal(size=(500, 3))
    pp = PosteriorPredictive(posterior, sigma=0.1)
    X = rng.normal(size=(20, 3))
    summary = pp.summary(X, level=0.9, n_draws=200, rng=rng)
    assert summary["mean"].shape == (20,)
    assert summary["lower"].shape == (20,)
    assert summary["upper"].shape == (20,)
    assert np.all(summary["upper"] >= summary["lower"])


def test_uncertainty_aware_ranking_penalizes_high_variance():
    means = np.array([1.0, 1.0, 1.0])
    stds = np.array([0.0, 0.5, 1.0])
    ranking = uncertainty_aware_ranking(means, stds, beta=1.0)
    assert ranking[0] == 0  # lowest variance ranked first
    assert ranking[-1] == 2  # highest variance ranked last
