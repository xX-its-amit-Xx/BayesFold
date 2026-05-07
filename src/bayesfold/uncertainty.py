"""Uncertainty quantification utilities for posterior samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Credible intervals
# ---------------------------------------------------------------------------
def credible_interval(
    samples: np.ndarray, level: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute equal-tailed credible intervals along axis 0.

    Parameters
    ----------
    samples
        Array of shape ``(n_samples, ...)``.
    level
        Probability mass contained in the interval (e.g. 0.95).

    Returns
    -------
    lower, upper
        Arrays sharing the trailing dimensions of ``samples``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    alpha = 1.0 - level
    lower = np.quantile(samples, alpha / 2, axis=0)
    upper = np.quantile(samples, 1 - alpha / 2, axis=0)
    return lower, upper


def hdi(samples: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    """Highest Density Interval for a 1-D array of samples.

    The narrowest interval containing ``level`` mass.
    """
    s = np.sort(np.asarray(samples).ravel())
    n = s.shape[0]
    k = int(np.floor(level * n))
    if k < 1:
        return float(s[0]), float(s[-1])
    widths = s[k:] - s[: n - k]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k])


# ---------------------------------------------------------------------------
# Posterior predictive
# ---------------------------------------------------------------------------
@dataclass
class PosteriorPredictive:
    """Generate posterior-predictive samples for a linear model.

    Parameters
    ----------
    posterior_samples
        Array of parameter draws, shape ``(n_draws, n_params)``.
    sigma
        Observation noise (scalar or per-input array).
    """

    posterior_samples: np.ndarray
    sigma: np.ndarray | float = 0.0

    def predict(
        self, X: np.ndarray, n_draws: int = 200, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        idx = rng.integers(0, self.posterior_samples.shape[0], size=n_draws)
        thetas = self.posterior_samples[idx]                  # (n_draws, p)
        means = thetas @ X.T                                  # (n_draws, n_obs)
        if np.ndim(self.sigma) == 0 and float(self.sigma) == 0.0:
            return means
        noise = rng.normal(0.0, self.sigma, size=means.shape)
        return means + noise

    def summary(self, X: np.ndarray, level: float = 0.95,
                n_draws: int = 500, rng: np.random.Generator | None = None
                ) -> dict[str, np.ndarray]:
        """Return mean and credible interval bounds for each row of X."""
        draws = self.predict(X, n_draws=n_draws, rng=rng)
        lo, hi = credible_interval(draws, level=level)
        return {"mean": draws.mean(axis=0), "lower": lo, "upper": hi}


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------
def coverage(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> float:
    """Empirical fraction of targets falling inside the predictive interval."""
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))


def calibration_curve(
    y_true: np.ndarray,
    posterior_samples_X: np.ndarray,
    levels: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a reliability curve from posterior predictive samples.

    Parameters
    ----------
    y_true
        Observed values, shape ``(n_obs,)``.
    posterior_samples_X
        Predictive samples, shape ``(n_draws, n_obs)``.
    levels
        Nominal credibility levels to evaluate. Defaults to a 9-point grid.

    Returns
    -------
    nominal, empirical
        Arrays of the same shape giving the nominal credibility level and the
        observed coverage at that level. A perfectly calibrated model has
        ``empirical == nominal``.
    """
    if levels is None:
        levels = np.linspace(0.1, 0.95, 9)
    empirical = np.empty_like(levels)
    for i, lv in enumerate(levels):
        lo, hi = credible_interval(posterior_samples_X, level=float(lv))
        empirical[i] = coverage(y_true, lo, hi)
    return levels, empirical


def uncertainty_aware_ranking(
    means: np.ndarray, stds: np.ndarray, beta: float = 1.0
) -> np.ndarray:
    """Rank candidates by ``mean - beta * std`` (lower-confidence bound).

    Useful for downstream decision-making: when ``beta > 0`` the ranking
    penalises uncertain predictions, biasing selection toward variants whose
    posterior places consistent mass on high fitness.
    """
    score = means - beta * stds
    return np.argsort(-score)
