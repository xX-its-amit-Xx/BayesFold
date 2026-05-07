"""Probabilistic observation models used by the inference engine.

A likelihood here is a callable ``(theta, X, y, sigma=None) -> log_prob``
that operates on plain NumPy arrays. Keeping the signature uniform makes it
easy to swap in alternative models (e.g. Student-t, Poisson) without changing
the MCMC samplers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


_LOG_2PI = float(np.log(2.0 * np.pi))


class LogPosterior(Protocol):
    """Protocol describing a callable returning an unnormalized log-posterior."""

    def __call__(self, theta: np.ndarray) -> float: ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Likelihoods
# ---------------------------------------------------------------------------
def gaussian_log_likelihood(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    sigma: float,
) -> float:
    """Homoskedastic Gaussian log-likelihood for a linear predictor.

    ``y_i ~ N(X_i theta, sigma^2)``.
    """
    resid = y - X @ theta
    n = y.shape[0]
    return -0.5 * (
        n * (_LOG_2PI + 2.0 * np.log(sigma)) + np.sum(resid * resid) / (sigma * sigma)
    )


def heteroskedastic_log_likelihood(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """Per-observation noise Gaussian log-likelihood.

    Useful when each measurement comes with its own uncertainty, as is common
    for replicate-averaged deep-mutational-scanning readouts.
    """
    resid = y - X @ theta
    return -0.5 * np.sum(_LOG_2PI + 2.0 * np.log(sigma) + (resid / sigma) ** 2)


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------
def gaussian_log_prior(theta: np.ndarray, scale: float) -> float:
    """Zero-mean isotropic Gaussian prior over parameters."""
    n = theta.shape[0]
    return -0.5 * (n * (_LOG_2PI + 2.0 * np.log(scale)) + np.sum(theta * theta) / (scale * scale))


# ---------------------------------------------------------------------------
# Composed log-posterior factory
# ---------------------------------------------------------------------------
@dataclass
class LinearGaussianPosterior:
    """Bundle a design matrix, observations, and noise into a log-posterior.

    The resulting object is *callable* in ``theta`` and additionally exposes
    :meth:`grad` for gradient-based samplers like HMC.

    Parameters
    ----------
    X
        Design matrix (n_obs, n_features).
    y
        Observed targets.
    sigma
        Either a scalar (homoskedastic) or array of length n_obs.
    prior_scale
        Standard deviation of the zero-mean Gaussian prior on theta.
    """

    X: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | float
    prior_scale: float = 1.0

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        if np.ndim(self.sigma) == 0:
            self._sigma_arr = np.full(self.y.shape[0], float(self.sigma))
        else:
            self._sigma_arr = np.asarray(self.sigma, dtype=np.float64)
        # Pre-compute matrices used by gradient evaluation
        self._inv_var = 1.0 / (self._sigma_arr ** 2)
        self._XtWX = (self.X.T * self._inv_var) @ self.X
        self._XtWy = (self.X.T * self._inv_var) @ self.y

    @property
    def n_params(self) -> int:
        return self.X.shape[1]

    def __call__(self, theta: np.ndarray) -> float:
        return float(
            heteroskedastic_log_likelihood(theta, self.X, self.y, self._sigma_arr)
            + gaussian_log_prior(theta, self.prior_scale)
        )

    def grad(self, theta: np.ndarray) -> np.ndarray:
        """Analytical gradient of the log-posterior with respect to theta."""
        # d/dtheta of -0.5 * sum w_i (y_i - X_i theta)^2 = X^T W (y - X theta)
        grad_ll = self._XtWy - self._XtWX @ theta
        grad_prior = -theta / (self.prior_scale ** 2)
        return grad_ll + grad_prior

    # Closed-form posterior mean / covariance for Bayesian linear regression.
    # Useful as a sanity-check reference for MCMC results.
    def analytical_posterior(self) -> tuple[np.ndarray, np.ndarray]:
        prior_prec = np.eye(self.n_params) / (self.prior_scale ** 2)
        post_prec = self._XtWX + prior_prec
        cov = np.linalg.inv(post_prec)
        mean = cov @ self._XtWy
        return mean, cov


def make_log_posterior(
    X: np.ndarray,
    y: np.ndarray,
    sigma: Optional[np.ndarray | float] = None,
    prior_scale: float = 1.0,
) -> LinearGaussianPosterior:
    """Convenience constructor used by the inference engine."""
    if sigma is None:
        # Default: assume sigma = std(residuals after OLS), a mild empirical-Bayes heuristic
        beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
        sigma = float(np.std(y - X @ beta_hat) + 1e-6)
    return LinearGaussianPosterior(X=X, y=y, sigma=sigma, prior_scale=prior_scale)
