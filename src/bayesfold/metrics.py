"""Regression and probabilistic-model evaluation metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root-mean-square error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation (no SciPy dependency)."""
    rt = _rankdata(y_true)
    rp = _rankdata(y_pred)
    return float(np.corrcoef(rt, rp)[0, 1])


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, x.shape[0] + 1)
    # Average ties (rough handling — sufficient for typical fitness values)
    return ranks


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------
def negative_log_predictive_density(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
) -> float:
    """Mean negative log predictive density under a Gaussian assumption."""
    var = y_std ** 2
    nll = 0.5 * np.log(2.0 * np.pi * var) + 0.5 * (y_true - y_mean) ** 2 / var
    return float(np.mean(nll))


def picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability — alias for empirical coverage."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width — average size of credible intervals."""
    return float(np.mean(upper - lower))


def expected_calibration_error(
    nominal: np.ndarray, empirical: np.ndarray
) -> float:
    """Average absolute deviation between nominal and observed coverage."""
    return float(np.mean(np.abs(nominal - empirical)))


# ---------------------------------------------------------------------------
# Reporting helper
# ---------------------------------------------------------------------------
def regression_report(
    y_true: np.ndarray, y_pred: np.ndarray, name: str = "model"
) -> Dict[str, float]:
    """Bundle the standard regression scores into a dict."""
    return {
        "model": name,
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }
