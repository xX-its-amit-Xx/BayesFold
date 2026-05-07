"""Deterministic and Bayesian regressors used as baselines and reference fits.

The Bayesian linear regression with conjugate Gaussian prior has a
closed-form posterior, which is invaluable as a sanity-check against MCMC
output. The neural-network baseline is an intentionally small MLP — large
enough to flex non-linearly but small enough to train on CPU in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.linear_model import Ridge

try:
    import torch
    from torch import nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Closed-form Bayesian linear regression
# ---------------------------------------------------------------------------
@dataclass
class BayesianLinearRegression:
    """Conjugate Gaussian-prior Bayesian linear regression.

    Provides an exact reference posterior for the additive / pairwise model
    used elsewhere in the framework.
    """

    prior_scale: float = 1.0
    noise_sigma: Optional[float] = None  # if None, estimated via residuals
    posterior_mean: Optional[np.ndarray] = None
    posterior_cov: Optional[np.ndarray] = None
    _sigma: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray,
            sigma: Optional[np.ndarray | float] = None) -> "BayesianLinearRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if sigma is None:
            sigma = self.noise_sigma
        if sigma is None:
            beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
            sigma = float(np.std(y - X @ beta_hat) + 1e-6)
        if np.ndim(sigma) == 0:
            inv_var = np.full(y.shape[0], 1.0 / (float(sigma) ** 2))
            self._sigma = float(sigma)
        else:
            inv_var = 1.0 / (np.asarray(sigma) ** 2)
            self._sigma = float(np.mean(sigma))

        prior_prec = np.eye(X.shape[1]) / (self.prior_scale ** 2)
        post_prec = (X.T * inv_var) @ X + prior_prec
        self.posterior_cov = np.linalg.inv(post_prec)
        self.posterior_mean = self.posterior_cov @ ((X.T * inv_var) @ y)
        return self

    def predict(
        self, X: np.ndarray, return_std: bool = False
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        if self.posterior_mean is None or self.posterior_cov is None:
            raise RuntimeError("Model has not been fit().")
        mean = X @ self.posterior_mean
        if not return_std:
            return mean
        epi = np.sqrt(np.einsum("ij,jk,ik->i", X, self.posterior_cov, X))
        std = np.sqrt(epi ** 2 + self._sigma ** 2)
        return mean, std


# ---------------------------------------------------------------------------
# Ridge regression baseline
# ---------------------------------------------------------------------------
@dataclass
class RidgeBaseline:
    """Thin wrapper around scikit-learn Ridge for benchmarking parity."""

    alpha: float = 1.0
    model: Optional[Ridge] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeBaseline":
        self.model = Ridge(alpha=self.alpha, fit_intercept=False)
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fit().")
        return self.model.predict(X)


# ---------------------------------------------------------------------------
# Shallow neural-network baseline
# ---------------------------------------------------------------------------
if _HAS_TORCH:

    class _MLP(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, n_layers: int):
            super().__init__()
            layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
            for _ in range(n_layers - 1):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
            layers.append(nn.Linear(hidden_dim, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
            return self.net(x).squeeze(-1)


@dataclass
class NeuralNetBaseline:
    """Tiny MLP trained with Adam — included to contrast with Bayesian fits."""

    hidden_dim: int = 64
    n_layers: int = 2
    epochs: int = 200
    lr: float = 5e-3
    weight_decay: float = 1e-4
    seed: int = 0
    model: Optional["_MLP"] = None
    _input_dim: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NeuralNetBaseline":
        if not _HAS_TORCH:  # pragma: no cover
            raise RuntimeError("PyTorch is required for NeuralNetBaseline.")
        torch.manual_seed(self.seed)
        self._input_dim = X.shape[1]
        self.model = _MLP(self._input_dim, self.hidden_dim, self.n_layers)
        opt = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self.model(Xt)
            loss = ((pred - yt) ** 2).mean()
            loss.backward()
            opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fit().")
        with torch.no_grad():
            return self.model(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
