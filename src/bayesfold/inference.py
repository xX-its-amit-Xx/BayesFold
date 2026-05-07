"""High-level inference pipeline tying together encoding, MCMC, and reporting.

Use :func:`fit_bayesian_model` to go from a tidy ``DataFrame`` of variants
and observations to a fully-summarised posterior, including parameter-level
credible intervals, posterior-predictive distributions, and convergence
diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bayesfold.likelihoods import LinearGaussianPosterior, make_log_posterior
from bayesfold.mcmc import (
    MCMCResult,
    effective_sample_size,
    gelman_rubin,
    run_multichain,
)
from bayesfold.uncertainty import PosteriorPredictive, credible_interval
from bayesfold.utils import MutationEncoder


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class InferenceResult:
    """Bundle posterior samples, encodings, and diagnostics for downstream use."""

    feature_names: List[str]
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    credible_intervals: Tuple[np.ndarray, np.ndarray]
    mcmc: MCMCResult
    rhat: np.ndarray
    ess: np.ndarray
    log_posterior: LinearGaussianPosterior
    encoder: MutationEncoder
    config_snapshot: Dict[str, Any] = field(default_factory=dict)

    @property
    def flat_samples(self) -> np.ndarray:
        return self.mcmc.flat_samples

    def predictive(self) -> PosteriorPredictive:
        """Build a :class:`PosteriorPredictive` from this result."""
        return PosteriorPredictive(
            posterior_samples=self.flat_samples,
            sigma=self.log_posterior._sigma_arr.mean(),  # type: ignore[attr-defined]
        )

    # ------------------------------------------------------------------
    def parameter_table(self, top_k: Optional[int] = None) -> pd.DataFrame:
        """Tidy summary of each parameter's posterior."""
        lo, hi = self.credible_intervals
        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean": self.posterior_mean,
                "std": self.posterior_std,
                "ci_lower": lo,
                "ci_upper": hi,
                "rhat": self.rhat,
                "ess": self.ess,
            }
        )
        df["abs_mean"] = df["mean"].abs()
        df = df.sort_values("abs_mean", ascending=False).drop(columns="abs_mean")
        if top_k is not None:
            df = df.head(top_k)
        return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def fit_bayesian_model(
    df: pd.DataFrame,
    wildtype: str,
    *,
    model: str = "additive_pairwise",
    sampler: str = "metropolis_hastings",
    n_chains: int = 4,
    n_iter: int = 4000,
    burn_in: int = 1000,
    thinning: int = 1,
    proposal_scale: float = 0.05,
    step_size: float = 0.01,
    n_leapfrog: int = 20,
    prior_scale: float = 1.0,
    observation_sigma: Optional[float | np.ndarray] = None,
    seed: int = 0,
    progress: bool = False,
) -> InferenceResult:
    """Fit an additive (+ pairwise) Bayesian fitness model via MCMC.

    Parameters
    ----------
    df
        DataFrame with at least ``variant`` and ``observed_fitness`` columns.
        If ``noise_sigma`` is present and ``observation_sigma`` is ``None``,
        per-variant noise is used.
    wildtype
        Reference sequence relative to which mutations are encoded.
    model
        ``"additive"`` keeps only single-mutation features; ``"additive_pairwise"``
        adds sparse pairwise interactions.
    sampler
        ``"metropolis_hastings"`` or ``"hmc"``.
    """
    if "variant" not in df.columns or "observed_fitness" not in df.columns:
        raise KeyError("df must contain 'variant' and 'observed_fitness' columns")

    include_pairwise = model == "additive_pairwise"
    encoder = MutationEncoder(
        wildtype=wildtype, include_pairwise=include_pairwise
    ).fit(df["variant"].tolist())
    X = encoder.transform(df["variant"].tolist())
    feature_names = list(encoder.feature_names)
    y = df["observed_fitness"].to_numpy()

    if observation_sigma is None and "noise_sigma" in df.columns:
        observation_sigma = df["noise_sigma"].to_numpy()

    log_posterior = make_log_posterior(
        X, y, sigma=observation_sigma, prior_scale=prior_scale
    )

    # Warm-start chains from the closed-form posterior mean. The chains are
    # then re-dispersed with a small Gaussian perturbation in run_multichain,
    # giving honest Gelman-Rubin diagnostics without spending burn-in time
    # walking from random initialisations.
    init_loc, _ = log_posterior.analytical_posterior()
    init_scale = 0.5 * float(np.std(init_loc) + 1e-3)

    mcmc_result = run_multichain(
        log_posterior,
        n_params=X.shape[1],
        sampler=sampler,
        n_chains=n_chains,
        n_iter=n_iter,
        burn_in=burn_in,
        thinning=thinning,
        proposal_scale=proposal_scale,
        step_size=step_size,
        n_leapfrog=n_leapfrog,
        init_loc=init_loc,
        init_scale=init_scale,
        seed=seed,
        progress=progress,
    )

    flat = mcmc_result.flat_samples
    posterior_mean = flat.mean(axis=0)
    posterior_std = flat.std(axis=0)
    ci_lo, ci_hi = credible_interval(flat, level=0.95)

    rhat = gelman_rubin(mcmc_result.samples)
    ess = np.array(
        [effective_sample_size(flat[:, j]) for j in range(flat.shape[1])]
    )

    return InferenceResult(
        feature_names=feature_names,
        posterior_mean=posterior_mean,
        posterior_std=posterior_std,
        credible_intervals=(ci_lo, ci_hi),
        mcmc=mcmc_result,
        rhat=rhat,
        ess=ess,
        log_posterior=log_posterior,
        encoder=encoder,
        config_snapshot={
            "model": model,
            "sampler": sampler,
            "n_chains": n_chains,
            "n_iter": n_iter,
            "burn_in": burn_in,
            "thinning": thinning,
            "prior_scale": prior_scale,
        },
    )
