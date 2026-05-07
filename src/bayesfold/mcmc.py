"""MCMC samplers: Metropolis-Hastings and lightweight Hamiltonian Monte Carlo.

Both samplers operate on any callable ``log_posterior(theta) -> float``.
HMC additionally requires ``log_posterior.grad(theta)`` (provided by
:class:`bayesfold.likelihoods.LinearGaussianPosterior`).

Outputs are arranged as ``(n_chains, n_kept, n_params)`` arrays so that
downstream diagnostics (autocorrelation, Gelman-Rubin) operate naturally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
from tqdm.auto import tqdm

LogProb = Callable[[np.ndarray], float]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class MCMCResult:
    """Container for posterior samples and metadata.

    Attributes
    ----------
    samples
        Array of shape ``(n_chains, n_kept, n_params)``.
    acceptance
        Per-chain acceptance rate (post burn-in).
    burn_in
        Number of samples discarded at the start of each chain.
    thinning
        Thinning factor applied to retained samples.
    sampler
        Identifier of the algorithm used.
    log_probs
        Log-posterior trace of shape ``(n_chains, n_kept)``.
    """

    samples: np.ndarray
    acceptance: np.ndarray
    burn_in: int
    thinning: int
    sampler: str
    log_probs: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def flat_samples(self) -> np.ndarray:
        """Stack all chains into a ``(n_chains * n_kept, n_params)`` array."""
        c, n, p = self.samples.shape
        return self.samples.reshape(c * n, p)

    @property
    def n_chains(self) -> int:
        return self.samples.shape[0]


# ---------------------------------------------------------------------------
# Metropolis-Hastings
# ---------------------------------------------------------------------------
def metropolis_hastings(
    log_posterior: LogProb,
    init: np.ndarray,
    n_iter: int = 4000,
    burn_in: int = 1000,
    thinning: int = 1,
    proposal_scale: float = 0.05,
    rng: Optional[np.random.Generator] = None,
    progress: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Run a single-chain random-walk Metropolis sampler.

    Returns the kept samples (post burn-in / thinning), the acceptance rate,
    and the log-posterior trace at retained samples.
    """
    rng = rng if rng is not None else np.random.default_rng()
    theta = np.asarray(init, dtype=np.float64).copy()
    log_p = log_posterior(theta)

    samples: List[np.ndarray] = []
    log_ps: List[float] = []
    n_accept = 0
    n_proposals = 0
    iterator = range(n_iter)
    if progress:
        iterator = tqdm(iterator, desc="MH", leave=False)

    for t in iterator:
        proposal = theta + rng.normal(0.0, proposal_scale, size=theta.shape)
        log_p_new = log_posterior(proposal)
        log_ratio = log_p_new - log_p
        if np.log(rng.uniform()) < log_ratio:
            theta = proposal
            log_p = log_p_new
            if t >= burn_in:
                n_accept += 1
        if t >= burn_in:
            n_proposals += 1
            if (t - burn_in) % thinning == 0:
                samples.append(theta.copy())
                log_ps.append(log_p)

    acceptance = n_accept / max(n_proposals, 1)
    return np.array(samples), float(acceptance), np.array(log_ps)


# ---------------------------------------------------------------------------
# Hamiltonian Monte Carlo (with leapfrog integrator)
# ---------------------------------------------------------------------------
def hmc(
    log_posterior: LogProb,
    init: np.ndarray,
    n_iter: int = 2000,
    burn_in: int = 500,
    thinning: int = 1,
    step_size: float = 0.01,
    n_leapfrog: int = 20,
    rng: Optional[np.random.Generator] = None,
    progress: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Lightweight HMC sampler.

    ``log_posterior`` must expose a ``.grad(theta)`` method returning the
    gradient of the log-posterior. The momentum is sampled from a unit
    Gaussian and a standard leapfrog integrator is used.
    """
    if not hasattr(log_posterior, "grad"):
        raise AttributeError(
            "HMC requires a log_posterior with a .grad(theta) method."
        )
    rng = rng if rng is not None else np.random.default_rng()
    theta = np.asarray(init, dtype=np.float64).copy()
    log_p = log_posterior(theta)

    samples: List[np.ndarray] = []
    log_ps: List[float] = []
    n_accept = 0
    n_proposals = 0

    iterator = range(n_iter)
    if progress:
        iterator = tqdm(iterator, desc="HMC", leave=False)

    for t in iterator:
        p0 = rng.normal(0.0, 1.0, size=theta.shape)
        p = p0.copy()
        q = theta.copy()
        # Leapfrog integration. We negate the gradient because in HMC
        # the Hamiltonian is H = -log_posterior(q) + 0.5 * p^T p,
        # so dq/dt = p and dp/dt = grad(log_posterior).
        p = p + 0.5 * step_size * log_posterior.grad(q)  # type: ignore[attr-defined]
        for i in range(n_leapfrog):
            q = q + step_size * p
            if i != n_leapfrog - 1:
                p = p + step_size * log_posterior.grad(q)  # type: ignore[attr-defined]
        p = p + 0.5 * step_size * log_posterior.grad(q)  # type: ignore[attr-defined]
        p = -p  # reverse momentum for symmetry

        log_p_new = log_posterior(q)
        H_old = -log_p + 0.5 * np.dot(p0, p0)
        H_new = -log_p_new + 0.5 * np.dot(p, p)
        log_alpha = H_old - H_new

        if np.log(rng.uniform()) < log_alpha:
            theta = q
            log_p = log_p_new
            if t >= burn_in:
                n_accept += 1

        if t >= burn_in:
            n_proposals += 1
            if (t - burn_in) % thinning == 0:
                samples.append(theta.copy())
                log_ps.append(log_p)

    acceptance = n_accept / max(n_proposals, 1)
    return np.array(samples), float(acceptance), np.array(log_ps)


# ---------------------------------------------------------------------------
# Multi-chain wrapper
# ---------------------------------------------------------------------------
def run_multichain(
    log_posterior: LogProb,
    n_params: int,
    sampler: str = "metropolis_hastings",
    n_chains: int = 4,
    n_iter: int = 4000,
    burn_in: int = 1000,
    thinning: int = 1,
    proposal_scale: float = 0.05,
    step_size: float = 0.01,
    n_leapfrog: int = 20,
    init_scale: float = 0.1,
    init_loc: Optional[np.ndarray] = None,
    seed: int = 0,
    progress: bool = False,
) -> MCMCResult:
    """Launch multiple chains with overdispersed initialisations.

    Chains are initialised at ``init_loc + N(0, init_scale)`` so that they
    are dispersed (a prerequisite for honest Gelman-Rubin diagnostics) but
    still start within the high-probability region of the target. When
    ``init_loc`` is None, the origin is used.
    """
    rng = np.random.default_rng(seed)
    chain_rngs: Sequence[np.random.Generator] = [
        np.random.default_rng(rng.integers(0, 2**31 - 1)) for _ in range(n_chains)
    ]

    if init_loc is None:
        init_loc = np.zeros(n_params)

    chain_samples: List[np.ndarray] = []
    chain_acc: List[float] = []
    chain_lp: List[np.ndarray] = []

    for c in range(n_chains):
        init = init_loc + chain_rngs[c].normal(0.0, init_scale, size=n_params)
        if sampler == "metropolis_hastings":
            s, a, lp = metropolis_hastings(
                log_posterior,
                init=init,
                n_iter=n_iter,
                burn_in=burn_in,
                thinning=thinning,
                proposal_scale=proposal_scale,
                rng=chain_rngs[c],
                progress=progress,
            )
        elif sampler == "hmc":
            s, a, lp = hmc(
                log_posterior,
                init=init,
                n_iter=n_iter,
                burn_in=burn_in,
                thinning=thinning,
                step_size=step_size,
                n_leapfrog=n_leapfrog,
                rng=chain_rngs[c],
                progress=progress,
            )
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
        chain_samples.append(s)
        chain_acc.append(a)
        chain_lp.append(lp)

    return MCMCResult(
        samples=np.stack(chain_samples, axis=0),
        acceptance=np.array(chain_acc),
        burn_in=burn_in,
        thinning=thinning,
        sampler=sampler,
        log_probs=np.stack(chain_lp, axis=0),
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def autocorrelation(x: np.ndarray, max_lag: int = 100) -> np.ndarray:
    """Empirical autocorrelation function for a 1-D sample chain."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    var = np.dot(x, x) / x.shape[0]
    if var == 0:
        return np.zeros(max_lag + 1)
    n = x.shape[0]
    max_lag = min(max_lag, n - 1)
    acf = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        acf[lag] = np.dot(x[: n - lag], x[lag:]) / ((n - lag) * var)
    return acf


def effective_sample_size(samples: np.ndarray, max_lag: int = 200) -> float:
    """Approximate ESS using the initial-positive-sequence estimator."""
    rho = autocorrelation(samples, max_lag=max_lag)
    # Sum positive autocorrelations until the first negative pair sum.
    s = 0.0
    for k in range(1, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0:
            break
        s += pair
    tau = 1.0 + 2.0 * s
    return float(samples.shape[0] / max(tau, 1.0))


def gelman_rubin(samples: np.ndarray) -> np.ndarray:
    """Gelman-Rubin potential scale reduction factor (R-hat) per parameter.

    Parameters
    ----------
    samples
        Array of shape ``(n_chains, n_iter, n_params)``.

    Returns
    -------
    rhat
        Array of length ``n_params``.
    """
    if samples.ndim != 3:
        raise ValueError("samples must have shape (n_chains, n_iter, n_params)")
    m, n, p = samples.shape
    if m < 2:
        return np.full(p, np.nan)
    chain_means = samples.mean(axis=1)              # (m, p)
    chain_vars = samples.var(axis=1, ddof=1)        # (m, p)
    overall_mean = chain_means.mean(axis=0)         # (p,)
    B = n * np.var(chain_means, axis=0, ddof=1)
    W = chain_vars.mean(axis=0)
    var_hat = (1.0 - 1.0 / n) * W + B / n
    rhat = np.sqrt(var_hat / np.where(W > 0, W, np.nan))
    return rhat
