"""Tests for the Bayesian inference pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from bayesfold.inference import fit_bayesian_model
from bayesfold.likelihoods import LinearGaussianPosterior, make_log_posterior
from bayesfold.mcmc import gelman_rubin, hmc, metropolis_hastings, run_multichain
from bayesfold.simulator import FitnessSimulator


# ---------------------------------------------------------------------------
# Likelihoods / posteriors
# ---------------------------------------------------------------------------
def test_linear_gaussian_posterior_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    beta = rng.normal(size=4)
    y = X @ beta + rng.normal(0, 0.1, size=50)
    post = LinearGaussianPosterior(X=X, y=y, sigma=0.1, prior_scale=1.0)

    theta = rng.normal(size=4)
    g_analytic = post.grad(theta)
    g_numeric = np.zeros_like(theta)
    eps = 1e-5
    for i in range(theta.shape[0]):
        t_plus = theta.copy(); t_plus[i] += eps
        t_minus = theta.copy(); t_minus[i] -= eps
        g_numeric[i] = (post(t_plus) - post(t_minus)) / (2 * eps)
    np.testing.assert_allclose(g_analytic, g_numeric, rtol=1e-3, atol=1e-4)


def test_analytical_posterior_mean_close_to_ols_for_weak_prior():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    beta = np.array([1.0, -0.5, 2.0])
    y = X @ beta + rng.normal(0, 0.05, size=200)
    post = LinearGaussianPosterior(X=X, y=y, sigma=0.05, prior_scale=10.0)
    mean, _ = post.analytical_posterior()
    np.testing.assert_allclose(mean, beta, atol=0.05)


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------
def test_metropolis_hastings_recovers_posterior_mean():
    rng = np.random.default_rng(2)
    n = 120
    X = rng.normal(size=(n, 3))
    beta = np.array([0.5, -1.0, 2.0])
    sigma = 0.5
    y = X @ beta + rng.normal(0, sigma, size=n)
    post = make_log_posterior(X, y, sigma=sigma, prior_scale=5.0)

    samples, acc, _ = metropolis_hastings(
        post, init=beta + 0.1 * rng.normal(size=3),
        n_iter=6000, burn_in=2000, thinning=2,
        proposal_scale=0.03, rng=rng,
    )
    np.testing.assert_allclose(samples.mean(axis=0), beta, atol=0.15)
    assert 0.05 < acc < 0.9


def test_hmc_recovers_posterior_mean():
    rng = np.random.default_rng(3)
    n = 120
    X = rng.normal(size=(n, 3))
    beta = np.array([1.0, 0.3, -0.7])
    sigma = 0.5
    y = X @ beta + rng.normal(0, sigma, size=n)
    post = make_log_posterior(X, y, sigma=sigma, prior_scale=5.0)

    # Step size scaled to the curvature of the posterior (~ sigma / sqrt(n)).
    samples, acc, _ = hmc(
        post, init=beta + 0.1 * rng.normal(size=3),
        n_iter=800, burn_in=200, thinning=1,
        step_size=0.005, n_leapfrog=20, rng=rng,
    )
    np.testing.assert_allclose(samples.mean(axis=0), beta, atol=0.2)
    assert acc > 0.3


def test_multichain_gelman_rubin_close_to_one():
    rng = np.random.default_rng(4)
    n = 150
    X = rng.normal(size=(n, 3))
    beta = np.array([0.5, -0.2, 1.0])
    sigma = 0.5
    y = X @ beta + rng.normal(0, sigma, size=n)
    post = make_log_posterior(X, y, sigma=sigma, prior_scale=5.0)

    result = run_multichain(
        post, n_params=3, sampler="metropolis_hastings",
        n_chains=4, n_iter=4000, burn_in=1500, thinning=2,
        proposal_scale=0.04, init_scale=0.3, seed=5,
    )
    rhat = gelman_rubin(result.samples)
    assert np.all(rhat < 1.2)


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sampler", ["metropolis_hastings", "hmc"])
def test_fit_bayesian_model_runs_end_to_end(sampler):
    sim = FitnessSimulator(
        sequence_length=8,
        epistasis_fraction=0.0,
        noise_model="gaussian",
        noise_sigma=0.2,
        additive_effect_scale=0.5,
        seed=9,
    )
    df = sim.generate_dataset(n_variants=200, max_mutations=2)
    result = fit_bayesian_model(
        df, wildtype=sim.landscape.wildtype,
        model="additive", sampler=sampler,
        n_chains=2, n_iter=600, burn_in=150, thinning=1,
        proposal_scale=0.05, step_size=0.005, n_leapfrog=15,
        prior_scale=1.0, seed=9,
    )
    assert result.posterior_mean.shape[0] == len(result.feature_names)
    assert result.mcmc.samples.shape[0] == 2
    # Predictive correlation with observation should be strongly positive.
    pp = result.predictive()
    from bayesfold.utils import mutation_design_matrix
    X, _ = mutation_design_matrix(df["variant"].tolist(),
                                  wt=sim.landscape.wildtype)
    pred = pp.summary(X)["mean"]
    rho = np.corrcoef(pred, df["observed_fitness"])[0, 1]
    assert rho > 0.4
