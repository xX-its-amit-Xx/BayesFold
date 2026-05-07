"""BayesFold: Bayesian inference for protein sequence-function landscapes.

The package is organized around five conceptual layers:

* :mod:`bayesfold.simulator`     - synthetic biology / fitness landscape generation
* :mod:`bayesfold.likelihoods`   - probabilistic observation models
* :mod:`bayesfold.mcmc`          - Metropolis-Hastings and HMC samplers
* :mod:`bayesfold.models`        - additive / pairwise / baseline regressors
* :mod:`bayesfold.inference`     - high-level inference pipelines
* :mod:`bayesfold.uncertainty`   - credible intervals, posterior predictives
* :mod:`bayesfold.visualization` - plotting suite
* :mod:`bayesfold.metrics`       - regression and calibration metrics
* :mod:`bayesfold.utils`         - configuration, seeding, encoding helpers
"""

from bayesfold import (
    inference,
    likelihoods,
    mcmc,
    metrics,
    models,
    simulator,
    uncertainty,
    utils,
    visualization,
)

__all__ = [
    "inference",
    "likelihoods",
    "mcmc",
    "metrics",
    "models",
    "simulator",
    "uncertainty",
    "utils",
    "visualization",
]

__version__ = "0.1.0"
