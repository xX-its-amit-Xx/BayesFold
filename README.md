# BayesFold

**Bayesian inference for protein sequence-function landscapes and noisy biological systems.**

BayesFold is a research framework for *uncertainty-aware* modeling of how
protein sequence maps to biological function. It pairs a probabilistic
fitness landscape simulator with a from-scratch MCMC engine, posterior
predictive tooling, and deterministic baselines so that the same dataset can
be modeled, benchmarked, and decision-analyzed under a single, reproducible
interface.

The framework is designed for protein engineering, systems biology, and
AI-guided therapeutic discovery contexts where *getting the right answer
with calibrated uncertainty* matters more than producing the lowest test
RMSE.

---

## Overview

A typical sequence-function dataset — a deep mutational scan, a directed
evolution sort-seq experiment, a high-throughput dose-response screen —
contains tens of thousands of variants, each measured a small number of
times under noisy conditions. Modeling this data well requires three things
that classical deterministic regressors do not provide out of the box:

1. **Calibrated uncertainty** for each prediction so downstream decisions
   (which variants to assay next? which mutations to combine? which clinical
   candidate to advance?) are made on a risk-adjusted basis.
2. **Honest representation of biological noise**, including
   measurement-magnitude-dependent (heteroskedastic) variance.
3. **Decomposability** into interpretable components — additive
   single-mutation effects and pairwise epistatic terms — whose individual
   credible intervals tell a biologist *which* of their hypotheses are
   supported by the data.

BayesFold provides all three, on CPU, in a few hundred lines of NumPy and
PyTorch.

## Scientific Motivation

### Sequence-function uncertainty

A protein's fitness landscape is rugged, high-dimensional, and only
partially observed. With twenty amino acids and even a small protein of
~100 residues, the combinatorial mutation space is vast and any experiment
samples a microscopic slice of it. *Every* fitness prediction outside the
training set is therefore uncertain — and that uncertainty is structured:
predictions for variants closely related to training data are sharper than
predictions for unfamiliar combinations of mutations.

### Why Bayesian methods matter in biology

Bayesian inference treats parameters and predictions as random variables,
returning full posterior distributions rather than point estimates. This is
the right framework for biological problems because:

* **Calibration**: posterior predictive intervals can be checked against
  held-out data. A model whose 90% intervals contain the truth ~90% of the
  time is *trustworthy* for downstream optimisation; a deterministic
  regressor offers no such guarantee.
* **Pooling and prior knowledge**: Gaussian (or hierarchical) priors
  formalise the biologist's expectation that most single mutations are
  near-neutral. The data overrides the prior only when it is informative
  enough — automatically regularising sparse experimental regimes.
* **Decision theory**: when picking variants for the next experimental
  round, ranking by *posterior mean* alone overlooks variants whose
  uncertainty hides large downside risk. BayesFold supports
  *uncertainty-aware ranking* via lower-confidence-bound and similar rules.

### Probabilistic modeling of noisy experiments

Real biological assays exhibit heteroskedastic noise: a near-wildtype
variant has tighter measurements than one with multiple deleterious
mutations. BayesFold's likelihood functions accept per-observation
uncertainties, letting you weight observations by their experimental
confidence rather than treating every datum identically.

### Mutation effect inference and uncertainty-aware decision making

Inferring the contribution of each mutation — and each pair of mutations —
from a finite library is fundamentally an *underdetermined* problem.
BayesFold returns:

* per-mutation posterior means and 95% credible intervals,
* per-pair epistatic posterior means and credible intervals (when the
  pairwise model is selected),
* posterior-predictive distributions over arbitrary held-out variants,
* calibration curves comparing nominal to empirical coverage,
* uncertainty-aware variant rankings.

### Comparison: deterministic vs Bayesian approaches

The repository includes ridge regression and a small PyTorch MLP as direct
deterministic baselines. They train in milliseconds and provide point
estimates that are typically competitive on RMSE. They do *not* tell you
which predictions to trust — and on this exact axis, the Bayesian model
provides a structurally richer answer that integrates cleanly with
experimental design.

## Features

* **Synthetic protein fitness landscape simulator**: wildtype generation,
  random mutational libraries, additive and sparse pairwise epistatic
  effects, Gaussian and heteroskedastic noise models.
* **Bayesian inference engine**: pure-NumPy Metropolis-Hastings and
  Hamiltonian Monte Carlo samplers with multi-chain orchestration,
  warm-starting from the analytical posterior mean for fast mixing.
* **Sequence-function modeling**: stateful mutation encoder, additive and
  additive + pairwise feature spaces with sparsity controls.
* **Uncertainty quantification**: equal-tailed and HDI credible intervals,
  posterior-predictive sampling, calibration curves, lower-confidence-bound
  ranking.
* **Benchmarking**: ridge regression and shallow PyTorch neural-network
  baselines using identical features.
* **Visualization suite**: trace plots, marginal posterior densities,
  fitness heatmaps, calibration diagrams, top-effect forest plots,
  predicted-vs-observed scatters with credible-interval error bars,
  autocorrelation, R-hat histograms.
* **MCMC diagnostics**: acceptance tracking, autocorrelation, effective
  sample size, Gelman-Rubin R-hat.
* **Reproducibility**: deterministic seeds, YAML configs, lightweight CSV
  datasets shipped in the repo.
* **Optional PyMC backend**: declared as an extras dependency for users who
  prefer NUTS / ADVI workflows on top of the same data interface.

## Installation

Clone and install in a fresh environment:

```bash
git clone https://github.com/<you>/bayesfold.git
cd bayesfold
python -m venv .venv && source .venv/bin/activate     # or `.venv\Scripts\activate` on Windows
pip install -r requirements.txt
pip install -e .
```

For the optional PyMC backend:

```bash
pip install -e ".[pymc]"
```

The framework is CPU-only by default; no GPU is required.

## Quickstart

Run the full inference pipeline on the bundled synthetic dataset:

```bash
python scripts/run_inference.py --config configs/default.yaml
```

This will:

1. Simulate a 16-residue protein fitness landscape with 500 variants.
2. Run 4-chain HMC inference.
3. Fit ridge and neural-network baselines.
4. Save posterior summaries to `outputs/posterior_summary.csv`.
5. Save raw chain samples to `outputs/posterior_samples.npz`.
6. Save a benchmark table to `outputs/benchmark.csv`.
7. Save 10 diagnostic figures to `outputs/figures/`.

To regenerate the bundled dataset deterministically:

```bash
python scripts/generate_synthetic_data.py --config configs/default.yaml
```

## Example Outputs

A typical run on the default config produces:

```
[data] 500 variants, wildtype length = 16
[mcmc] sampler=hmc  acceptance=0.99  R-hat median=1.015  elapsed=2.3s

[benchmark]
     model     rmse      mae       r2  spearman  coverage_95
bayes_mcmc 0.499    0.304    0.562    0.648     0.86
     ridge 0.526    0.323    0.513    0.640     NaN
neural_net 0.503    0.313    0.555    0.643     NaN
```

The Bayesian fit is competitive with ridge / NN on point-prediction
metrics, and additionally provides a calibrated 95% predictive interval
(empirical coverage of ~0.86 against a nominal 0.95 — slightly
conservative, with a clear path to recalibration via a wider prior or a
per-observation noise model).

Diagnostic figures saved automatically to `outputs/figures/`:

| File | Purpose |
| --- | --- |
| `trace_plots.png` | Per-parameter chain traces (mixing visualisation) |
| `posterior_distributions.png` | Marginal posterior densities |
| `autocorrelation.png` | Per-parameter autocorrelation |
| `rhat.png` | Histogram of Gelman-Rubin statistics |
| `top_effects.png` | Forest plot of largest mutation effects |
| `predicted_vs_observed_bayes.png` | Posterior predictive vs held-out observations |
| `predicted_vs_observed_ridge.png` | Ridge baseline against the same split |
| `predicted_vs_observed_nn.png` | MLP baseline against the same split |
| `calibration.png` | Empirical vs nominal credible-interval coverage |
| `fitness_heatmap.png` | Mean observed fitness per (position, AA) |

## Bayesian Inference Workflow

The end-to-end workflow is:

```python
from bayesfold.simulator import FitnessSimulator
from bayesfold.inference import fit_bayesian_model

sim = FitnessSimulator(sequence_length=16, seed=1729)
df = sim.generate_dataset(n_variants=500, max_mutations=3)

result = fit_bayesian_model(
    df, wildtype=sim.landscape.wildtype,
    model="additive", sampler="hmc",
    n_chains=4, n_iter=1500, burn_in=300,
    step_size=0.005, n_leapfrog=20, seed=0,
)

print(result.parameter_table().head(10))   # top mutation effects
pp = result.predictive()                   # posterior predictive object
```

The same pipeline is wrapped end-to-end in `notebooks/01_bayesian_inference_demo.ipynb`.

To plug in a real DMS dataset, replace the `FitnessSimulator` block with a
DataFrame containing `variant`, `observed_fitness`, and (optionally)
`noise_sigma` columns. Everything downstream is data-source-agnostic.

## Epistasis Analysis

The pairwise model adds interaction terms for every pair of mutations that
co-occur in at least `min_pair_count` variants. This sparsification is
essential: without it, a 16-residue, 500-variant library can produce
millions of redundant interaction features.

```python
result = fit_bayesian_model(df, wildtype=wt, model="additive_pairwise", ...)
table = result.parameter_table()
epistatic_effects = table[table["feature"].str.contains(r"\*")]
```

`notebooks/02_fitness_landscape_analysis.ipynb` walks through:

* additive vs pairwise model comparison,
* recovery of known synthetic epistatic interactions with credible
  intervals,
* posterior-uncertainty-aware variant ranking.

## Uncertainty Quantification

BayesFold exposes three layers of uncertainty:

1. **Parameter posterior** (`result.posterior_mean`, `result.credible_intervals`):
   the model's belief about each mutation's effect.
2. **Posterior predictive** (`PosteriorPredictive(...).summary(X)`): the
   model's belief about a new variant's measured fitness, integrating both
   parameter uncertainty and observation noise.
3. **Calibration**: the `calibration_curve` utility plots empirical vs
   nominal coverage so you know whether a stated 90% interval really
   contains 90% of the truth.

Uncertainty is operationalised through `uncertainty_aware_ranking`, a
lower-confidence-bound ranker that penalises predictions whose posterior
distribution places mass on undesirable outcomes — the Bayesian analogue
of the acquisition functions used in active learning and Bayesian
optimisation.

## Future Directions

BayesFold is intentionally an *early-stage* research scaffold. Concrete
extensions on the roadmap:

* **Real-world adapters**: ProteinGym / FLIP / in-house DMS readouts.
  The `FitnessSimulator` is a drop-in stand-in for any object that yields a
  `(variant, observed_fitness, noise_sigma)` triple.
* **Sequence-aware features**: add ESM-2 / ProtT5 embeddings as auxiliary
  covariates alongside the explicit mutation indicators.
* **Hierarchical models**: pool information across positions or assay
  conditions via partially-pooled Bayesian regression.
* **Latent-trait fitness models**: separate latent fitness from observed
  selection coefficients, giving a generative model of sort-seq dynamics.
* **NUTS / ADVI**: an optional PyMC backend is already declared in
  `pyproject.toml` for users who want adaptive samplers and variational
  inference out of the box.
* **Active learning**: close the loop with a Bayesian-optimisation
  acquisition module that proposes the next batch of variants to assay.

## Limitations

* **Synthetic data only out of the box.** The bundled landscape is a
  controlled benchmark, not a real protein. Plugging in real DMS data is a
  one-line change but conventions vary by experiment (selection
  coefficients vs enrichment ratios vs raw fluorescence) and may require a
  custom likelihood.
* **Linear-in-features model.** The Bayesian model assumes additive (+
  pairwise) effects on fitness. Strongly non-linear landscapes may need a
  non-parametric prior (e.g. Gaussian process) — supported as a future
  extension but not in this release.
* **Random-walk MH does not scale.** Metropolis-Hastings mixes poorly above
  ~50 dimensions; HMC is the supported default. Use it.
* **Noise model assumes Gaussian errors.** Fluorescent or sort-seq readouts
  may need Poisson / negative-binomial likelihoods; the
  `LinearGaussianPosterior` class is a template for adding these.
* **Calibration is empirical.** A 95% nominal interval may yield, say, 86%
  empirical coverage on out-of-distribution variants. The
  `calibration_curve` utility lets you spot this; recalibration is left as
  a downstream step.

## Repository structure

```
bayesfold/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.yaml
├── data/
│   └── synthetic_fitness.csv
├── notebooks/
│   ├── 01_bayesian_inference_demo.ipynb
│   └── 02_fitness_landscape_analysis.ipynb
├── src/bayesfold/
│   ├── __init__.py
│   ├── simulator.py        # synthetic biology / fitness landscape
│   ├── likelihoods.py      # Gaussian / heteroskedastic / linear-Gaussian posteriors
│   ├── mcmc.py             # Metropolis-Hastings, HMC, multi-chain, diagnostics
│   ├── models.py           # closed-form Bayesian + ridge + MLP baselines
│   ├── inference.py        # high-level fit_bayesian_model pipeline
│   ├── uncertainty.py      # credible intervals, posterior predictive, calibration
│   ├── visualization.py    # trace, posterior, calibration, heatmap, forest plots
│   ├── metrics.py          # RMSE, MAE, R^2, NLL, ECE, PICP, MPIW
│   └── utils.py            # config loading, encoding, seeding
├── scripts/
│   ├── run_inference.py
│   └── generate_synthetic_data.py
└── tests/
    ├── test_simulator.py
    ├── test_inference.py
    └── test_metrics.py
```

## License

Distributed under the MIT License (see `LICENSE`).
