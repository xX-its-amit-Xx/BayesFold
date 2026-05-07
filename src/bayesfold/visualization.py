"""Plotting helpers for posterior, fitness landscape, and diagnostic figures.

Each function returns the underlying ``matplotlib.figure.Figure`` so that the
caller can decide whether to save, display, or further annotate the figure.
Seaborn is used for nicer defaults but no styling is hard-coded — users
remain free to override rcParams.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bayesfold.mcmc import MCMCResult, autocorrelation
from bayesfold.uncertainty import calibration_curve, credible_interval

sns.set_theme(context="notebook", style="whitegrid", palette="muted")


# ---------------------------------------------------------------------------
# Trace and diagnostic plots
# ---------------------------------------------------------------------------
def plot_traces(
    mcmc: MCMCResult,
    feature_names: Sequence[str],
    indices: Optional[Sequence[int]] = None,
    max_panels: int = 6,
) -> plt.Figure:
    """Plot MCMC traces for the selected (or top-variance) parameters."""
    flat = mcmc.flat_samples
    if indices is None:
        var = flat.var(axis=0)
        indices = list(np.argsort(-var)[:max_panels])
    indices = list(indices)

    n = len(indices)
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.6 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, idx in zip(axes, indices):
        for c in range(mcmc.n_chains):
            ax.plot(mcmc.samples[c, :, idx], alpha=0.7, linewidth=0.8,
                    label=f"chain {c}")
        ax.set_ylabel(feature_names[idx], fontsize=9)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Iteration (post burn-in, post thinning)")
    axes[0].legend(loc="upper right", fontsize=7, ncol=mcmc.n_chains)
    fig.suptitle("MCMC trace plots", fontsize=12)
    fig.tight_layout()
    return fig


def plot_posterior_distributions(
    samples: np.ndarray,
    feature_names: Sequence[str],
    indices: Optional[Sequence[int]] = None,
    max_panels: int = 6,
    truth: Optional[np.ndarray] = None,
) -> plt.Figure:
    """Plot kernel-density estimates of the marginal posterior distributions."""
    if indices is None:
        var = samples.var(axis=0)
        indices = list(np.argsort(-var)[:max_panels])
    indices = list(indices)

    n = len(indices)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows))
    axes_flat: List[plt.Axes] = np.atleast_1d(axes).ravel().tolist()

    for ax, idx in zip(axes_flat, indices):
        sns.kdeplot(samples[:, idx], ax=ax, fill=True, alpha=0.4)
        lo, hi = np.quantile(samples[:, idx], [0.025, 0.975])
        ax.axvspan(lo, hi, alpha=0.15, color="C1",
                   label="95% credible interval")
        ax.axvline(samples[:, idx].mean(), color="C1", linestyle="--",
                   label="posterior mean")
        if truth is not None:
            ax.axvline(truth[idx], color="black", linestyle=":",
                       label="ground truth")
        ax.set_title(feature_names[idx], fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes_flat[len(indices):]:
        ax.set_visible(False)
    axes_flat[0].legend(fontsize=7)
    fig.suptitle("Marginal posteriors", fontsize=12)
    fig.tight_layout()
    return fig


def plot_autocorrelation(
    mcmc: MCMCResult,
    feature_names: Sequence[str],
    indices: Optional[Sequence[int]] = None,
    max_lag: int = 60,
) -> plt.Figure:
    """Plot autocorrelation functions for selected parameters."""
    flat = mcmc.flat_samples
    if indices is None:
        var = flat.var(axis=0)
        indices = list(np.argsort(-var)[:6])
    fig, ax = plt.subplots(figsize=(7, 4))
    for idx in indices:
        acf = autocorrelation(flat[:, idx], max_lag=max_lag)
        ax.plot(acf, label=feature_names[idx])
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("MCMC autocorrelation by parameter")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_rhat(rhat: np.ndarray) -> plt.Figure:
    """Histogram of Gelman-Rubin R-hat values across parameters."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(rhat, bins=30, edgecolor="white")
    ax.axvline(1.0, color="C2", linestyle="--", label="ideal R-hat = 1.0")
    ax.axvline(1.1, color="C3", linestyle=":",
               label="convergence threshold (1.1)")
    ax.set_xlabel("R-hat")
    ax.set_ylabel("# parameters")
    ax.set_title("Gelman-Rubin convergence diagnostic")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Fit-quality plots
# ---------------------------------------------------------------------------
def plot_predicted_vs_observed(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray] = None,
    title: str = "Predicted vs observed",
) -> plt.Figure:
    """Predicted vs observed scatter, optionally with error bars."""
    fig, ax = plt.subplots(figsize=(5, 5))
    if y_std is not None:
        ax.errorbar(
            y_true, y_pred, yerr=1.96 * y_std,
            fmt="o", ecolor="lightgray", elinewidth=1,
            markersize=4, alpha=0.7,
        )
    else:
        ax.scatter(y_true, y_pred, s=20, alpha=0.75)
    lim = [
        min(y_true.min(), y_pred.min()) - 0.2,
        max(y_true.max(), y_pred.max()) + 0.2,
    ]
    ax.plot(lim, lim, color="black", linestyle="--", linewidth=1, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted (posterior mean)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_calibration(
    y_true: np.ndarray, posterior_samples_X: np.ndarray
) -> plt.Figure:
    """Reliability diagram comparing nominal vs empirical credible-interval coverage."""
    nominal, empirical = calibration_curve(y_true, posterior_samples_X)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="perfect")
    ax.plot(nominal, empirical, marker="o", label="model")
    ax.set_xlabel("Nominal credibility level")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Uncertainty calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Landscape & parameter inspection
# ---------------------------------------------------------------------------
def plot_fitness_heatmap(
    df: pd.DataFrame, wildtype: str, alphabet: str
) -> plt.Figure:
    """Heatmap of mean observed fitness per (position, mutant amino acid).

    Rows are amino-acid identities; columns are sequence positions. Cells
    without observations are shown blank.
    """
    L = len(wildtype)
    mat = np.full((len(alphabet), L), np.nan)
    counts = np.zeros((len(alphabet), L))
    aa_to_row = {a: i for i, a in enumerate(alphabet)}
    for variant, fit in zip(df["variant"], df["observed_fitness"]):
        for pos, (w, v) in enumerate(zip(wildtype, variant)):
            if w != v:
                r = aa_to_row[v]
                if np.isnan(mat[r, pos]):
                    mat[r, pos] = 0.0
                mat[r, pos] += fit
                counts[r, pos] += 1
    with np.errstate(invalid="ignore"):
        mat = mat / np.where(counts == 0, np.nan, counts)

    fig, ax = plt.subplots(figsize=(0.4 * L + 2, 0.32 * len(alphabet) + 1.5))
    sns.heatmap(
        mat,
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        xticklabels=list(range(L)),
        yticklabels=list(alphabet),
        cbar_kws={"label": "mean observed fitness"},
    )
    ax.set_title("Mutational fitness landscape")
    ax.set_xlabel("Position")
    ax.set_ylabel("Mutant amino acid")
    fig.tight_layout()
    return fig


def plot_top_effects(
    feature_names: Sequence[str],
    posterior_mean: np.ndarray,
    ci: tuple[np.ndarray, np.ndarray],
    top_k: int = 20,
) -> plt.Figure:
    """Forest plot of the largest posterior-mean coefficients with 95% CIs."""
    lo, hi = ci
    order = np.argsort(-np.abs(posterior_mean))[:top_k]
    fig, ax = plt.subplots(figsize=(6, 0.32 * top_k + 1.5))
    y_pos = np.arange(top_k)
    ax.errorbar(
        posterior_mean[order],
        y_pos,
        xerr=[
            posterior_mean[order] - lo[order],
            hi[order] - posterior_mean[order],
        ],
        fmt="o",
        capsize=2,
    )
    ax.axvline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Posterior coefficient (95% CI)")
    ax.set_title(f"Top {top_k} mutation effects")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Convenience: save a list of figures
# ---------------------------------------------------------------------------
def save_figures(
    figs: Iterable[plt.Figure],
    names: Iterable[str],
    out_dir: str | Path,
    dpi: int = 140,
) -> List[Path]:
    """Persist figures to disk. Returns the list of paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for fig, name in zip(figs, names):
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    return paths
