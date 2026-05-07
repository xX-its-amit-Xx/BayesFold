"""End-to-end Bayesian inference and benchmarking pipeline.

Reads a synthetic (or real) variant table, infers the additive (+ pairwise)
fitness model via MCMC, fits ridge / neural-net baselines for comparison,
and writes posterior summaries plus diagnostic figures to disk.

Example
-------
    python scripts/run_inference.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayesfold.inference import fit_bayesian_model  # noqa: E402
from bayesfold.metrics import regression_report  # noqa: E402
from bayesfold.models import NeuralNetBaseline, RidgeBaseline  # noqa: E402
from bayesfold.simulator import FitnessSimulator  # noqa: E402
from bayesfold.uncertainty import (  # noqa: E402
    PosteriorPredictive,
    coverage,
    credible_interval,
)
from bayesfold.utils import (  # noqa: E402
    ensure_dir,
    load_config,
    set_global_seed,
    split_indices,
)
from bayesfold.visualization import (  # noqa: E402
    plot_autocorrelation,
    plot_calibration,
    plot_fitness_heatmap,
    plot_posterior_distributions,
    plot_predicted_vs_observed,
    plot_rhat,
    plot_top_effects,
    plot_traces,
    save_figures,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, default="configs/default.yaml",
                   help="Path to YAML configuration file.")
    p.add_argument("--data", type=str, default=None,
                   help="Optional path to a pre-generated variant CSV. "
                        "If omitted, data is simulated on the fly.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Directory for posterior summaries and figures. "
                        "Defaults to experiment.output_dir from the config.")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip figure generation (useful for CI smoke tests).")
    p.add_argument("--quick", action="store_true",
                   help="Reduce iteration counts for fast smoke tests.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_or_generate_data(cfg: dict, data_path: str | None,
                          ) -> tuple[pd.DataFrame, str, str]:
    """Return (df, wildtype, alphabet)."""
    if data_path is not None:
        df = pd.read_csv(data_path)
        meta_path = Path(data_path).with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            return df, meta["wildtype"], meta["alphabet"]
        # Fallback: derive a wildtype as the most common AA at each position.
        wt = "".join(
            df["variant"].str[i].mode().iat[0] for i in range(len(df["variant"].iat[0]))
        )
        return df, wt, cfg["simulator"]["alphabet"]

    sim_cfg = cfg["simulator"]
    sim = FitnessSimulator(
        sequence_length=sim_cfg["sequence_length"],
        alphabet=sim_cfg["alphabet"],
        additive_effect_scale=sim_cfg["additive_effect_scale"],
        epistasis_fraction=sim_cfg["epistasis_fraction"],
        epistasis_scale=sim_cfg["epistasis_scale"],
        noise_model=sim_cfg["noise_model"],
        noise_sigma=sim_cfg["noise_sigma"],
        noise_sigma_floor=sim_cfg["noise_sigma_floor"],
        wildtype_fitness=sim_cfg["wildtype_fitness"],
        seed=cfg["experiment"]["seed"],
    )
    df = sim.generate_dataset(
        n_variants=sim_cfg["n_variants"],
        max_mutations=sim_cfg["max_mutations"],
    )
    return df, sim.landscape.wildtype, sim.alphabet


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"]
    set_global_seed(seed)

    if args.quick:
        cfg["inference"]["n_iter"] = 600
        cfg["inference"]["burn_in"] = 100
        cfg["inference"]["n_chains"] = 2
        cfg["baselines"]["neural_net"]["epochs"] = 30

    out_dir = Path(args.output_dir or cfg["experiment"]["output_dir"])
    ensure_dir(out_dir)
    fig_dir = ensure_dir(cfg["visualization"]["figure_dir"])

    # ----- 1. Data ----------------------------------------------------
    df, wildtype, alphabet = load_or_generate_data(cfg, args.data)
    print(f"[data] {len(df)} variants, wildtype length = {len(wildtype)}")

    rng = np.random.default_rng(seed)
    train_idx, test_idx = split_indices(len(df), frac=0.8, rng=rng)
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

    # ----- 2. Bayesian inference -------------------------------------
    inf_cfg = cfg["inference"]
    t0 = time.time()
    result = fit_bayesian_model(
        train,
        wildtype=wildtype,
        model=inf_cfg["model"],
        sampler=inf_cfg["sampler"],
        n_chains=inf_cfg["n_chains"],
        n_iter=inf_cfg["n_iter"],
        burn_in=inf_cfg["burn_in"],
        thinning=inf_cfg["thinning"],
        proposal_scale=inf_cfg["proposal_scale"],
        step_size=inf_cfg["step_size"],
        n_leapfrog=inf_cfg["n_leapfrog"],
        prior_scale=inf_cfg["prior_scale"],
        observation_sigma=inf_cfg["observation_sigma"],
        seed=seed,
    )
    elapsed = time.time() - t0
    print(f"[mcmc] sampler={result.mcmc.sampler}  "
          f"acceptance={result.mcmc.acceptance.mean():.2f}  "
          f"R-hat median={np.nanmedian(result.rhat):.3f}  "
          f"elapsed={elapsed:.1f}s")

    # ----- 3. Predictions & uncertainty ------------------------------
    encoder = result.encoder
    X_test = encoder.transform(test["variant"].tolist())
    pp = result.predictive()
    summary = pp.summary(X_test, level=0.95, n_draws=500, rng=rng)
    bayes_pred = summary["mean"]
    bayes_lo, bayes_hi = summary["lower"], summary["upper"]

    test_y = test["observed_fitness"].to_numpy()
    bayes_report = regression_report(test_y, bayes_pred, name="bayes_mcmc")
    bayes_report["coverage_95"] = coverage(test_y, bayes_lo, bayes_hi)

    # ----- 4. Baselines ----------------------------------------------
    X_train = encoder.transform(train["variant"].tolist())
    y_train = train["observed_fitness"].to_numpy()

    ridge = RidgeBaseline(alpha=cfg["baselines"]["ridge_alpha"]).fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_report = regression_report(test_y, ridge_pred, name="ridge")

    nn_cfg = cfg["baselines"]["neural_net"]
    nn = NeuralNetBaseline(
        hidden_dim=nn_cfg["hidden_dim"],
        n_layers=nn_cfg["n_layers"],
        epochs=nn_cfg["epochs"],
        lr=nn_cfg["lr"],
        weight_decay=nn_cfg["weight_decay"],
        seed=seed,
    ).fit(X_train, y_train)
    nn_pred = nn.predict(X_test)
    nn_report = regression_report(test_y, nn_pred, name="neural_net")

    # ----- 5. Persist results ----------------------------------------
    benchmark = pd.DataFrame([bayes_report, ridge_report, nn_report])
    benchmark.to_csv(out_dir / "benchmark.csv", index=False)
    print("\n[benchmark]\n" + benchmark.to_string(index=False))

    param_table = result.parameter_table()
    param_table.to_csv(out_dir / "posterior_summary.csv", index=False)

    np.savez_compressed(
        out_dir / "posterior_samples.npz",
        samples=result.mcmc.samples,
        feature_names=np.array(result.feature_names),
        rhat=result.rhat,
        ess=result.ess,
    )

    # ----- 6. Figures -------------------------------------------------
    if args.no_plots:
        print(f"\n[done] outputs written to {out_dir}")
        return

    figs = []
    names = []

    figs.append(plot_traces(result.mcmc, result.feature_names))
    names.append("trace_plots")

    figs.append(plot_posterior_distributions(
        result.flat_samples, result.feature_names))
    names.append("posterior_distributions")

    figs.append(plot_autocorrelation(result.mcmc, result.feature_names))
    names.append("autocorrelation")

    figs.append(plot_rhat(result.rhat))
    names.append("rhat")

    figs.append(plot_top_effects(
        result.feature_names, result.posterior_mean, result.credible_intervals
    ))
    names.append("top_effects")

    figs.append(plot_predicted_vs_observed(
        test_y, bayes_pred,
        y_std=(bayes_hi - bayes_lo) / (2 * 1.96),
        title="Bayesian posterior predictive vs observed",
    ))
    names.append("predicted_vs_observed_bayes")

    figs.append(plot_predicted_vs_observed(
        test_y, ridge_pred, title="Ridge baseline vs observed"
    ))
    names.append("predicted_vs_observed_ridge")

    figs.append(plot_predicted_vs_observed(
        test_y, nn_pred, title="Neural-net baseline vs observed"
    ))
    names.append("predicted_vs_observed_nn")

    pp_samples = pp.predict(X_test, n_draws=500, rng=rng)
    figs.append(plot_calibration(test_y, pp_samples))
    names.append("calibration")

    figs.append(plot_fitness_heatmap(df, wildtype=wildtype, alphabet=alphabet))
    names.append("fitness_heatmap")

    save_figures(figs, names, fig_dir, dpi=cfg["visualization"]["dpi"])
    print(f"\n[figures] {len(figs)} figures saved to {fig_dir}")
    print(f"[done] outputs written to {out_dir}")


if __name__ == "__main__":
    main()
