"""Generate a reproducible synthetic protein-fitness dataset.

Example
-------
    python scripts/generate_synthetic_data.py \
        --config configs/default.yaml \
        --output data/synthetic_fitness.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make ``src/`` importable when running from the repo root without install.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayesfold.simulator import FitnessSimulator  # noqa: E402
from bayesfold.utils import ensure_dir, load_config, set_global_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, default="configs/default.yaml",
                   help="Path to YAML configuration file.")
    p.add_argument("--output", type=str, default="data/synthetic_fitness.csv",
                   help="Output CSV path.")
    p.add_argument("--seed", type=int, default=None,
                   help="Override the seed in the config.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["experiment"]["seed"]
    set_global_seed(seed)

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
        seed=seed,
    )
    df = sim.generate_dataset(
        n_variants=sim_cfg["n_variants"],
        max_mutations=sim_cfg["max_mutations"],
    )

    out_path = Path(args.output)
    ensure_dir(out_path.parent)
    df.to_csv(out_path, index=False)

    meta = {
        "wildtype": sim.landscape.wildtype,
        "alphabet": sim.alphabet,
        "n_variants": len(df),
        "n_pairwise_terms": len(sim.landscape.pairwise_effects),
        "noise_model": sim.noise_model,
        "seed": seed,
    }
    meta_path = out_path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Wrote {len(df)} variants to {out_path}")
    print(f"Wrote landscape metadata to {meta_path}")
    print(f"Wildtype: {sim.landscape.wildtype}")


if __name__ == "__main__":
    main()
