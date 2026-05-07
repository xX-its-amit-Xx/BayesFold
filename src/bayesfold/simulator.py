"""Synthetic protein fitness landscape simulator.

The simulator generates a wild-type sequence and a library of variants drawn
from a controllable additive + pairwise epistatic landscape, with optional
heteroskedastic measurement noise. It is purposely lightweight and pure-NumPy
so that any downstream Bayesian or ML pipeline can be exercised end-to-end on
CPU without external data.

Real-world adapters (e.g. deep mutational scanning datasets such as
ProteinGym, FLIP, or in-house DMS readouts) can be plugged in by replacing
:class:`FitnessSimulator` with a class that exposes the same
``(variants, fitness, noise_sigma)`` triple.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bayesfold.utils import (
    DEFAULT_ALPHABET,
    Mutation,
    apply_mutations,
    diff_to_mutations,
    random_sequence,
)


# ---------------------------------------------------------------------------
# Ground-truth parameter container
# ---------------------------------------------------------------------------
@dataclass
class FitnessLandscape:
    """Latent parameters that define a synthetic landscape.

    Attributes
    ----------
    wildtype
        Wild-type sequence string.
    alphabet
        Amino-acid alphabet used during simulation.
    additive_effects
        ``{(position, mutant_aa): scalar}`` map of single-mutation effects.
    pairwise_effects
        ``{((pos_i, mut_i), (pos_j, mut_j)): scalar}`` map of epistatic terms.
    wildtype_fitness
        Constant offset (fitness of the unmutated wild type).
    """

    wildtype: str
    alphabet: str
    additive_effects: Dict[Tuple[int, str], float]
    pairwise_effects: Dict[Tuple[Tuple[int, str], Tuple[int, str]], float]
    wildtype_fitness: float = 0.0

    # ---------------------- evaluation ------------------------------
    def true_fitness(self, variant: str) -> float:
        """Compute the noise-free fitness of a variant under this landscape."""
        muts = diff_to_mutations(self.wildtype, variant)
        keys = [(m.position, m.mut) for m in muts]
        f = self.wildtype_fitness
        for k in keys:
            f += self.additive_effects.get(k, 0.0)
        for i, ki in enumerate(keys):
            for kj in keys[i + 1:]:
                a, b = sorted([ki, kj])
                f += self.pairwise_effects.get((a, b), 0.0)
        return f


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
@dataclass
class FitnessSimulator:
    """Generate a synthetic protein fitness landscape and noisy measurements.

    Parameters
    ----------
    sequence_length
        Length of the wild-type sequence (number of residues).
    alphabet
        Amino-acid alphabet (default = 20 canonical AAs).
    additive_effect_scale
        Standard deviation of the zero-mean Gaussian governing each
        single-mutation effect.
    epistasis_fraction
        Fraction of mutation pairs that have a non-zero pairwise term.
    epistasis_scale
        Standard deviation of pairwise interaction effects.
    noise_model
        ``"gaussian"`` for homoskedastic noise, or ``"heteroskedastic"`` to
        scale per-variant noise with the absolute fitness magnitude.
    noise_sigma
        Baseline measurement noise standard deviation.
    noise_sigma_floor
        Minimum noise level used by the heteroskedastic model to avoid
        zero-variance points near the wild-type.
    wildtype_fitness
        Constant offset added to every variant's true fitness.
    seed
        Random seed for landscape generation. Independent of the seed used
        when sampling variants.
    """

    sequence_length: int = 24
    alphabet: str = DEFAULT_ALPHABET
    additive_effect_scale: float = 0.6
    epistasis_fraction: float = 0.15
    epistasis_scale: float = 0.4
    noise_model: str = "heteroskedastic"
    noise_sigma: float = 0.2
    noise_sigma_floor: float = 0.05
    wildtype_fitness: float = 0.0
    seed: int = 0

    # populated in __post_init__
    landscape: FitnessLandscape = field(init=False)
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.landscape = self._build_landscape()

    # ------------------------------------------------------------------
    # Landscape construction
    # ------------------------------------------------------------------
    def _build_landscape(self) -> FitnessLandscape:
        wt = random_sequence(self.sequence_length, self.alphabet, rng=self._rng)
        additive: Dict[Tuple[int, str], float] = {}
        for pos in range(self.sequence_length):
            for aa in self.alphabet:
                if aa == wt[pos]:
                    continue
                additive[(pos, aa)] = float(
                    self._rng.normal(0.0, self.additive_effect_scale)
                )

        # Pairwise epistatic terms — sample a sparse subset only.
        keys = list(additive.keys())
        n_keys = len(keys)
        # Number of unordered pairs to sample
        max_pairs = n_keys * (n_keys - 1) // 2
        n_pairs = int(round(self.epistasis_fraction * max_pairs))
        pairwise: Dict[Tuple[Tuple[int, str], Tuple[int, str]], float] = {}
        if n_pairs > 0:
            ai = self._rng.integers(0, n_keys, size=n_pairs)
            bi = self._rng.integers(0, n_keys, size=n_pairs)
            for a, b in zip(ai, bi):
                if a == b or keys[a][0] == keys[b][0]:
                    # Skip same-position pairs (only one AA per position).
                    continue
                key = tuple(sorted([keys[a], keys[b]]))
                pairwise[key] = float(
                    self._rng.normal(0.0, self.epistasis_scale)
                )

        return FitnessLandscape(
            wildtype=wt,
            alphabet=self.alphabet,
            additive_effects=additive,
            pairwise_effects=pairwise,
            wildtype_fitness=self.wildtype_fitness,
        )

    # ------------------------------------------------------------------
    # Variant generation
    # ------------------------------------------------------------------
    def sample_variants(
        self,
        n_variants: int,
        max_mutations: int = 4,
        rng: Optional[np.random.Generator] = None,
    ) -> List[str]:
        """Sample variants with up to ``max_mutations`` point mutations each."""
        rng = rng if rng is not None else self._rng
        wt = self.landscape.wildtype
        L = len(wt)
        variants: List[str] = []
        for _ in range(n_variants):
            k = int(rng.integers(0, max_mutations + 1))
            if k == 0:
                variants.append(wt)
                continue
            positions = rng.choice(L, size=k, replace=False)
            muts: List[Mutation] = []
            for p in positions:
                choices = [a for a in self.alphabet if a != wt[p]]
                aa = choices[int(rng.integers(0, len(choices)))]
                muts.append(Mutation(int(p), wt[p], aa))
            variants.append(apply_mutations(wt, muts))
        return variants

    # ------------------------------------------------------------------
    # Measurement model
    # ------------------------------------------------------------------
    def measure(
        self,
        variants: List[str],
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (true_fitness, observed_fitness, per_variant_sigma)."""
        rng = rng if rng is not None else self._rng
        true = np.array([self.landscape.true_fitness(v) for v in variants])

        if self.noise_model == "gaussian":
            sigma = np.full_like(true, self.noise_sigma)
        elif self.noise_model == "heteroskedastic":
            sigma = self.noise_sigma_floor + self.noise_sigma * np.abs(true)
        else:
            raise ValueError(f"Unknown noise model: {self.noise_model}")

        observed = true + rng.normal(0.0, sigma)
        return true, observed, sigma

    # ------------------------------------------------------------------
    # Convenience: full DataFrame
    # ------------------------------------------------------------------
    def generate_dataset(
        self,
        n_variants: int,
        max_mutations: int = 4,
        rng: Optional[np.random.Generator] = None,
    ) -> pd.DataFrame:
        """Sample variants, measure them, and package as a tidy DataFrame."""
        variants = self.sample_variants(n_variants, max_mutations, rng=rng)
        true, observed, sigma = self.measure(variants, rng=rng)
        n_muts = [
            sum(1 for w, v in zip(self.landscape.wildtype, var) if w != v)
            for var in variants
        ]
        df = pd.DataFrame(
            {
                "variant": variants,
                "n_mutations": n_muts,
                "true_fitness": true,
                "observed_fitness": observed,
                "noise_sigma": sigma,
            }
        )
        df.attrs["wildtype"] = self.landscape.wildtype
        df.attrs["alphabet"] = self.alphabet
        return df
