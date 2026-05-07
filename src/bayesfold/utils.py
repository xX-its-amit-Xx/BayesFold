"""Utility helpers: config IO, seeding, and sequence encoding."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and (if available) PyTorch RNGs.

    Parameters
    ----------
    seed
        Non-negative integer used for deterministic experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover - CPU-only repo
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------
# Config IO
# ---------------------------------------------------------------------------
def load_config(path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Load a YAML config file as a plain Python dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create the directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Sequence representations
# ---------------------------------------------------------------------------
DEFAULT_ALPHABET: str = "ACDEFGHIKLMNPQRSTVWY"


@dataclass(frozen=True)
class Mutation:
    """A single point mutation: position, wild-type AA, mutant AA."""

    position: int
    wt: str
    mut: str

    def __str__(self) -> str:  # e.g. "A12V"
        return f"{self.wt}{self.position}{self.mut}"


def random_sequence(length: int, alphabet: str = DEFAULT_ALPHABET,
                    rng: np.random.Generator | None = None) -> str:
    """Sample a uniformly random sequence of the requested length."""
    rng = rng if rng is not None else np.random.default_rng()
    idx = rng.integers(0, len(alphabet), size=length)
    return "".join(alphabet[i] for i in idx)


def apply_mutations(wt: str, mutations: Sequence[Mutation]) -> str:
    """Return a mutated sequence by applying ``mutations`` to ``wt``."""
    seq = list(wt)
    for m in mutations:
        if seq[m.position] != m.wt:
            raise ValueError(
                f"Wild-type mismatch at pos {m.position}: expected {m.wt}, "
                f"got {seq[m.position]}"
            )
        seq[m.position] = m.mut
    return "".join(seq)


def diff_to_mutations(wt: str, variant: str) -> List[Mutation]:
    """Return the ordered list of point mutations that turn ``wt`` into ``variant``."""
    if len(wt) != len(variant):
        raise ValueError("Sequences must have equal length.")
    return [
        Mutation(i, w, v) for i, (w, v) in enumerate(zip(wt, variant)) if w != v
    ]


# ---------------------------------------------------------------------------
# Feature encoding for regression
# ---------------------------------------------------------------------------
@dataclass
class MutationEncoder:
    """Stateful encoder that learns its schema from a fitting dataset.

    Use this when the schema of features must be shared between train and
    test sets. Calling :meth:`fit` on the training variants populates the
    column set and ordering; :meth:`transform` then produces a design
    matrix with that exact schema.
    """

    wildtype: str
    alphabet: str = DEFAULT_ALPHABET
    include_pairwise: bool = False
    min_pair_count: int = 2
    feature_names: List[str] = field(default_factory=list)
    _single_cols: List[Tuple[int, str]] = field(default_factory=list)
    _pair_cols: List[Tuple[Tuple[int, str], Tuple[int, str]]] = field(default_factory=list)

    def fit(self, variants: Iterable[str]) -> "MutationEncoder":
        variants = list(variants)
        wt = self.wildtype

        # Discover observed singles
        observed: set[Tuple[int, str]] = set()
        for var in variants:
            for pos, (w, v) in enumerate(zip(wt, var)):
                if w != v and v in self.alphabet:
                    observed.add((pos, v))
        self._single_cols = sorted(observed)
        single_index = {c: i for i, c in enumerate(self._single_cols)}

        single_names = [f"{wt[p]}{p}{aa}" for (p, aa) in self._single_cols]

        if not self.include_pairwise:
            self.feature_names = single_names
            self._pair_cols = []
            return self

        # Count co-occurrences and keep only well-supported pairs
        co_counts: Dict[Tuple[Tuple[int, str], Tuple[int, str]], int] = {}
        for var in variants:
            present = [
                (pos, v) for pos, (w, v) in enumerate(zip(wt, var))
                if w != v and (pos, v) in single_index
            ]
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    a, b = sorted([present[i], present[j]])
                    co_counts[(a, b)] = co_counts.get((a, b), 0) + 1

        self._pair_cols = sorted(
            k for k, v in co_counts.items() if v >= self.min_pair_count
        )
        pair_names = [
            f"{wt[a[0]]}{a[0]}{a[1]}*{wt[b[0]]}{b[0]}{b[1]}"
            for (a, b) in self._pair_cols
        ]
        self.feature_names = single_names + pair_names
        return self

    def transform(self, variants: Iterable[str]) -> np.ndarray:
        if not self.feature_names:
            raise RuntimeError("Encoder must be fit() before transform().")
        variants = list(variants)
        wt = self.wildtype
        single_index = {c: i for i, c in enumerate(self._single_cols)}
        n_single = len(self._single_cols)
        n_pair = len(self._pair_cols)
        X = np.zeros((len(variants), n_single + n_pair), dtype=np.float32)

        for row, var in enumerate(variants):
            present_idx: List[int] = []
            for pos, (w, v) in enumerate(zip(wt, var)):
                if w != v and (pos, v) in single_index:
                    j = single_index[(pos, v)]
                    X[row, j] = 1.0
                    present_idx.append(j)
            if n_pair == 0:
                continue
            present_set = set(present_idx)
            for k, (a, b) in enumerate(self._pair_cols):
                ai, bi = single_index[a], single_index[b]
                if ai in present_set and bi in present_set:
                    X[row, n_single + k] = 1.0
        return X

    def fit_transform(self, variants: Iterable[str]) -> np.ndarray:
        variants = list(variants)
        return self.fit(variants).transform(variants)


def mutation_design_matrix(
    variants: Iterable[str],
    wt: str,
    alphabet: str = DEFAULT_ALPHABET,
    include_pairwise: bool = False,
    min_pair_count: int = 2,
) -> Tuple[np.ndarray, List[str]]:
    """Convenience wrapper around :class:`MutationEncoder` for one-shot use.

    Returns a design matrix and the corresponding feature names. Schema is
    learned from ``variants`` themselves; use :class:`MutationEncoder`
    directly when you need to share the schema between train and test sets.
    """
    enc = MutationEncoder(
        wildtype=wt,
        alphabet=alphabet,
        include_pairwise=include_pairwise,
        min_pair_count=min_pair_count,
    )
    X = enc.fit_transform(variants)
    return X, list(enc.feature_names)


def split_indices(n: int, frac: float = 0.8,
                  rng: np.random.Generator | None = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Random train/test split returning index arrays."""
    rng = rng if rng is not None else np.random.default_rng()
    perm = rng.permutation(n)
    cut = int(round(frac * n))
    return perm[:cut], perm[cut:]
