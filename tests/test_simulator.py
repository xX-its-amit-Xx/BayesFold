"""Tests for the synthetic fitness landscape simulator."""

from __future__ import annotations

import numpy as np
import pytest

from bayesfold.simulator import FitnessSimulator
from bayesfold.utils import diff_to_mutations


def test_landscape_is_deterministic():
    sim_a = FitnessSimulator(sequence_length=12, seed=42)
    sim_b = FitnessSimulator(sequence_length=12, seed=42)
    assert sim_a.landscape.wildtype == sim_b.landscape.wildtype
    assert sim_a.landscape.additive_effects == sim_b.landscape.additive_effects


def test_wildtype_fitness_matches_offset():
    sim = FitnessSimulator(
        sequence_length=10, wildtype_fitness=1.5, seed=0
    )
    assert sim.landscape.true_fitness(sim.landscape.wildtype) == pytest.approx(1.5)


def test_variants_have_correct_mutation_counts():
    sim = FitnessSimulator(sequence_length=15, seed=7)
    variants = sim.sample_variants(n_variants=200, max_mutations=3)
    for v in variants:
        n_muts = len(diff_to_mutations(sim.landscape.wildtype, v))
        assert n_muts <= 3


def test_dataset_columns_and_shapes():
    sim = FitnessSimulator(sequence_length=10, seed=11)
    df = sim.generate_dataset(n_variants=80)
    expected = {"variant", "n_mutations", "true_fitness",
                "observed_fitness", "noise_sigma"}
    assert expected.issubset(df.columns)
    assert len(df) == 80
    assert (df["noise_sigma"] > 0).all()


def test_heteroskedastic_noise_scales_with_fitness():
    sim = FitnessSimulator(
        sequence_length=10, noise_model="heteroskedastic",
        noise_sigma=0.3, noise_sigma_floor=0.05, seed=3,
    )
    df = sim.generate_dataset(n_variants=200)
    # Spearman: |true_fitness| should correlate with noise_sigma
    rho = np.corrcoef(np.abs(df["true_fitness"]), df["noise_sigma"])[0, 1]
    assert rho > 0.9


def test_additive_landscape_recovers_sum_of_effects():
    sim = FitnessSimulator(
        sequence_length=10, epistasis_fraction=0.0, seed=21,
    )
    wt = sim.landscape.wildtype
    # Pick a single mutation and check it equals the additive table entry.
    pos = 0
    for aa in sim.alphabet:
        if aa != wt[pos]:
            mut_seq = aa + wt[1:]
            expected = sim.landscape.additive_effects[(pos, aa)]
            assert sim.landscape.true_fitness(mut_seq) == pytest.approx(
                expected + sim.landscape.wildtype_fitness
            )
            break
