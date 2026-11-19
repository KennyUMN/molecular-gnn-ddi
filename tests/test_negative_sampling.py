"""Negative sampling and the drug-degree shortcut (audit finding DATA-01).

Positives in TDC DrugBank concentrate on well-studied drugs. The original
builder drew negatives uniformly over the drug universe, so a model could score
a pair from drug frequency alone: a degree-only baseline measured on the shipped
dataset reaches AUROC 0.8733 on the random split (train positive-rate baseline
0.8804) against 0.9493 for the GNN. On cold-start and scaffold the same baseline
sits at exactly 0.5000, because no test drug is seen in training — which is why
those two splits, not the random one, are the defensible headline numbers.

Degree-matched sampling draws negative endpoints in proportion to positive
degree, so the shortcut carries no signal.
"""
import random

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from data.build_tdc_dataset import sample_negatives


def _skewed_positives(n_drugs=60, n_pairs=600, seed=0):
    """A hub-and-tail positive graph: a few drugs carry most of the edges."""
    rng = random.Random(seed)
    drugs = [f"DB{i:04d}" for i in range(n_drugs)]
    weights = [n_drugs - i for i in range(n_drugs)]
    positives = {}
    while len(positives) < n_pairs:
        a, b = rng.choices(drugs, weights=weights, k=2)
        if a == b:
            continue
        positives[tuple(sorted((a, b)))] = 1
    return drugs, positives


def _degree_auroc(drugs, positives, negatives):
    degree = {d: 0 for d in drugs}
    for a, b in positives:
        degree[a] += 1
        degree[b] += 1
    pairs = [(p, 1) for p in positives] + [(p, 0) for p in negatives]
    y = np.array([lab for _, lab in pairs])
    score = np.array([degree[a] + degree[b] for (a, b), _ in pairs])
    return roc_auc_score(y, score)


def test_uniform_sampling_leaves_a_degree_shortcut():
    drugs, positives = _skewed_positives()
    negatives = sample_negatives(drugs, positives, random.Random(1), strategy="uniform")
    assert _degree_auroc(drugs, positives, negatives) > 0.8


def test_degree_matched_sampling_shrinks_the_shortcut():
    """A residual stays: at 13% graph density the hubs are saturated with known
    positives, so any unseen pair is drawn from the sparser low-degree region.
    Measured on data/tdc_drugbank_ddi.csv (1,706 drugs, 191,402 positives):
    uniform 0.8627 -> degree-matched 0.6709. The remainder is structural, which
    is why cold-start and scaffold (degree AUROC exactly 0.5000) are the splits
    the headline numbers should come from."""
    drugs, positives = _skewed_positives()
    rng = random.Random(1)
    uniform = _degree_auroc(drugs, positives, sample_negatives(
        drugs, positives, random.Random(1), strategy="uniform"))
    matched = _degree_auroc(drugs, positives, sample_negatives(
        drugs, positives, rng, strategy="degree_matched"))
    assert matched < uniform - 0.05, f"uniform {uniform:.3f} vs matched {matched:.3f}"


def test_sampled_negatives_are_never_known_positives():
    drugs, positives = _skewed_positives()
    for strategy in ("uniform", "degree_matched"):
        negatives = sample_negatives(drugs, positives, random.Random(2), strategy=strategy)
        assert not (set(negatives) & set(positives))


def test_pairs_are_canonically_ordered_and_distinct():
    drugs, positives = _skewed_positives()
    negatives = sample_negatives(drugs, positives, random.Random(3), strategy="degree_matched")
    for a, b in negatives:
        assert a < b


def test_requested_count_is_honoured():
    drugs, positives = _skewed_positives()
    negatives = sample_negatives(drugs, positives, random.Random(4),
                                 strategy="degree_matched", n=120)
    assert len(negatives) == 120


def test_sampling_is_deterministic_for_a_given_seed():
    drugs, positives = _skewed_positives()
    first = sample_negatives(drugs, positives, random.Random(7), strategy="degree_matched")
    second = sample_negatives(drugs, positives, random.Random(7), strategy="degree_matched")
    assert first == second


def test_unknown_strategy_is_rejected():
    drugs, positives = _skewed_positives()
    with pytest.raises(ValueError, match="unknown negative sampling strategy"):
        sample_negatives(drugs, positives, random.Random(0), strategy="nope")


def test_exhausted_pair_space_fails_loudly():
    """Four drugs allow six pairs; asking for more negatives than exist must raise."""
    drugs = ["A", "B", "C", "D"]
    positives = {("A", "B"): 1, ("A", "C"): 1}
    with pytest.raises(RuntimeError, match="too small"):
        sample_negatives(drugs, positives, random.Random(0),
                         strategy="degree_matched", n=50)
