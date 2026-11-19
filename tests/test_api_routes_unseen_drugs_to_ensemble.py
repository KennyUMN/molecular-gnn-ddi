"""Pairs containing an unseen drug must be served by the cold-start ensemble.

Audit 11.2 measured that a 3-seed bag of cold-start checkpoints reaches AUROC
0.7686 on the cold-start test set against 0.7614 for the single seed 42 model
and 0.7243 for ECFP4+XGBoost, with the bag-vs-XGBoost gap
+0.0443 [0.0299; 0.0587] -- the cheapest real win the audit found. Audit 8.4
measured that the random-split checkpoint the API serves had 1,705 of 1,706
drugs in its own training data, so for a pair with a novel drug it is the wrong
model: its 0.9493 number is memorisation that does not transfer.

Section 8.5 added the regime detector. These tests pin that the detector is
wired to model selection, not just to reporting: a transductive pair keeps the
random checkpoint, and a pair with any unseen drug is routed to the bag.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from _artifacts import CHECKPOINT_HINT, skip_unless_model_backend  # noqa: E402

TRAINED_PAIR = ("CC(=O)Oc1ccccc1C(=O)O",
                "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")
UNTRAINED_SMILES = "CC(C)(C)OC(=O)N1CCC(CC1)C#N"


class TestEnsembleCheckpointSet:
    def test_three_distinct_cold_start_seeds_are_configured(self):
        from api.app import COLD_START_ENSEMBLE_PATHS

        assert len(COLD_START_ENSEMBLE_PATHS) == 3, (
            "audit 11.2 measured a 3-seed bag; serving fewer seeds serves a "
            "different model than the one that was measured"
        )
        assert len(set(COLD_START_ENSEMBLE_PATHS)) == 3

    def test_the_ensemble_is_not_the_served_random_checkpoint(self):
        from api.app import COLD_START_ENSEMBLE_PATHS, MODEL_CHECKPOINT

        assert MODEL_CHECKPOINT not in COLD_START_ENSEMBLE_PATHS, (
            "the point of the routing is that the transductive and inductive "
            "regimes use different weights"
        )

    def test_every_configured_checkpoint_exists(self):
        """Partial absence is a misconfiguration; total absence is a fresh clone.

        Audit 10.9: `*.pt` is gitignored, so on a clone all three are missing by
        design and failing here would only report the download. A bag serving
        two of three seeds is a different thing entirely and still fails.
        """
        from api.app import COLD_START_ENSEMBLE_PATHS

        present = [p for p in COLD_START_ENSEMBLE_PATHS if Path(p).exists()]
        missing = [p for p in COLD_START_ENSEMBLE_PATHS if not Path(p).exists()]
        if not present:
            pytest.skip(CHECKPOINT_HINT)
        assert not missing, f"configured but absent: {missing}"


class TestRouting:
    def test_a_transductive_pair_uses_the_random_checkpoint(self):
        from api.app import build_prediction

        result = build_prediction(*TRAINED_PAIR)
        skip_unless_model_backend(result)
        assert result["regime"]["regime"] == "transductive"
        assert result["stage1_backend"] == "gnn_fp32"

    def test_a_pair_with_an_unseen_drug_uses_the_cold_start_bag(self):
        from api.app import build_prediction

        result = build_prediction(TRAINED_PAIR[0], UNTRAINED_SMILES)
        skip_unless_model_backend(result)
        assert result["regime"]["unseen_drugs"] == 1
        assert result["stage1_backend"] == "gnn_fp32_cold_start_bag3", (
            "a novel drug must not be scored by the checkpoint that trained on "
            "almost every drug in the dataset"
        )

    def test_routing_stays_commutative(self):
        from api.app import build_prediction

        forward = build_prediction(TRAINED_PAIR[0], UNTRAINED_SMILES)
        backward = build_prediction(UNTRAINED_SMILES, TRAINED_PAIR[0])
        skip_unless_model_backend(forward)
        assert forward["stage1_backend"] == backward["stage1_backend"]
        assert forward["raw_in_silico_gnn_prob"] == pytest.approx(
            backward["raw_in_silico_gnn_prob"], abs=1e-6)


class TestEnsembleIsAnAverageNotASingleSeed:
    def test_the_bag_probability_differs_from_every_member(self):
        from api.app import (cold_start_ensemble_probability,
                             load_cold_start_ensemble)

        members = load_cold_start_ensemble()
        if not members:
            pytest.skip("cold-start checkpoints unavailable")
        assert len(members) == 3

        bag, per_seed = cold_start_ensemble_probability(
            TRAINED_PAIR[0], UNTRAINED_SMILES)
        assert len(per_seed) == 3
        assert bag == pytest.approx(sum(per_seed) / 3, abs=1e-9), (
            "the bag must be the mean of its members, which is what audit "
            "11.2 measured"
        )
        assert len(set(round(p, 6) for p in per_seed)) > 1, (
            "three seeds that agree to 6 decimals would mean the same weights "
            "were loaded three times"
        )

    def test_every_member_probability_is_a_probability(self):
        from api.app import cold_start_ensemble_probability

        bag, per_seed = cold_start_ensemble_probability(
            UNTRAINED_SMILES, UNTRAINED_SMILES)
        if bag is None:
            pytest.skip("cold-start checkpoints unavailable")
        for prob in (*per_seed, bag):
            assert 0.0 <= prob <= 1.0


class TestResponseExposesTheSeedSpread:
    def test_the_response_reports_the_per_seed_probabilities(self):
        from api.app import build_prediction

        result = build_prediction(TRAINED_PAIR[0], UNTRAINED_SMILES)
        skip_unless_model_backend(result)
        spread = result["regime"].get("ensemble_member_probs")
        assert spread is not None and len(spread) == 3, (
            "audit 8.3 measured a 5.6x wider seed spread than documented; "
            "hiding the members hides that uncertainty from the client"
        )

    def test_a_transductive_response_carries_no_seed_spread(self):
        from api.app import build_prediction

        result = build_prediction(*TRAINED_PAIR)
        skip_unless_model_backend(result)
        assert result["regime"].get("ensemble_member_probs") is None
