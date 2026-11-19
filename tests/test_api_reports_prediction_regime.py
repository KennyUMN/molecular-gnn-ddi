"""Every prediction must say which regime its number came from.

Audit section 8.4: the API serves the random-split checkpoint, which trained on
1,705 of the dataset's 1,706 drugs. A client reading `probability = 0.93` cannot
tell whether that reflects a pair the model memorised (transductive, AUROC about
0.95) or a genuinely unseen drug (inductive, AUROC 0.7340 +/- 0.0187 over five
seeds). The same number carries wildly different uncertainty, and the response
used to hide the difference.

These tests pin that the response names the regime and the AUROC that applies,
and that the inductive figure still equals the retraining sweep it is read
from. The scope file is generated, so a sweep that is rerun without rebuilding
it would leave the API quoting a spread no run measured -- which is how
0.7408 +/- 0.0366 survived here after five seeds replaced three.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCOPE = ROOT / "data" / "served_training_scope.json"

# Both in the training dataset: aspirin and warfarin.
TRAINED_PAIR = ("CC(=O)Oc1ccccc1C(=O)O",
                "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")
# Not a drug in DrugBank: a small synthetic molecule the model never saw.
UNTRAINED_SMILES = "CC(C)(C)OC(=O)N1CCC(CC1)C#N"


@pytest.fixture(scope="module")
def scope():
    assert SCOPE.exists(), (
        f"{SCOPE.relative_to(ROOT)} is missing; rebuild it with "
        "`.venv/bin/python data/build_served_training_scope.py`"
    )
    return json.loads(SCOPE.read_text(encoding="utf-8"))


class TestTrainingScopeArtifact:
    def test_it_records_the_served_split_and_a_real_molecule_set(self, scope):
        assert scope["checkpoint_split"] == "random"
        assert scope["skeleton_prefix_len"] == 14
        assert scope["n_skeletons"] == len(scope["skeletons"])
        assert scope["n_skeletons"] > 1_500, (
            "the served checkpoint trained on nearly every drug in the "
            f"dataset; {scope['n_skeletons']} skeletons is too few to be right"
        )

    def test_the_two_regimes_carry_different_expectations(self, scope):
        assert scope["transductive_auroc"] > scope["inductive_auroc"], (
            "if the two regimes expected the same accuracy there would be "
            "nothing to report"
        )
        assert scope["inductive_auroc_sd"] > 0


class TestRegimeClassification:
    def test_a_pair_of_trained_drugs_is_transductive(self):
        from api.app import prediction_regime

        regime = prediction_regime(*TRAINED_PAIR)
        assert regime["regime"] == "transductive"
        assert regime["unseen_drugs"] == 0

    def test_one_unseen_drug_makes_the_pair_partially_inductive(self):
        from api.app import prediction_regime

        regime = prediction_regime(TRAINED_PAIR[0], UNTRAINED_SMILES)
        assert regime["regime"] == "partially_inductive"
        assert regime["unseen_drugs"] == 1

    def test_two_unseen_drugs_make_the_pair_inductive(self):
        from api.app import prediction_regime

        regime = prediction_regime(UNTRAINED_SMILES, UNTRAINED_SMILES)
        assert regime["regime"] == "inductive"
        assert regime["unseen_drugs"] == 2

    def test_the_regime_is_symmetric_in_its_arguments(self):
        from api.app import prediction_regime

        forward = prediction_regime(TRAINED_PAIR[0], UNTRAINED_SMILES)
        backward = prediction_regime(UNTRAINED_SMILES, TRAINED_PAIR[0])
        assert forward == backward

    def test_an_unparsable_molecule_is_not_claimed_as_trained(self):
        from api.app import prediction_regime

        regime = prediction_regime(TRAINED_PAIR[0], "not a molecule")
        assert regime["unseen_drugs"] == 1, (
            "a SMILES the featuriser cannot read must never be reported as a "
            "drug the model knows"
        )

    def test_every_regime_quotes_the_auroc_that_applies(self):
        from api.app import prediction_regime

        transductive = prediction_regime(*TRAINED_PAIR)
        inductive = prediction_regime(UNTRAINED_SMILES, UNTRAINED_SMILES)
        sweep = json.loads(
            (ROOT / "runs_kaggle" / "seed_variance.json").read_text(
                encoding="utf-8"))["cold_start"]["auroc"]

        assert transductive["expected_auroc"] == pytest.approx(0.9493)
        assert inductive["expected_auroc"] == pytest.approx(sweep["mean"]), (
            "the inductive expectation must be the cold-start retraining "
            "sweep; rebuild data/served_training_scope.json after a resweep")
        assert inductive["expected_auroc_sd"] == pytest.approx(sweep["sd"])
        assert transductive["expected_auroc"] > inductive["expected_auroc"]

    def test_the_inductive_note_warns_and_the_transductive_one_admits_memorisation(self):
        from api.app import prediction_regime

        transductive = prediction_regime(*TRAINED_PAIR)["note"].lower()
        inductive = prediction_regime(UNTRAINED_SMILES,
                                      UNTRAINED_SMILES)["note"].lower()
        sweep_mean = json.loads(
            (ROOT / "runs_kaggle" / "seed_variance.json").read_text(
                encoding="utf-8"))["cold_start"]["auroc"]["mean"]

        assert "memor" in transductive
        assert str(sweep_mean) in inductive, (
            f"the inductive note must quote the swept mean {sweep_mean}")


class TestResponseCarriesTheRegime:
    def test_the_predict_response_includes_the_regime_block(self):
        from api.app import build_prediction

        result = build_prediction(*TRAINED_PAIR)
        if result is None:
            pytest.skip("no served checkpoint available in this environment")
        assert "regime" in result, (
            "the prediction response must name its regime; see audit 8.4"
        )
        assert result["regime"]["regime"] in {
            "transductive", "partially_inductive", "inductive",
        }
