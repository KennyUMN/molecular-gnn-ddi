"""Integrity of data/drugs_database.json, the only drug list the API offers.

The audit (AUDIT_REPORT.md §8.4) found that one of the 20 offered drugs,
Lisinopril, has no InChIKey skeleton anywhere in the training dataset, so the
served checkpoint predicts it inductively while the product advertises a
transductive random-split score. These tests pin what is true today: every entry
parses, no name or structure repeats, and the set of drugs the model has never
seen is exactly the documented one. Adding a drug outside the training
distribution makes the last test fail, which is the point — the docs then have to
say so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from _artifacts import need_dataset  # noqa: E402

DRUGS_FILE = REPO_ROOT / "data" / "drugs_database.json"
DATASET_FILE = REPO_ROOT / "data" / "tdc_drugbank_ddi.csv"

# Measured in the audit: the only offered drug with no training-set skeleton.
KNOWN_UNTRAINED_DRUGS = {"Lisinopril"}
SKELETON_PREFIX_LEN = 14


@pytest.fixture(scope="module")
def drug_db() -> dict[str, str]:
    return json.loads(DRUGS_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def skeleton_of():
    chem = pytest.importorskip("rdkit.Chem")
    inchi = pytest.importorskip("rdkit.Chem.inchi")
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    def _skeleton(smiles: str) -> str | None:
        mol = chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return inchi.MolToInchiKey(mol)[:SKELETON_PREFIX_LEN]

    return _skeleton


@pytest.fixture(scope="module")
def dataset_skeletons(skeleton_of) -> set[str]:
    pd = pytest.importorskip("pandas")
    need_dataset()
    frame = pd.read_csv(DATASET_FILE)
    smiles = pd.unique(pd.concat([frame.drug1_smiles, frame.drug2_smiles]))
    return {s for s in (skeleton_of(str(x)) for x in smiles) if s}


class TestStructure:
    def test_is_a_flat_name_to_smiles_mapping(self, drug_db) -> None:
        assert isinstance(drug_db, dict)
        assert drug_db
        for name, smiles in drug_db.items():
            assert isinstance(name, str) and name.strip()
            assert isinstance(smiles, str) and smiles.strip()

    def test_every_smiles_parses(self, drug_db, skeleton_of) -> None:
        unparsable = [n for n, s in drug_db.items() if skeleton_of(s) is None]
        assert unparsable == []

    def test_no_duplicate_names_ignoring_case(self, drug_db) -> None:
        lowered = [n.lower() for n in drug_db]
        assert len(set(lowered)) == len(lowered)

    def test_no_two_names_share_one_structure(self, drug_db, skeleton_of) -> None:
        """A duplicated structure under two names is how the §2 twin leak got in."""
        groups: dict[str, list[str]] = {}
        for name, smiles in drug_db.items():
            groups.setdefault(skeleton_of(smiles), []).append(name)
        assert {k: v for k, v in groups.items() if len(v) > 1} == {}


class TestTrainingCoverage:
    def test_untrained_drugs_are_exactly_the_documented_ones(
        self, drug_db, skeleton_of, dataset_skeletons
    ) -> None:
        """Fails when a drug is offered whose skeleton the model never trained on.

        That is not forbidden, but it moves the prediction from the transductive
        regime the served checkpoint was measured in to the inductive one, where
        the honest expectation is cold-start AUROC 0.7340 +/- 0.0187
        over five seeds (runs_kaggle/seed_variance.json). If this
        fails, update AUDIT_REPORT.md section 8.4 and the comment above
        `_CKPT_CANDIDATES` in api/app.py together with this constant.
        """
        untrained = {
            name
            for name, smiles in drug_db.items()
            if skeleton_of(smiles) not in dataset_skeletons
        }
        assert untrained == KNOWN_UNTRAINED_DRUGS

    def test_the_vast_majority_are_covered(
        self, drug_db, skeleton_of, dataset_skeletons
    ) -> None:
        covered = sum(
            1 for s in drug_db.values() if skeleton_of(s) in dataset_skeletons
        )
        assert covered / len(drug_db) >= 0.9


class TestApiAgreement:
    def test_api_loads_the_same_file(self) -> None:
        import api.app as app

        assert Path(app.DRUGS_FILE).resolve() == DRUGS_FILE.resolve()

    def test_served_checkpoint_limits_are_documented_in_code(self) -> None:
        """The §8.4 caveat must stay next to the checkpoint it describes."""
        source = (REPO_ROOT / "api" / "app.py").read_text(encoding="utf-8")
        assert "_CKPT_CANDIDATES" in source
        assert "0.7590" in source
        assert "memorisation" in source
