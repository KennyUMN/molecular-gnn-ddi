"""Record which molecules the served checkpoint actually trained on.

Section 8.4 of the audit measured that `api/app.py` serves the random-split
checkpoint, which had 1,705 of the dataset's 1,706 drugs in its own train or
validation fold. A client therefore cannot tell from a prediction whether it is
reading a transductive number (both drugs seen during training, where the model
scores about 0.95) or an inductive one (a drug the model has never seen, where
the honest expectation is 0.7340 +/- 0.0187 over five seeds).

This script writes the training scope to `data/served_training_scope.json` so
the API can answer that question per request. Molecules are keyed by the first
14 characters of their InChIKey -- the skeleton block -- which ignores
stereochemistry and salt form, matching how `tests/test_drug_database_integrity.py`
decides whether an offered drug was trained on.

Usage:
    .venv/bin/python data/build_served_training_scope.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import canonical_smiles, split_dataset  # noqa: E402

DATASET = ROOT / "data" / "tdc_drugbank_ddi.csv"
OUTPUT = ROOT / "data" / "served_training_scope.json"

# The split whose checkpoint api/app.py serves, see its _CKPT_CANDIDATES block.
SERVED_SPLIT = "random"
SKELETON_PREFIX_LEN = 14

# Measured expectations, so a client can report the right uncertainty.
#
# TRANSDUCTIVE_AUROC belongs to the served artifact: the random-split
# checkpoint api/app.py loads scored 0.9493 on its own test set.
#
# The inductive figure cannot work that way. For a pair of unseen drugs the API
# still answers from the random checkpoint; no cold-start artifact is loaded, so
# there is no served file whose uncertainty could be quoted. What a client needs
# is this architecture's measured generalisation to unseen drugs, and the best
# estimate of it is the retraining sweep: 0.7340 +- 0.0187 over five seeds
# (runs_kaggle/seed_variance.json).
#
# This used to read 0.7408 +- 0.0366 and call it "the served three-seed bag".
# That provenance does not hold. Seeds 42/43/44 of the current sweep average
# 0.7358 +- 0.0265, and the served ensemble's own members scored 0.7590/0.7523/
# 0.7463 -- neither reproduces 0.7408, which came from earlier runs scored
# before the structural-twin merge. It was a superseded estimate of exactly the
# quantity below, not a separate bag-level fact, so it is gone rather than kept
# beside the sweep.
TRANSDUCTIVE_AUROC = 0.9493
INDUCTIVE_AUROC = 0.7340
INDUCTIVE_AUROC_SD = 0.0187
INDUCTIVE_SEEDS = 5


def skeleton(smiles: str) -> str | None:
    """InChIKey skeleton block, or None when RDKit cannot parse the string."""
    from rdkit import Chem
    from rdkit.Chem import inchi

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        key = inchi.MolToInchiKey(molecule)
    except Exception:
        return None
    return key[:SKELETON_PREFIX_LEN] or None


def main() -> int:
    import pandas as pd

    frame = pd.read_csv(DATASET)
    train, validation, _test = split_dataset(frame, SERVED_SPLIT)

    seen: set[str] = set()
    unkeyable: set[str] = set()
    keyed_structures: set[str] = set()
    for part in (train, validation):
        for column in ("drug1_smiles", "drug2_smiles"):
            for smiles in part[column].unique():
                text = str(smiles)
                structure = canonical_smiles(text) or text
                block = skeleton(text)
                if block is None:
                    unkeyable.add(structure)
                else:
                    seen.add(block)
                    keyed_structures.add(structure)

    payload = {
        "checkpoint_split": SERVED_SPLIT,
        "dataset": str(DATASET.relative_to(ROOT)),
        "skeleton_prefix_len": SKELETON_PREFIX_LEN,
        "n_skeletons": len(seen),
        "unparsable_smiles": len(unkeyable),
        "unkeyable_smiles": sorted(unkeyable),
        "keyable_structures": len(keyed_structures),
        "block_collisions": len(keyed_structures) - len(seen),
        "transductive_auroc": TRANSDUCTIVE_AUROC,
        "inductive_auroc": INDUCTIVE_AUROC,
        "inductive_auroc_sd": INDUCTIVE_AUROC_SD,
        "inductive_seeds": INDUCTIVE_SEEDS,
        "note": (
            "Skeletons seen in the served checkpoint's own train or validation "
            "fold. A pair where both skeletons appear here is transductive: "
            "its score reflects memorisation as much as chemistry. "
            "transductive_auroc is the served checkpoint's own test score; "
            "inductive_auroc is the five-seed retraining sweep of 19 Nov 2026 "
            "(runs_kaggle/seed_variance.json), because for unseen drugs the "
            "API answers from this same checkpoint and no cold-start artifact "
            "is loaded, so the architecture's measured generalisation is the "
            "only honest expectation to report."
        ),
        "skeletons": sorted(seen),
    }
    OUTPUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUTPUT} with {len(seen)} skeletons "
          f"({len(unkeyable)} unkeyable molecules skipped, "
          f"{len(keyed_structures) - len(seen)} block collisions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
