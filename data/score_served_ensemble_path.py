"""Score the ensemble the API actually serves, through the API's own function.

Audit 8.7 recorded the lesson this script exists to act on: section 7.6 shipped
with every test green and was still wrong, because the tests verified that a
calibrator was applied correctly rather than that the correct calibrator was
applied. The served ensemble carries the same exposure. Its tests pin the three
checkpoint paths, that they differ, that they exist, and that a call returns a
mean with its members — none of them scores it. A bag assembled from the right
files can still serve a degraded probability if the API featurises a pair
differently from the way training did, and nothing structural would notice.

So this calls api.app.cold_start_ensemble_probability on every cold-start test
pair, one pair at a time exactly as a request would, and compares the AUROC to
the batched measurement of audit 8.7 (bag 0.7722 on this same test set).
Agreement means the serving path is the measured path.

The whole test set is scored rather than a sample for a reason worth keeping: a
600-pair sample of it scored 0.7278 through this very function, which looks
like a serious serving defect until the batched bag is run on the same 600
pairs and also returns 0.7278. Entity-split AUROC moves that much between
subsamples because the pairs are clustered by drug, so a sampled comparison
cannot tell a broken serving path from an unlucky draw.

Writes runs_kaggle/served_ensemble_path_scores.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import cold_start_ensemble_probability  # noqa: E402
from src.dataset import split_dataset  # noqa: E402

SPLIT = "cold_start"
OUTPUT = ROOT / "runs_kaggle" / "served_ensemble_path_scores.json"
# Audit 8.7's batched figure for the same bag on this same test set.
BATCHED_BAG_AUROC = 0.7722
# Tight on purpose: same weights, same pairs, same featuriser, so anything
# beyond float noise means the request path is not the measured path.
AGREEMENT_TOLERANCE = 0.002


def _test_frame():
    frame = pd.read_csv(ROOT / "data" / "tdc_drugbank_ddi.csv")
    _, _, test = split_dataset(frame, SPLIT)
    return test


def _score_through_the_api(frame):
    """Call the serving function once per pair, as a request would."""
    labels, bags, members = [], [], []
    failures = 0
    for row in frame.itertuples():
        bag, per_seed = cold_start_ensemble_probability(
            row.drug1_smiles, row.drug2_smiles
        )
        if bag is None:
            failures += 1
            continue
        labels.append(float(row.interaction))
        bags.append(bag)
        members.append(per_seed)
    return (np.array(labels), np.array(bags), np.array(members), failures)


def main():
    test = _test_frame()
    labels, bags, members, failures = _score_through_the_api(test)
    if len(labels) == 0:
        raise SystemExit("the serving function returned no probability at all")

    member_aurocs = [
        float(roc_auc_score(labels, members[:, i]))
        for i in range(members.shape[1])
    ]
    bag_auroc = float(roc_auc_score(labels, bags))
    result = {
        "split": SPLIT,
        "why": (
            "audit 8.7: tests proved the right files were loaded, not that the "
            "served probability reproduces the measured bag"
        ),
        "path": "api.app.cold_start_ensemble_probability, one pair per call",
        "n_requested": int(len(test)),
        "n_scored": int(len(labels)),
        "serving_failures": int(failures),
        "bag_auroc": bag_auroc,
        "member_aurocs": member_aurocs,
        "bag_beats_every_member": bool(
            bag_auroc > max(member_aurocs)
        ),
        "mean_member_std": float(members.std(axis=1).mean()),
        "batched_bag_auroc_published": BATCHED_BAG_AUROC,
        "gap_to_published": float(bag_auroc - BATCHED_BAG_AUROC),
        "agrees_with_published": bool(
            abs(bag_auroc - BATCHED_BAG_AUROC) <= AGREEMENT_TOLERANCE
        ),
        "agreement_tolerance": AGREEMENT_TOLERANCE,
        "subsample_warning": (
            "a 600-pair sample of this same test set scored 0.7278 through "
            "this function and 0.7278 batched; entity-split AUROC is too "
            "sample-sensitive to compare on a subset"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
