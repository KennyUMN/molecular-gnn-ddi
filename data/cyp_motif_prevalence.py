"""Measure how discriminative the CYP450 SMARTS panel in src/explain.py actually is.

The panel is used as the metabolic axis of the explanation. A motif that fires
on half the drug library cannot explain why one specific pair interacts, so this
script reports, for the shipped dataset:

  * prevalence of every motif across the unique drugs,
  * the share of drugs with no motif at all,
  * AUROC of two motif-only scores against the interaction label, which bounds
    how much of the label the panel could possibly account for.

Writes data/cyp_motif_stats.json. Any document that characterises the panel's
explanatory strength must cite this file.

    .venv/bin/python data/cyp_motif_prevalence.py
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from src.dataset import split_dataset  # noqa: E402
from src.explain import CYP450_SMARTS, match_cyp_substructures  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# match_cyp_substructures renames this key when the 5-7A distance rule fires.
DISTANCE_RULE_KEY = "CYP2D6_basic_amine"
DISTANCE_RULE_REPORTED_AS = "CYP2D6_basic_amine_5_7A"

SCORED_SPLITS = ("random", "cold_start")


def motif_families(motifs):
    """The CYP enzyme families a drug's motifs implicate, e.g. {'CYP2D6'}."""
    return {name.split("_")[0] for name in motifs}


def main():
    df = pd.read_csv(os.path.join(HERE, "tdc_drugbank_ddi.csv"))
    drugs = sorted(set(df.drug1_smiles) | set(df.drug2_smiles))
    motifs = {s: set(match_cyp_substructures(s)["cyp_matches"]) for s in drugs}

    hits = Counter()
    for found in motifs.values():
        hits.update(found)
    n_drugs = len(drugs)
    no_motif = sum(1 for found in motifs.values() if not found)

    reported_keys = [
        DISTANCE_RULE_REPORTED_AS if k == DISTANCE_RULE_KEY else k for k in CYP450_SMARTS
    ]
    prevalence = {
        key: {"drugs": hits[key], "prevalence_pct": round(100 * hits[key] / n_drugs, 2)}
        for key in reported_keys
    }

    label_auroc = {}
    for split_type in SCORED_SPLITS:
        _, _, test_df = split_dataset(df, split_type=split_type)
        y = test_df.interaction.values
        pairs = list(zip(test_df.drug1_smiles, test_df.drug2_smiles))
        shared_family = np.array(
            [len(motif_families(motifs[a]) & motif_families(motifs[b])) for a, b in pairs],
            dtype=float,
        )
        motif_count = np.array([len(motifs[a]) + len(motifs[b]) for a, b in pairs], dtype=float)
        label_auroc[split_type] = {
            "n_test_pairs": int(len(y)),
            "shared_cyp_family_auroc": round(float(roc_auc_score(y, shared_family)), 4),
            "motif_count_auroc": round(float(roc_auc_score(y, motif_count)), 4),
        }

    stats = {
        "unique_drugs": n_drugs,
        "drugs_without_any_motif": no_motif,
        "drugs_without_any_motif_pct": round(100 * no_motif / n_drugs, 2),
        "never_matching_motifs": sorted(k for k in reported_keys if hits[k] == 0),
        "motif_prevalence": prevalence,
        "label_association": label_auroc,
    }
    json.dump(stats, open(os.path.join(HERE, "cyp_motif_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
