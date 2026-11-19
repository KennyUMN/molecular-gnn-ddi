"""Rebuild the DDI table on structure keys with degree-matched negatives.

Audit recommendations 5 and 14 ask for one rebuild that fixes two separate
defects of `data/tdc_drugbank_ddi.csv`:

* **Accession keys are not chemistry keys (Sec 2.3).** 1,706 DrugBank accessions
  map to 1,678 molecules under the project's own stereo-insensitive
  `canonical_smiles`, so 6,814 chemical pairs appear more than once, 580 of them
  with contradictory labels, and 17 "interactions" are one molecule paired with
  itself through two accessions. No model can be right on those rows.
* **Uniform negatives leave drug frequency predictive (Sec 1).** A degree-only
  baseline that reads no atom reaches AUROC 0.8627 on the shipped table.

This script does the rebuild offline from the shipped CSV instead of re-fetching
TDC: the positive edges are the asset, and re-deriving them from the network
would change the dataset for reasons unrelated to either defect. Negatives are
redrawn with the degree-matched strategy of `build_tdc_dataset.sample_negatives`
over the structure universe, which by construction can produce neither a
self-pair nor a contradiction with a positive.

The output is written next to the input, never over it, so the published numbers
stay reproducible from the original table:

    .venv/bin/python data/rebuild_structure_keyed_dataset.py \
        --in data/tdc_drugbank_ddi.csv \
        --out data/tdc_drugbank_ddi_structkeyed.csv \
        --stats data/structure_keyed_rebuild_stats.json
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import canonical_smiles  # noqa: E402

NEGATIVE_DESCRIPTION = "No known interaction (sampled negative)"


def structure_representatives(df):
    """canonical SMILES -> (representative accession, its SMILES, member ids).

    The representative is the lexicographically smallest accession in the group,
    so the mapping is stable across runs and machines; `canonical_smiles` is the
    project's own key, which is what the model actually sees.
    """
    members = {}
    for name, smiles in pd.concat([
        df[["drug1_name", "drug1_smiles"]].rename(
            columns={"drug1_name": "name", "drug1_smiles": "smiles"}),
        df[["drug2_name", "drug2_smiles"]].rename(
            columns={"drug2_name": "name", "drug2_smiles": "smiles"}),
    ]).drop_duplicates(subset="name").itertuples(index=False):
        key = canonical_smiles(smiles)
        if key is None:
            continue
        members.setdefault(key, []).append((name, smiles))

    reps = {}
    for key, pairs in members.items():
        pairs.sort()
        reps[key] = {"id": pairs[0][0], "smiles": pairs[0][1],
                     "members": [p[0] for p in pairs]}
    return reps


def positive_structure_edges(df, reps, by_name):
    """Deduplicated positive edges in structure space, plus what was discarded."""
    edges, severity, description = {}, {}, {}
    dropped_self, dropped_duplicate, dropped_unparsable = 0, 0, 0
    for row in df[df.interaction == 1].itertuples(index=False):
        k1, k2 = by_name.get(row.drug1_name), by_name.get(row.drug2_name)
        if k1 is None or k2 is None:
            dropped_unparsable += 1
            continue
        if k1 == k2:
            dropped_self += 1
            continue
        edge = (k1, k2) if k1 < k2 else (k2, k1)
        if edge in edges:
            dropped_duplicate += 1
            continue
        edges[edge] = True
        severity[edge] = row.severity
        description[edge] = row.description
    return edges, severity, description, {
        "positive_rows_in": int((df.interaction == 1).sum()),
        "dropped_self_pairs": dropped_self,
        "dropped_duplicate_structure_pairs": dropped_duplicate,
        "dropped_unparsable_endpoint": dropped_unparsable,
        "positive_structure_edges": len(edges),
    }


def degree_matched_negatives(keys, positives, n, rng):
    """Negatives whose marginal endpoint-degree distribution matches positives.

    Same strategy as `build_tdc_dataset.sample_negatives`, re-stated over
    structure keys rather than accessions: importing it would drag PyTDC in.
    """
    degree = Counter()
    for a, b in positives:
        degree[a] += 1
        degree[b] += 1
    pool = [k for k in keys if degree[k] > 0]
    weights = [degree[k] for k in pool]
    if not pool:
        raise ValueError("no structure has a positive edge; cannot degree-match")

    negatives = set()
    max_attempts = max(1000, n * 100)
    for _ in range(max_attempts):
        if len(negatives) >= n:
            break
        a, b = rng.choices(pool, weights=weights, k=2)
        if a == b:
            continue
        edge = (a, b) if a < b else (b, a)
        if edge in positives or edge in negatives:
            continue
        negatives.add(edge)
    if len(negatives) < n:
        raise RuntimeError(
            f"degree-matched sampling produced {len(negatives)} of {n} negatives; "
            "the unseen-pair space is too small for this structure universe")
    return negatives


def degree_only_auroc(edges, labels):
    """AUROC of a score that reads no atom: log(deg(a)) + log(deg(b)).

    Degrees are counted from positives only, which is what a model trained on
    this table can see. This is the shortcut Sec 1 measured; it is reported
    before and after so the rebuild's effect on it is visible.
    """
    degree = Counter()
    for (a, b), y in zip(edges, labels):
        if y == 1:
            degree[a] += 1
            degree[b] += 1
    scores = np.array([np.log1p(degree[a]) + np.log1p(degree[b]) for a, b in edges])
    y = np.asarray(labels)
    if len(np.unique(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores))


def audit_table(table):
    """Count the three defects in a finished table, so the output can prove it.

    Claiming the rebuild removed them is not the same as measuring that it did:
    these counts are read back off the written rows, by the same structure key.
    """
    labels, self_pairs, unkeyable = {}, set(), 0
    for row in table.itertuples(index=False):
        if not isinstance(row.drug1_name, str) or not isinstance(row.drug2_name, str):
            unkeyable += 1
            continue
        edge = tuple(sorted((row.drug1_name, row.drug2_name)))
        if edge[0] == edge[1]:
            self_pairs.add(edge)
            continue
        entry = labels.setdefault(edge, {"labels": set(), "rows": 0})
        entry["labels"].add(int(row.interaction))
        entry["rows"] += 1
    # Counted per distinct pair, not per row: a pair seen three times with mixed
    # labels is one contradiction. Sec 2.3 of the audit counts it the same way.
    return {
        "self_pairs": len(self_pairs),
        "duplicate_pairs": sum(1 for e in labels.values() if e["rows"] > 1),
        "contradictory_pairs": sum(1 for e in labels.values() if len(e["labels"]) > 1),
        "distinct_pairs": len(labels),
        "unkeyable_rows": unkeyable,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--out", default="data/tdc_drugbank_ddi_structkeyed.csv")
    ap.add_argument("--stats", default="data/structure_keyed_rebuild_stats.json")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if os.path.abspath(a.src) == os.path.abspath(a.out):
        raise SystemExit("refusing to overwrite the input table")

    df = pd.read_csv(a.src)
    reps = structure_representatives(df)
    by_name = {name: key for key, rep in reps.items() for name in rep["members"]}

    positives, severity, description, stats = positive_structure_edges(df, reps, by_name)
    rng = random.Random(a.seed)
    negatives = degree_matched_negatives(sorted(reps), set(positives),
                                         len(positives), rng)

    rows = []
    for edge, label in [(e, 1) for e in positives] + [(e, 0) for e in negatives]:
        a_key, b_key = edge
        rows.append({
            "drug1_name": reps[a_key]["id"],
            "drug1_smiles": reps[a_key]["smiles"],
            "drug2_name": reps[b_key]["id"],
            "drug2_smiles": reps[b_key]["smiles"],
            "interaction": label,
            "severity": severity.get(edge) if label else None,
            "description": description.get(edge) if label else NEGATIVE_DESCRIPTION,
        })
    out = pd.DataFrame(rows).sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)

    old_edges, old_labels = [], []
    for row in df.itertuples(index=False):
        old_edges.append((row.drug1_name, row.drug2_name))
        old_labels.append(int(row.interaction))
    new_edges = [(r["drug1_name"], r["drug2_name"]) for r in rows]
    new_labels = [r["interaction"] for r in rows]

    stats.update({
        "source": a.src,
        "output": a.out,
        "seed": a.seed,
        "accessions_in": int(pd.concat([df.drug1_name, df.drug2_name]).nunique()),
        "structures_out": len(reps),
        "structure_twin_groups": sum(1 for r in reps.values() if len(r["members"]) > 1),
        "negative_structure_edges": len(negatives),
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "label_balance_out": {str(k): int(v) for k, v in
                              out.interaction.value_counts().items()},
        "degree_only_auroc_in": degree_only_auroc(old_edges, old_labels),
        "degree_only_auroc_out": degree_only_auroc(new_edges, new_labels),
        "negative_sampling": "degree_matched",
        "identity_key": "canonical_smiles (stereo-insensitive)",
        "defects_in": audit_table(df.assign(
            drug1_name=df.drug1_smiles.map(canonical_smiles),
            drug2_name=df.drug2_smiles.map(canonical_smiles))),
        "defects_out": audit_table(out),
    })
    os.makedirs(os.path.dirname(a.stats) or ".", exist_ok=True)
    with open(a.stats, "w") as fh:
        json.dump(stats, fh, indent=2)
        fh.write("\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
