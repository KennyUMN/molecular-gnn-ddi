"""Compute the EDA numbers for the reports from data/tdc_drugbank_ddi.csv.

Writes data/eda_stats.json. Every EDA figure in the docs, slides and notebook
must come from this file.

    .venv/bin/python data/compute_eda_stats.py
"""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))


def describe(values):
    a = np.asarray(values, dtype=float)
    return {k: round(float(v), 2) for k, v in
            {"mean": a.mean(), "std": a.std(), "median": np.median(a), "min": a.min(), "max": a.max()}.items()}


def main():
    df = pd.read_csv(os.path.join(HERE, "tdc_drugbank_ddi.csv"))
    drugs = pd.concat([df[["drug1_name", "drug1_smiles"]].set_axis(["name", "smiles"], axis=1),
                       df[["drug2_name", "drug2_smiles"]].set_axis(["name", "smiles"], axis=1)]).drop_duplicates("name")
    mols = {r.name: Chem.MolFromSmiles(r.smiles) for r in drugs.itertuples()}
    bad = {n for n, m in mols.items() if m is None}
    ok = [m for m in mols.values() if m is not None]

    elements = Counter(a.GetSymbol() for m in ok for a in m.GetAtoms())
    total = sum(elements.values())
    halogen = sum(elements[x] for x in ("F", "Cl", "Br", "I"))
    mw = [Descriptors.MolWt(m) for m in ok]
    lipinski0 = sum(Descriptors.MolWt(m) <= 500 and Crippen.MolLogP(m) <= 5 and Lipinski.NumHDonors(m) <= 5
                    and Lipinski.NumHAcceptors(m) <= 10 for m in ok)
    rows_ok = df[~df.drug1_name.isin(bad) & ~df.drug2_name.isin(bad)]
    degree = pd.concat([df.drug1_name, df.drug2_name]).value_counts()

    stats = {
        "n_rows": int(len(df)), "n_pos": int(df.interaction.sum()), "n_neg": int((df.interaction == 0).sum()),
        "n_drugs": int(len(mols)), "n_unparseable_drugs": len(bad), "unparseable_drugs": sorted(bad),
        "n_rows_usable": int(len(rows_ok)), "n_rows_dropped_unparseable": int(len(df) - len(rows_ok)),
        "heavy_atoms": describe([m.GetNumHeavyAtoms() for m in ok]),
        "mol_weight": describe(mw),
        "rings": describe([rdMolDescriptors.CalcNumRings(m) for m in ok]),
        "logp": describe([Crippen.MolLogP(m) for m in ok]),
        "tpsa": describe([rdMolDescriptors.CalcTPSA(m) for m in ok]),
        "bonds_per_atom": describe([m.GetNumBonds() / max(m.GetNumAtoms(), 1) for m in ok]),
        "pct_mw_below_500": round(100 * float(np.mean(np.array(mw) < 500)), 1),
        "pct_lipinski_zero_violations": round(100 * lipinski0 / len(ok), 1),
        "element_share_pct": {e: round(100 * elements[e] / total, 2) for e in ("C", "O", "N", "S")}
        | {"halogen": round(100 * halogen / total, 2)},
        "pairs_per_drug": describe(degree.values),
    }
    json.dump(stats, open(os.path.join(HERE, "eda_stats.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "unparseable_drugs"}, indent=1))


if __name__ == "__main__":
    main()
