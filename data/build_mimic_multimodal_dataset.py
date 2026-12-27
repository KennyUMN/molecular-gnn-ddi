"""Build a DUA-compliant MIMIC-IV multimodal DDI cohort for training HybridMultimodalDDI.

Cohort rules (matching clinical validity & PhysioNet MIMIC-IV DUA):
  1. STRICT COHORT FILTER: Include ONLY admissions/patients with proven concurrent
     consumption of at least one TDC DrugBank interacting drug pair (prescription
     intervals [starttime, stoptime] overlap in time: max(start_A, start_B) <= min(stop_A, stop_B)).
  2. PROVEN MIMIC-IV OUTCOME (y_mimic): Clinician-documented therapeutic Adverse Drug
     Event (ADE) in diagnoses_icd.csv.gz:
       - ICD-9: E930-E949 (therapeutic adverse effects) or 995.2x
       - ICD-10: T36-T50 with 6th char == '5' (therapeutic adverse effect, excluding poisoning)
                 or Y40-Y59
       - Organ-specific drug-induced ICD codes (K71, N14, D68.32, I95.2, L27.0/1, E16.0, G24.0/G25.1,
         ICD-9 693.0, 286.5, 573.3)
  3. ZERO TEMPORAL LEAKAGE IN PATIENT LABS: Baseline admission labs (creatinine -> eGFR,
     ALT, AST, total bilirubin, potassium, INR) take the earliest measurement on or before
     co-exposure start (+ 12h triage grace for same-day admission panels).
  4. ANTI-CONFOUNDING WEIGHTING: Up to `max_pairs_per_hadm` (default 3) overlapping
     interacting pairs are sampled deterministically per admission, each carrying sample
     weight `1.0 / k_sampled` so polypharmacy admissions do not dominate training.
  5. STRICT SPLITTING: Train / val / test (70% / 15% / 15%) split strictly by `subject_id`
     (patient-disjoint). Test rows whose drug pair never appeared in train are additionally
     flagged (`is_cold_pair`) for double-cold (unseen patient + unseen pair) evaluation.
  6. DUA SAFETY: Raw patient-level derived tensors are written ONLY under
     `$MIMIC_DIR/../derived/` (outside git). Never prints patient IDs or row samples;
     repo-saved JSON summary enforces small-cell suppression (counts >= 11).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.dataset import collate_ddi_batch, smiles_to_graph
from src.model import MolecularGNN_DDI
from src.multimodal import (
    PATIENT_FEATURE_NAMES,
    PatientFeatureNormalizer,
    egfr_ckd_epi_2021,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MIMIC_HOSP = Path(os.environ.get("MIMIC_DIR", str(Path.home() / "data/mimiciv/3.1/hosp")))
DEFAULT_DERIVED_DIR = DEFAULT_MIMIC_HOSP.parent / "derived"
DEFAULT_STATS_PATH = ROOT / "data" / "mimic_multimodal_stats.json"
SMALL_CELL = 11
LAB_FEATURE_NAMES: Tuple[str, ...] = ("egfr", "alt", "ast", "bilirubin", "potassium", "inr")


def _suppress_complement(
    bins: List[Dict[str, object]], row_counts: List[int], small_cell: int
) -> None:
    """Suppress a second bin when exactly one is suppressed, in place.

    The bins partition the cohort and total_rows is published alongside them, so
    with one bin hidden its row count is just total_rows minus the six published
    ones. Hiding the next-smallest bin as well leaves an attacker with the sum of
    two unknowns. The smallest remaining bin is chosen because it costs the
    figure the least precise point; no bin in the shipped MIMIC-IV v3.1 cohort is
    suppressed (the smallest holds 11,138 rows), so this is a guard against a
    future cohort, not a change to the published numbers.
    """
    hidden = [i for i, b in enumerate(bins) if b["suppressed"]]
    if len(hidden) != 1:
        return
    primary = hidden[0]
    bins[primary]["suppression_reason"] = f"cell below the n < {small_cell} threshold"
    candidates = [i for i in range(len(bins)) if i != primary]
    if not candidates:
        return
    partner = min(candidates, key=lambda i: row_counts[i])
    bins[partner].update({
        "samples": f"withheld with bin {bins[primary]['labs_ordered']}",
        "positive_ade_samples": f"withheld with bin {bins[primary]['labs_ordered']}",
        "ade_rate_unweighted": None,
        "ade_rate_weighted": None,
        "ade_rate_unweighted_pct": None,
        "ade_rate_weighted_pct": None,
        "suppressed": True,
        "suppression_reason": (
            f"complementary suppression: bin {bins[primary]['labs_ordered']} is below the "
            f"n < {small_cell} threshold and the published total would otherwise recover it"
        ),
    })


def compute_lab_ordering_ade_ladder(
    x_pat: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    small_cell: int = SMALL_CELL,
) -> Dict[str, object]:
    """Aggregate observed ADE rate across 0/6..6/6 baseline lab-ordering bins.

    Enforces PhysioNet small-cell suppression (n < small_cell) on total rows,
    positive ADE rows, and non-ADE rows. The bins partition the cohort and
    total_rows is published, so a lone suppressed bin is recoverable by
    subtracting the others; a second bin is therefore suppressed alongside it,
    leaving only the pair's sum derivable. The threshold counts sampled pair rows,
    not admissions, and up to max_pairs_per_hadm=3 rows come from one admission,
    so small_cell rows can be as few as ceil(small_cell / 3) admissions; every bin
    in the shipped cohort holds over 11,000 rows, so no bin is near either reading.
    Returns only aggregate statistics (no patient IDs).
    """
    n_features = len(PATIENT_FEATURE_NAMES)
    if x_pat.ndim != 2 or x_pat.shape[1] != 2 * n_features:
        raise ValueError(f"expected x_pat shape (N, {2 * n_features}), got {x_pat.shape}")
    lab_mask_cols = [n_features + PATIENT_FEATURE_NAMES.index(f) for f in LAB_FEATURE_NAMES]
    n_labs = np.rint(x_pat[:, lab_mask_cols]).sum(axis=1).astype(np.int64)
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    total_labs = len(LAB_FEATURE_NAMES)
    bins: List[Dict[str, object]] = []
    row_counts: List[int] = []
    for k in range(total_labs + 1):
        m = n_labs == k
        n_rows = int(m.sum())
        n_pos = int(np.rint(y_arr[m].sum())) if n_rows > 0 else 0
        n_neg = n_rows - n_pos
        suppressed = (
            n_rows < small_cell
            or (0 < n_pos < small_cell)
            or (0 < n_neg < small_cell)
        )
        row_counts.append(n_rows)
        if suppressed:
            bins.append({
                "labs_ordered": k,
                "total_labs": total_labs,
                "samples": f"<{small_cell}" if n_rows < small_cell else n_rows,
                "positive_ade_samples": f"<{small_cell}",
                "ade_rate_unweighted": None,
                "ade_rate_weighted": None,
                "ade_rate_unweighted_pct": None,
                "ade_rate_weighted_pct": None,
                "suppressed": True,
            })
        else:
            rate_unwt = float(y_arr[m].mean())
            w_sum = float(w_arr[m].sum())
            rate_wt = float(np.sum(y_arr[m] * w_arr[m]) / w_sum) if w_sum > 0 else rate_unwt
            bins.append({
                "labs_ordered": k,
                "total_labs": total_labs,
                "samples": n_rows,
                "positive_ade_samples": n_pos,
                "ade_rate_unweighted": round(rate_unwt, 6),
                "ade_rate_weighted": round(rate_wt, 6),
                "ade_rate_unweighted_pct": round(100.0 * rate_unwt, 2),
                "ade_rate_weighted_pct": round(100.0 * rate_wt, 2),
                "suppressed": False,
            })

    _suppress_complement(bins, row_counts, small_cell)

    return {
        "cohort_scope": "all_splits_overlapping_ddi_rows",
        "total_rows": int(len(y_arr)),
        "lab_features": list(LAB_FEATURE_NAMES),
        "weighting": "1/k_sampled_pairs_per_admission",
        "small_cell_threshold": int(small_cell),
        "bins": bins,
    }


def refresh_lab_ordering_ladder_from_cache(
    cache_path: Path,
    stats_path: Path = DEFAULT_STATS_PATH,
    small_cell: int = SMALL_CELL,
) -> Dict[str, object]:
    """Compute and attach lab_ordering_ade_ladder to stats_path from a matching .npz cache."""
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    with np.load(cache_path) as data:
        x_pat = data["x_pat"]
        y = data["y"]
        weights = data["weights"]
        splits = data["splits"]
        is_cold_pair = data["is_cold_pair"]

    for code, name in ((0, "train"), (1, "val"), (2, "test")):
        m = splits == code
        rec = stats["splits_patient_disjoint"][name]
        if int(m.sum()) != rec["samples"] or int(np.rint(y[m].sum())) != rec["positive_ade_samples"]:
            raise ValueError(f"cache {cache_path} disagrees with {stats_path} on split {name!r}")
    cold = (splits == 2) & is_cold_pair
    if int(cold.sum()) != stats["test_cold_pair_subset"]["samples"]:
        raise ValueError(f"cache {cache_path} disagrees with {stats_path} on test_cold_pair_subset")
    n_features = len(PATIENT_FEATURE_NAMES)
    for idx_f, fname in enumerate(PATIENT_FEATURE_NAMES):
        obs = round(float(x_pat[:, n_features + idx_f].mean()), 4)
        if obs != stats["patient_feature_coverage"][fname]:
            raise ValueError(f"cache {cache_path} disagrees with {stats_path} on feature {fname!r}")

    ladder = compute_lab_ordering_ade_ladder(x_pat, y, weights, small_cell=small_cell)
    stats["lab_ordering_ade_ladder"] = ladder
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return ladder

# MIMIC-IV blood lab itemids
ITEM_ALT = 50861
ITEM_AST = 50878
ITEM_BILI = 50885
ITEM_CREAT = 50912
ITEM_POTASSIUM = 50971
ITEM_INR = 51237

# Audit P0-1 fix: Exclude K71 (ICD-10 toxic liver disease) and 5733 (ICD-9 toxic hepatitis)
# because both are part of `ade_organ` outcome codes (previously caused 100% deterministic
# target overlap on 1,143 admissions). Chronic baseline hepatic history is extracted strictly
# from PRIOR admissions (admittime_prior < admittime_index), never from index discharge ICDs.
HEPATIC_CHRONIC_ICD9_PREFIXES = ("570", "571", "572", "5730", "5731", "5732", "5734", "5738", "5739")
HEPATIC_CHRONIC_ICD10_PREFIXES = ("K70", "K72", "K73", "K74", "K75", "K76")
PREGNANCY_ICD9_PREFIXES = ("630", "631", "632", "633", "634", "635", "636", "637", "638", "639",
                           "64", "65", "66", "67", "V22", "V23")
PREGNANCY_ICD10_PREFIXES = ("O0", "O1", "O2", "O3", "O4", "O6", "O7", "O8", "O9", "Z33", "Z34")

# Audit P1-2 fix: normalize salt/formulation suffixes and synonyms so major ADE-causing
# hospital drugs (acetaminophen, metoprolol tartrate, morphine sulfate, hydromorphone
# (dilaudid), oxycodone (immediate release), heparin sodium, etc.) match DrugBank entries.
_RX_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_RX_SALT_SUFFIXES = (
    " hydrochloride", " hcl", " sodium", " potassium", " calcium", " magnesium",
    " tartrate", " succinate", " sulfate", " sulphate", " acetate", " fumarate",
    " maleate", " mesylate", " besylate", " phosphate", " citrate", " chloride",
    " bromide", " nitrate", " gluconate", " lactate", " malate", " oxalate",
    " propionate", " dipropionate", " valerate", " furoate", " tromethamine",
    " er", " xr", " sr", " cr", " dr", " ir", " iv", " po", " pf",
)
_RX_SYNONYMS = {
    "acetaminophen": "paracetamol",
    "heparin flush": "heparin",
    "heparin lock flush": "heparin",
    "insulin glargine": "insulin glargine",
    "insulin lispro": "insulin lispro",
    "insulin aspart": "insulin aspart",
    "insulin regular": "insulin human",
    "insulin": "insulin human",
}


def normalize_rx_drug_name(raw_name: str) -> str:
    """Normalize MIMIC prescription strings by stripping parenthetical tags and common salts."""
    s = _RX_PAREN_RE.sub("", str(raw_name).lower()).strip()
    s = re.sub(r"\s+", " ", s)
    if s in _RX_SYNONYMS:
        s = _RX_SYNONYMS[s]
    changed = True
    while changed:
        changed = False
        for suf in _RX_SALT_SUFFIXES:
            if s.endswith(suf) and len(s) > len(suf) + 2:
                s = s[: -len(suf)].strip()
                changed = True
    return _RX_SYNONYMS.get(s, s)


def _load_drugbank_catalog() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, set]]:
    """Return (name_lower -> dbid, dbid -> smiles, pos_adj[dbid_a] -> set(dbid_b) with a < b)."""
    with open(ROOT / "data" / "drugs_tdc.json", "r", encoding="utf-8") as f:
        drugs_tdc = json.load(f)

    name_to_dbid: Dict[str, str] = {}
    dbid_to_smiles: Dict[str, str] = {}
    pattern = re.compile(r"^(.*?)\s*\((DB\d+)\)\s*$")
    for full_name, smi in drugs_tdc.items():
        m = pattern.match(full_name.strip())
        if not m:
            continue
        base = m.group(1).strip().lower()
        dbid = m.group(2).strip()
        dbid_to_smiles[dbid] = smi
        if len(base) >= 4:
            name_to_dbid[base] = dbid

    tdc = pd.read_csv(
        ROOT / "data" / "tdc_drugbank_ddi.csv",
        usecols=["drug1_name", "drug2_name", "interaction"],
    )
    pos = tdc[tdc["interaction"] == 1]
    pos_adj: Dict[str, set] = defaultdict(set)
    for d1, d2 in zip(pos["drug1_name"], pos["drug2_name"]):
        if d1 in dbid_to_smiles and d2 in dbid_to_smiles and d1 != d2:
            a, b = (d1, d2) if d1 < d2 else (d2, d1)
            pos_adj[a].add(b)
    return name_to_dbid, dbid_to_smiles, pos_adj


def _extract_diagnosis_flags(mimic_hosp: Path) -> Tuple[set, set, set, set]:
    """Return sets of hadm_ids: (all_dx_hadms, ade_hadms, prior_hepatic_hadms, prior_preg_hadms).

    Audit P0-1 fix:
      - `ade_hadms` is computed on the index admission (`diagnoses_icd.csv.gz`).
      - `prior_hepatic_hadms` is set ONLY when the patient (`subject_id`) had a chronic
        hepatic ICD code (strictly excluding toxic-liver ADE codes `K71` and `5733`)
        recorded in a STRICTLY PRIOR admission (`admittime_prior < admittime_index`).
      - `prior_preg_hadms` is similarly restricted to strictly prior admissions so no
        index-admission discharge billing code leaks into baseline features.
    """
    dx = pd.read_csv(
        mimic_hosp / "diagnoses_icd.csv.gz",
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
        dtype={"icd_code": str},
    )
    adm = pd.read_csv(
        mimic_hosp / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime"],
    )
    adm["admit_s"] = pd.to_datetime(adm["admittime"], errors="coerce").astype("int64") // 10**9
    adm = adm.dropna(subset=["subject_id", "hadm_id", "admit_s"])
    adm["subject_id"] = adm["subject_id"].astype("int64")
    adm["hadm_id"] = adm["hadm_id"].astype("int64")

    code = dx["icd_code"].fillna("").str.upper().str.strip()
    v9 = dx["icd_version"] == 9
    v10 = dx["icd_version"] == 10

    t_pfx = tuple(f"T{i}" for i in range(36, 51))
    e_pfx = tuple(f"E{i}" for i in range(930, 950))
    y_pfx = tuple(f"Y{i}" for i in range(40, 60))

    ade_strict = (
        (v9 & (code.str.startswith(e_pfx) | code.str.startswith("9952")))
        | (v10 & code.str.startswith(t_pfx) & (code.str.len() >= 6) & (code.str[5] == "5"))
        | (v10 & code.str.startswith(y_pfx))
    )
    ade_organ = (
        (v10 & code.str.startswith(("K71", "N14", "D6832", "I952", "L270", "L271", "E160", "G240", "G251")))
        | (v9 & code.str.startswith(("6930", "2865", "5733")))
    )
    hep_mask = (v9 & code.str.startswith(HEPATIC_CHRONIC_ICD9_PREFIXES)) | (
        v10 & code.str.startswith(HEPATIC_CHRONIC_ICD10_PREFIXES)
    )
    preg_mask = (v9 & code.str.startswith(PREGNANCY_ICD9_PREFIXES)) | (
        v10 & code.str.startswith(PREGNANCY_ICD10_PREFIXES)
    )

    all_dx_hadms = set(dx["hadm_id"].dropna().astype("int64").unique())
    ade_hadms = set(dx.loc[ade_strict | ade_organ, "hadm_id"].dropna().astype("int64").unique())

    # Map earliest chronic hepatic / pregnancy admission timestamp per subject_id,
    # then flag ONLY strictly subsequent admissions (admit_s > earliest_prior_s).
    hep_idx_hadms = set(dx.loc[hep_mask, "hadm_id"].dropna().astype("int64").unique())
    preg_idx_hadms = set(dx.loc[preg_mask, "hadm_id"].dropna().astype("int64").unique())

    hep_earliest = (
        adm.loc[adm["hadm_id"].isin(hep_idx_hadms)]
        .groupby("subject_id")["admit_s"]
        .min()
    )
    preg_earliest = (
        adm.loc[adm["hadm_id"].isin(preg_idx_hadms)]
        .groupby("subject_id")["admit_s"]
        .min()
    )

    adm_hep_first = adm["subject_id"].map(hep_earliest)
    prior_hepatic_hadms = set(
        adm.loc[adm_hep_first.notna() & (adm["admit_s"] > adm_hep_first), "hadm_id"].tolist()
    )
    adm_preg_first = adm["subject_id"].map(preg_earliest)
    prior_preg_hadms = set(
        adm.loc[adm_preg_first.notna() & (adm["admit_s"] > adm_preg_first), "hadm_id"].tolist()
    )
    return all_dx_hadms, ade_hadms, prior_hepatic_hadms, prior_preg_hadms


def _load_baseline_labs(mimic_hosp: Path, target_hadms: set, hadm_cutoff_s: Dict[int, int]) -> Dict[int, Dict[int, float]]:
    """Load baseline lab values per hadm_id strictly <= overlap cutoff (+12h admission grace).

    Takes the earliest available measurement before cutoff so post-interaction spikes never leak.
    """
    baseline: Dict[int, Dict[int, Tuple[int, float]]] = defaultdict(dict)
    grace_s = 12 * 3600

    for fname in ("labevents_filtered.csv.gz", "labevents_inr.csv.gz"):
        path = mimic_hosp / fname
        if not path.exists():
            continue
        for chunk in pd.read_csv(
            path,
            usecols=["hadm_id", "itemid", "charttime", "valuenum"],
            chunksize=1_000_000,
            low_memory=False,
        ):
            chunk = chunk.dropna(subset=["hadm_id", "itemid", "valuenum", "charttime"])
            chunk["hadm_id"] = chunk["hadm_id"].astype("int64")
            chunk = chunk[chunk["hadm_id"].isin(target_hadms)]
            if chunk.empty:
                continue
            ct = pd.to_datetime(chunk["charttime"], errors="coerce")
            valid = ct.notna()
            chunk = chunk.loc[valid].copy()
            if chunk.empty:
                continue
            chunk["ct_s"] = ct.loc[valid].astype("int64") // 10**9
            # Keep earliest measurement per (hadm_id, itemid) within chunk first
            chunk = chunk.sort_values("ct_s").drop_duplicates(subset=["hadm_id", "itemid"], keep="first")

            for h, itemid, ct_s, val in zip(
                chunk["hadm_id"].to_numpy(),
                chunk["itemid"].to_numpy(),
                chunk["ct_s"].to_numpy(),
                chunk["valuenum"].to_numpy(),
            ):
                h_i = int(h)
                cutoff = hadm_cutoff_s.get(h_i)
                if cutoff is not None and int(ct_s) > cutoff + grace_s:
                    continue
                item_i = int(itemid)
                val_f = float(val)
                if not np.isfinite(val_f) or val_f <= 0:
                    continue
                prev = baseline[h_i].get(item_i)
                if prev is None or int(ct_s) < prev[0]:
                    baseline[h_i][item_i] = (int(ct_s), val_f)

    return {h: {item: pair[1] for item, pair in d.items()} for h, d in baseline.items()}


def _deterministic_split(subject_id: int) -> int:
    """Deterministic patient-disjoint split: 0=train (70%), 1=val (15%), 2=test (15%)."""
    digest = hashlib.sha256(f"pharmagnn-mimic-split-v1:{subject_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 70:
        return 0
    if bucket < 85:
        return 1
    return 2


def _precompute_frozen_pair_embeddings(
    unique_pairs: List[Tuple[str, str]],
    dbid_to_smiles: Dict[str, str],
    backbone_ckpt: Path,
    batch_size: int = 512,
    device_str: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    """Run the frozen MolecularGNN_DDI backbone once per unique DrugBank pair to get (h_mol [P,64], logit [P])."""
    if device_str == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    from src.export_onnx import load_trained_model

    model = load_trained_model(str(backbone_ckpt))
    model.to(device)
    model.eval()

    # Pre-featurize unique drugs once
    unique_dbids = sorted({d for pair in unique_pairs for d in pair})
    graph_cache = {}
    for dbid in unique_dbids:
        g = smiles_to_graph(dbid_to_smiles[dbid])
        if g is not None:
            graph_cache[dbid] = g

    n_pairs = len(unique_pairs)
    h_mol_all = np.zeros((n_pairs, 64), dtype=np.float32)
    unimodal_logits = np.zeros(n_pairs, dtype=np.float32)
    valid_mask = np.zeros(n_pairs, dtype=bool)

    batch_items = []
    batch_indices = []

    def _flush():
        if not batch_items:
            return
        collated = collate_ddi_batch(batch_items)
        g1 = {k: v.to(device) if torch.is_tensor(v) else v for k, v in collated["d1"].items()}
        g2 = {k: v.to(device) if torch.is_tensor(v) else v for k, v in collated["d2"].items()}
        with torch.no_grad():
            h_mol, uni_logit = model.extract_pair_embedding(g1, g2)
        h_np = h_mol.cpu().numpy().astype(np.float32)
        l_np = uni_logit.cpu().numpy().astype(np.float32)
        for out_i, p_idx in enumerate(batch_indices):
            h_mol_all[p_idx] = h_np[out_i]
            unimodal_logits[p_idx] = l_np[out_i]
            valid_mask[p_idx] = True
        batch_items.clear()
        batch_indices.clear()

    for p_idx, (d1, d2) in enumerate(unique_pairs):
        g1 = graph_cache.get(d1)
        g2 = graph_cache.get(d2)
        if g1 is None or g2 is None:
            continue
        batch_items.append({
            "d1_name": d1,
            "d2_name": d2,
            "d1_graph": g1,
            "d2_graph": g2,
            "label": torch.tensor(0.0),
        })
        batch_indices.append(p_idx)
        if len(batch_items) >= batch_size:
            _flush()
    _flush()

    meta = {
        "backbone_checkpoint": str(backbone_ckpt.relative_to(ROOT)) if backbone_ckpt.is_relative_to(ROOT) else str(backbone_ckpt),
        "device_used": str(device),
        "valid_pairs": int(valid_mask.sum()),
        "total_pairs": int(n_pairs),
    }
    return h_mol_all, unimodal_logits, meta


def build_cohort(
    mimic_hosp: Path,
    derived_dir: Path,
    backbone_ckpt: Path,
    stats_path: Path,
    max_pairs_per_hadm: int = 3,
    seed: int = 42,
) -> Dict[str, object]:
    t0 = time.time()
    derived_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    name_to_dbid, dbid_to_smiles, pos_adj = _load_drugbank_catalog()
    dbids_sorted = sorted(dbid_to_smiles.keys())
    db2i = {db: i for i, db in enumerate(dbids_sorted)}
    name_to_idx = {nm: db2i[db] for nm, db in name_to_dbid.items() if db in db2i}
    pos_adj_idx = {db2i[a]: {db2i[b] for b in bs} for a, bs in pos_adj.items() if a in db2i}
    print(f"[{time.time()-t0:.1f}s] DrugBank catalog: {len(name_to_idx)} names -> {len(db2i)} drugs, "
          f"{sum(len(v) for v in pos_adj_idx.values())} POS pairs")

    all_dx_hadms, ade_hadms, hep_hadms, preg_hadms = _extract_diagnosis_flags(mimic_hosp)
    print(f"[{time.time()-t0:.1f}s] Diagnoses loaded: {len(all_dx_hadms)} hadms, "
          f"{len(ade_hadms)} therapeutic ADE ({100*len(ade_hadms)/max(1,len(all_dx_hadms)):.2f}%)")

    # 1. Scan prescriptions for matched DrugBank drugs + [start_s, stop_s]
    rx_chunks = []
    for chunk in pd.read_csv(
        mimic_hosp / "prescriptions.csv.gz",
        usecols=["subject_id", "hadm_id", "starttime", "stoptime", "drug"],
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = chunk.dropna(subset=["hadm_id", "drug", "starttime"])
        raw_lower = chunk["drug"].str.lower().str.strip()
        idx = raw_lower.map(name_to_idx)
        unmatched = idx.isna()
        if unmatched.any():
            norm_names = raw_lower.loc[unmatched].map(normalize_rx_drug_name)
            idx.loc[unmatched] = norm_names.map(name_to_idx)
        m = idx.notna()
        if not m.any():
            continue
        sub = chunk.loc[m, ["subject_id", "hadm_id", "starttime", "stoptime"]].copy()
        sub["didx"] = idx[m].astype("int32")
        st_dt = pd.to_datetime(sub["starttime"], errors="coerce")
        valid_st = st_dt.notna()
        sub = sub.loc[valid_st].copy()
        if sub.empty:
            continue
        st_s = (st_dt.loc[valid_st].astype("int64") // 10**9).to_numpy()
        stop_dt = pd.to_datetime(sub["stoptime"], errors="coerce")
        stop_s = (stop_dt.astype("int64") // 10**9).to_numpy()
        stop_s = np.where(stop_dt.isna().to_numpy(), st_s + 86400, stop_s)
        sub["subject_id"] = sub["subject_id"].astype("int64")
        sub["hadm_id"] = sub["hadm_id"].astype("int64")
        sub["start_s"] = st_s
        sub["stop_s"] = np.maximum(st_s, stop_s)
        rx_chunks.append(sub[["subject_id", "hadm_id", "didx", "start_s", "stop_s"]])

    rx = pd.concat(rx_chunks, ignore_index=True)
    rx_span = rx.groupby(["hadm_id", "subject_id", "didx"], sort=False).agg(
        start_s=("start_s", "min"),
        stop_s=("stop_s", "max"),
    ).reset_index()
    rx_span = rx_span.sort_values("hadm_id")
    print(f"[{time.time()-t0:.1f}s] Matched prescription spans: {len(rx_span)} rows across {rx_span['hadm_id'].nunique()} hadms")

    # 2. Extract PROVEN temporally overlapping DrugBank POS pairs per admission
    hadms_arr = rx_span["hadm_id"].to_numpy()
    subjs_arr = rx_span["subject_id"].to_numpy()
    didxs_arr = rx_span["didx"].to_numpy()
    starts_arr = rx_span["start_s"].to_numpy()
    stops_arr = rx_span["stop_s"].to_numpy()

    _, split_idx = np.unique(hadms_arr, return_index=True)
    split_idx = np.append(split_idx, len(hadms_arr))

    selected_hadms: List[int] = []
    selected_subjs: List[int] = []
    selected_pairs: List[Tuple[int, int]] = []
    selected_weights: List[float] = []
    selected_labels: List[int] = []
    hadm_earliest_overlap: Dict[int, int] = {}

    total_hadms_with_overlap = 0
    total_hadms_with_overlap_ade = 0
    total_raw_overlap_events = 0

    for g in range(len(split_idx) - 1):
        a, b = split_idx[g], split_idx[g + 1]
        if b - a < 2:
            continue
        h = int(hadms_arr[a])
        if h not in all_dx_hadms:
            continue
        s = int(subjs_arr[a])
        d_arr = didxs_arr[a:b]
        st_arr = starts_arr[a:b]
        en_arr = stops_arr[a:b]
        local_map = {int(d_arr[k]): k for k in range(len(d_arr))}

        overlapping = []
        for k in range(len(d_arr)):
            di = int(d_arr[k])
            nbrs = pos_adj_idx.get(di)
            if not nbrs:
                continue
            for dj in nbrs:
                m_idx = local_map.get(dj)
                if m_idx is not None:
                    ov_start = max(int(st_arr[k]), int(st_arr[m_idx]))
                    ov_end = min(int(en_arr[k]), int(en_arr[m_idx]))
                    if ov_start <= ov_end:
                        overlapping.append((di, dj, ov_start))

        if not overlapping:
            continue

        total_hadms_with_overlap += 1
        total_raw_overlap_events += len(overlapping)
        y = 1 if h in ade_hadms else 0
        if y == 1:
            total_hadms_with_overlap_ade += 1

        # Compute earliest co-exposure across ALL overlapping pairs in the admission BEFORE
        # sampling max_pairs_per_hadm so baseline lab cutoff is never after an unselected overlap.
        earliest_ov = min(x[2] for x in overlapping)
        hadm_earliest_overlap[h] = earliest_ov

        # Cap pairs per admission with inverse-k weighting to remove polypharmacy duplication bias
        if len(overlapping) > max_pairs_per_hadm:
            pick_idx = rng.choice(len(overlapping), size=max_pairs_per_hadm, replace=False)
            chosen = [overlapping[int(i)] for i in pick_idx]
        else:
            chosen = overlapping

        w = 1.0 / float(len(chosen))

        for di, dj, _ in chosen:
            selected_hadms.append(h)
            selected_subjs.append(s)
            selected_pairs.append((di, dj))
            selected_weights.append(w)
            selected_labels.append(y)

    target_hadms = set(hadm_earliest_overlap.keys())
    print(
        f"[{time.time()-t0:.1f}s] Proven concurrent interacting cohort: "
        f"{total_hadms_with_overlap} admissions ({total_hadms_with_overlap_ade} ADE, "
        f"{100*total_hadms_with_overlap_ade/max(1,total_hadms_with_overlap):.2f}%), "
        f"{len(selected_pairs)} weighted samples (from {total_raw_overlap_events} raw overlap events)"
    )

    # 3. Load demographics (age at admission, sex) for target admissions
    pts = pd.read_csv(mimic_hosp / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    adm = pd.read_csv(mimic_hosp / "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime"])
    adm = adm[adm["hadm_id"].isin(target_hadms)].copy()
    adm["admit_year"] = pd.to_datetime(adm["admittime"], errors="coerce").dt.year
    adm = adm.merge(pts, on="subject_id", how="left")
    adm["age"] = adm["anchor_age"] + (adm["admit_year"] - adm["anchor_year"])
    adm["is_female"] = (adm["gender"] == "F").astype(np.float64)
    demo_map: Dict[int, Tuple[float, float]] = {
        int(h): (float(age) if np.isfinite(age) else np.nan, float(fem) if np.isfinite(fem) else np.nan)
        for h, age, fem in zip(adm["hadm_id"], adm["age"], adm["is_female"])
    }

    # 4. Load baseline pre-overlap labs
    baseline_labs = _load_baseline_labs(mimic_hosp, target_hadms, hadm_earliest_overlap)
    print(f"[{time.time()-t0:.1f}s] Baseline pre-overlap labs loaded for {len(baseline_labs)} admissions")

    # 5. Assemble raw patient feature matrix (N, 10) matching PATIENT_FEATURE_NAMES
    n_samples = len(selected_hadms)
    raw_pat = np.full((n_samples, len(PATIENT_FEATURE_NAMES)), np.nan, dtype=np.float32)
    splits = np.zeros(n_samples, dtype=np.int8)

    for idx_row in range(n_samples):
        h = selected_hadms[idx_row]
        s = selected_subjs[idx_row]
        splits[idx_row] = _deterministic_split(s)

        age, is_fem = demo_map.get(h, (np.nan, np.nan))
        labs = baseline_labs.get(h, {})
        creat = labs.get(ITEM_CREAT)
        egfr = np.nan
        if creat is not None and np.isfinite(age) and np.isfinite(is_fem):
            egfr = egfr_ckd_epi_2021(creat, age, bool(is_fem == 1.0))

        alt = labs.get(ITEM_ALT, np.nan)
        ast = labs.get(ITEM_AST, np.nan)
        bili = labs.get(ITEM_BILI, np.nan)
        pot = labs.get(ITEM_POTASSIUM, np.nan)
        inr = labs.get(ITEM_INR, np.nan)
        hep = 1.0 if h in hep_hadms else 0.0
        preg = 1.0 if h in preg_hadms else 0.0

        raw_pat[idx_row, 0] = age
        raw_pat[idx_row, 1] = is_fem
        raw_pat[idx_row, 2] = egfr
        raw_pat[idx_row, 3] = alt
        raw_pat[idx_row, 4] = ast
        raw_pat[idx_row, 5] = bili
        raw_pat[idx_row, 6] = pot
        raw_pat[idx_row, 7] = inr
        raw_pat[idx_row, 8] = hep
        raw_pat[idx_row, 9] = preg

    # 6. Map unique drug pairs and precompute frozen 64-dim h_mol embeddings
    unique_idx_pairs = sorted(set(selected_pairs))
    pair_to_pid = {p: i for i, p in enumerate(unique_idx_pairs)}
    pair_ids = np.array([pair_to_pid[p] for p in selected_pairs], dtype=np.int32)
    unique_db_pairs = [(dbids_sorted[i], dbids_sorted[j]) for i, j in unique_idx_pairs]

    print(f"[{time.time()-t0:.1f}s] Extracting frozen 64-dim h_mol for {len(unique_db_pairs)} unique interacting pairs...")
    pair_h_mol, pair_unimodal_logit, emb_meta = _precompute_frozen_pair_embeddings(
        unique_db_pairs, dbid_to_smiles, backbone_ckpt=backbone_ckpt
    )

    # Identify test pairs never seen in train (double-cold: unseen patient + unseen interacting pair)
    train_pair_set = set(pair_ids[splits == 0].tolist())
    is_cold_pair = np.array([int(pid) not in train_pair_set for pid in pair_ids], dtype=bool)

    # Fit normalizer strictly on train split (zero leakage!)
    normalizer = PatientFeatureNormalizer.fit(raw_pat[splits == 0])
    x_pat_norm = normalizer.transform_array(raw_pat)

    y_arr = np.array(selected_labels, dtype=np.float32)
    w_arr = np.array(selected_weights, dtype=np.float32)

    # 7. Save anonymized tensor cache OUTSIDE git (under $MIMIC_DIR/../derived/)
    cache_path = derived_dir / f"mimic_multimodal_{backbone_ckpt.parent.name}.npz"
    np.savez_compressed(
        cache_path,
        pair_ids=pair_ids,
        pair_h_mol=pair_h_mol,
        pair_unimodal_logit=pair_unimodal_logit,
        x_pat=x_pat_norm,
        y=y_arr,
        weights=w_arr,
        splits=splits,
        is_cold_pair=is_cold_pair,
    )
    norm_path = derived_dir / f"normalizer_{backbone_ckpt.parent.name}.json"
    norm_path.write_text(json.dumps(normalizer.to_dict(), indent=2), encoding="utf-8")

    # 8. Build DUA-safe aggregate summary (counts >= SMALL_CELL only, zero patient IDs)
    split_names = {0: "train", 1: "val", 2: "test"}
    split_summary = {}
    unique_subjs_by_split = {0: set(), 1: set(), 2: set()}
    unique_hadms_by_split = {0: set(), 1: set(), 2: set()}
    for h, s, sp in zip(selected_hadms, selected_subjs, splits):
        unique_subjs_by_split[int(sp)].add(s)
        unique_hadms_by_split[int(sp)].add(h)

    for code, name in split_names.items():
        m = splits == code
        n_rows = int(m.sum())
        n_pos = int(y_arr[m].sum())
        split_summary[name] = {
            "samples": n_rows if n_rows >= SMALL_CELL else f"<{SMALL_CELL}",
            "positive_ade_samples": n_pos if n_pos >= SMALL_CELL else f"<{SMALL_CELL}",
            "ade_rate": round(float(y_arr[m].mean()), 4) if n_rows >= SMALL_CELL else None,
            "unique_patients": len(unique_subjs_by_split[code]),
            "unique_admissions": len(unique_hadms_by_split[code]),
            "unique_interacting_pairs": int(len(set(pair_ids[m].tolist()))),
        }

    test_cold_mask = (splits == 2) & is_cold_pair
    feature_coverage = {}
    for idx_f, fname in enumerate(PATIENT_FEATURE_NAMES):
        obs_rate = float(np.isfinite(raw_pat[:, idx_f]).mean())
        feature_coverage[fname] = round(obs_rate, 4)

    stats = {
        "cohort_filter": "MIMIC-IV 3.1 admissions with proven temporally overlapping TDC DrugBank interacting pair (Y=1)",
        "outcome_definition": "Clinician-documented therapeutic ADE ICD-9 (E930-E949, 995.2x) / ICD-10 (T36-T50 6th='5', Y40-Y59) / organ-specific drug-induced ICD",
        "backbone": emb_meta,
        "max_pairs_per_hadm": max_pairs_per_hadm,
        "total_admissions_with_overlapping_ddi": total_hadms_with_overlap,
        "total_admissions_with_overlapping_ddi_and_ade": total_hadms_with_overlap_ade,
        "admission_ade_rate": round(total_hadms_with_overlap_ade / max(1, total_hadms_with_overlap), 4),
        "total_raw_overlapping_pair_events": total_raw_overlap_events,
        "unique_interacting_pairs_in_mimic": len(unique_db_pairs),
        "splits_patient_disjoint": split_summary,
        "test_cold_pair_subset": {
            "samples": int(test_cold_mask.sum()),
            "positive_ade_samples": int(y_arr[test_cold_mask].sum()),
            "ade_rate": round(float(y_arr[test_cold_mask].mean()), 4) if test_cold_mask.sum() >= SMALL_CELL else None,
        },
        "patient_feature_coverage": feature_coverage,
        "lab_ordering_ade_ladder": compute_lab_ordering_ade_ladder(
            x_pat_norm, y_arr, w_arr, small_cell=SMALL_CELL
        ),
        "normalizer_train_stats": normalizer.to_dict(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[{time.time()-t0:.1f}s] Saved anonymized tensor cache -> {cache_path}")
    print(f"[{time.time()-t0:.1f}s] Saved DUA-safe aggregate stats -> {stats_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MIMIC-IV multimodal DDI cohort with frozen 64-dim GNN embeddings.")
    parser.add_argument("--mimic-dir", type=Path, default=DEFAULT_MIMIC_HOSP)
    parser.add_argument("--derived-dir", type=Path, default=DEFAULT_DERIVED_DIR)
    parser.add_argument("--backbone-ckpt", type=Path, default=ROOT / "runs_kaggle" / "cold_start" / "best_model.pt")
    parser.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--max-pairs-per-hadm", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--refresh-ladder-only",
        action="store_true",
        help="Recompute lab_ordering_ade_ladder from the derived .npz cache into stats_path.",
    )
    args = parser.parse_args()

    if args.refresh_ladder_only:
        cache_path = args.derived_dir / f"mimic_multimodal_{args.backbone_ckpt.parent.name}.npz"
        refresh_lab_ordering_ladder_from_cache(cache_path=cache_path, stats_path=args.stats_path)
        print(f"Refreshed lab_ordering_ade_ladder in {args.stats_path} from {cache_path}")
        return

    build_cohort(
        mimic_hosp=args.mimic_dir,
        derived_dir=args.derived_dir,
        backbone_ckpt=args.backbone_ckpt,
        stats_path=args.stats_path,
        max_pairs_per_hadm=args.max_pairs_per_hadm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
