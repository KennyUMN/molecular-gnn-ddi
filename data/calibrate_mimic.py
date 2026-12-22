"""Calibrate Stage 2 hepatic/pregnancy deltas from local MIMIC-IV 3.1.

Reads the files written by data/download_mimic.py ($MIMIC_DIR) and writes the
`mimic_iv` key of data/delta_calibration.json. Prints aggregates only, never
rows; counts below 11 print as "<11" (PhysioNet small-cell rule), and the JSON
stores 2x2 cells only when every cell is >= 11.

Design (fixed before any MIMIC numbers were seen):
  * exposed     = admissions with BOTH drugs of a calibrate_deltas.PAIRS pair in
                  `prescriptions` (same hadm_id, timing overlap ignored).
  * comparator  = admissions with either drug of a pair but not both, and not
                  exposed to any pair.
  * outcome     = in-hospital death (admissions.hospital_expire_flag).
  * delta       = ln OR(stratum -> death | exposed) - ln OR(stratum -> death |
                  comparator): the extra risk a patient factor adds when the
                  interacting pair is present. The crude within-cohort OR would
                  mostly measure illness severity, so it is not used.
  * strata      = hepatic (ICD K70-K77 / 570-573, or ALT/AST > 3x ULN, or total
                  bilirubin > 2 mg/dL), pregnancy (ICD, females only), age >= 65
                  and eGFR < 60 (CKD-EPI 2021, admissions with a creatinine).
                  Age and renal are cross-checks only; personalization.py keeps
                  FAERS for age and the spec formula for renal.
  * adoption    = all 8 cells >= 11 AND 95% CI lower bound > 0; otherwise
                  src/personalization.py keeps the spec placeholder.

Unadjusted, single-centre, ICU/hospital population: a crude calibration, not a
validation. Substring drug matching also catches salts/relatives (e.g.
"omeprazole" matches "esomeprazole").

Usage: python data/calibrate_mimic.py
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_deltas import PAIRS  # noqa: E402

MIMIC_DIR = os.path.expanduser(os.environ.get("MIMIC_DIR", "~/data/mimiciv/3.1"))
CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "delta_calibration.json")
SMALL_CELL = 11
CHUNK = 2_000_000
Z95 = 1.959964
ALT_AST_ULN = 40.0
LIVER_ENZYME_MULTIPLE = 3.0
BILIRUBIN_MAX = 2.0
EGFR_IMPAIRED = 60.0
ELDERLY_AGE = 65

LAB_LABELS = {
    "creatinine": "creatinine",
    "alanine aminotransferase (alt)": "liver_enzyme",
    "asparate aminotransferase (ast)": "liver_enzyme",  # sic: MIMIC spelling
    "bilirubin, total": "bilirubin",
}


def egfr_ckd_epi_2021(scr_mg_dl, age, female):
    """Race-free CKD-EPI 2021 creatinine equation (mL/min/1.73 m^2). Vectorised."""
    scr, age, female = np.asarray(scr_mg_dl, float), np.asarray(age, float), np.asarray(female, bool)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = 142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200 * 0.9938**age
    return egfr * np.where(female, 1.012, 1.0)


def is_hepatic_icd(code, version):
    code = str(code).upper()
    if int(version) == 10:
        return code[:3] in {f"K7{i}" for i in range(0, 8)}
    return code[:3] in {"570", "571", "572", "573"}


def is_pregnancy_icd(code, version):
    code = str(code).upper()
    if int(version) == 10:
        return code.startswith("O") or code[:3] in {"Z33", "Z34", "Z3A"}
    return code[:3] in {"V22", "V23"} or (code[:3].isdigit() and 630 <= int(code[:3]) <= 679)


def fmt_count(n):
    return f"<{SMALL_CELL}" if 0 < n < SMALL_CELL else str(n)


def two_by_two(stratum, death):
    """Cells (stratum&death, stratum&alive, rest&death, rest&alive)."""
    s, d = np.asarray(stratum, bool), np.asarray(death, bool)
    return [int((s & d).sum()), int((s & ~d).sum()), int((~s & d).sum()), int((~s & ~d).sum())]


def interaction_estimate(exposed_cells, comparator_cells):
    """ln OR_exposed - ln OR_comparator with Woolf SE and the adoption rule."""
    cells = list(exposed_cells) + list(comparator_cells)
    out = {"min_cell_ge_11": min(cells) >= SMALL_CELL}
    if min(cells) == 0:
        return {**out, "status": "insufficient_n", "adopted": False}

    def ln_or(a, b, c, d):
        return math.log(a * d / (b * c))

    est = ln_or(*exposed_cells) - ln_or(*comparator_cells)
    se = math.sqrt(sum(1 / c for c in cells))
    lo, hi = est - Z95 * se, est + Z95 * se
    if min(cells) < SMALL_CELL:
        status = "insufficient_n"
    elif lo <= 0:
        status = "ci_includes_zero_or_negative"
    else:
        status = "adopted"
    out.update(ln_or_interaction=round(est, 4), ci95=[round(lo, 4), round(hi, 4)],
               ln_or_exposed=round(ln_or(*exposed_cells), 4) if min(exposed_cells) else None,
               status=status, adopted=status == "adopted")
    if out["min_cell_ge_11"]:
        out["cells_exposed"] = list(exposed_cells)
        out["cells_comparator"] = list(comparator_cells)
    return out


def _path(rel):
    return os.path.join(MIMIC_DIR, "hosp", rel)


def drug_admissions():
    names = {d for pair in PAIRS for d in pair}
    hadms = {d: set() for d in names}
    for chunk in pd.read_csv(_path("prescriptions.csv.gz"), usecols=["hadm_id", "drug"], chunksize=CHUNK):
        drug = chunk["drug"].str.lower()
        for name in names:
            hit = chunk.loc[drug.str.contains(name, na=False, regex=False), "hadm_id"]
            hadms[name].update(hit.dropna().astype(int))
    return hadms


def cohorts(hadms):
    per_pair = {pair: hadms[pair[0]] & hadms[pair[1]] for pair in PAIRS}
    exposed = set().union(*per_pair.values())
    either = set().union(*(hadms[a] | hadms[b] for a, b in PAIRS))
    return per_pair, exposed, either - exposed


def admission_frame(exposed, comparator):
    adm = pd.read_csv(_path("admissions.csv.gz"), usecols=["subject_id", "hadm_id", "admittime", "hospital_expire_flag"])
    adm = adm[adm["hadm_id"].isin(exposed | comparator)]
    pat = pd.read_csv(_path("patients.csv.gz"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    df = adm.merge(pat, on="subject_id", how="left").set_index("hadm_id")
    df["age"] = df["anchor_age"] + pd.to_datetime(df["admittime"]).dt.year - df["anchor_year"]
    df["female"] = df["gender"].eq("F")
    df["death"] = df["hospital_expire_flag"].eq(1)
    df["exposed"] = df.index.isin(exposed)
    return df


def add_lab_flags(df):
    items = pd.read_csv(_path("d_labitems.csv.gz"), usecols=["itemid", "label", "fluid"])
    items = items[items["fluid"].str.lower().eq("blood")]
    kind = items.set_index("itemid")["label"].str.lower().map(LAB_LABELS).dropna()

    parts = []
    cols = ["hadm_id", "itemid", "charttime", "valuenum"]
    for chunk in pd.read_csv(_path("labevents_filtered.csv.gz"), usecols=cols, chunksize=CHUNK):
        parts.append(chunk[chunk["hadm_id"].isin(df.index)].dropna(subset=["valuenum"]))
    labs = pd.concat(parts)
    labs["kind"] = labs["itemid"].map(kind)

    creat = labs[labs["kind"].eq("creatinine")].sort_values("charttime").groupby("hadm_id")["valuenum"].first()
    creat = creat[creat > 0].reindex(df.index)
    df["egfr"] = np.where(creat.notna(), egfr_ckd_epi_2021(creat.fillna(1.0), df["age"], df["female"]), np.nan)

    peak = labs.groupby(["hadm_id", "kind"])["valuenum"].max().unstack()
    liver = peak["liver_enzyme"] > ALT_AST_ULN * LIVER_ENZYME_MULTIPLE if "liver_enzyme" in peak else False
    bili = peak["bilirubin"] > BILIRUBIN_MAX if "bilirubin" in peak else False
    hepatic_lab = (liver | bili) if isinstance(liver, pd.Series) else pd.Series(False, index=peak.index)
    df["hepatic_lab"] = hepatic_lab.reindex(df.index, fill_value=False).astype(bool)
    return df


def add_icd_flags(df):
    hep, preg = set(), set()
    cols = ["hadm_id", "icd_code", "icd_version"]
    for chunk in pd.read_csv(_path("diagnoses_icd.csv.gz"), usecols=cols, dtype={"icd_code": str}, chunksize=CHUNK):
        chunk = chunk[chunk["hadm_id"].isin(df.index)]
        pairs = list(zip(chunk["icd_code"], chunk["icd_version"]))
        hep.update(chunk["hadm_id"][[is_hepatic_icd(c, v) for c, v in pairs]])
        preg.update(chunk["hadm_id"][[is_pregnancy_icd(c, v) for c, v in pairs]])
    df["hepatic"] = df.index.isin(hep) | df["hepatic_lab"]
    df["pregnant"] = df.index.isin(preg) & df["female"]
    return df


def stratum_definitions(df):
    """name -> (stratum mask, eligible-population mask)."""
    everyone = pd.Series(True, index=df.index)
    return {
        "hepatic": (df["hepatic"], everyone),
        "pregnant": (df["pregnant"], df["female"]),
        "age_65_plus": (df["age"] >= ELDERLY_AGE, everyone),
        "egfr_lt_60": (df["egfr"] < EGFR_IMPAIRED, df["egfr"].notna()),
    }


def estimate_all(df):
    estimates = {}
    for name, (stratum, eligible) in stratum_definitions(df).items():
        cells = {}
        for group, mask in (("exposed", df["exposed"]), ("comparator", ~df["exposed"])):
            sub = eligible & mask
            cells[group] = two_by_two(stratum[sub], df["death"][sub])
        estimates[name] = interaction_estimate(cells["exposed"], cells["comparator"])
        estimates[name]["n_exposed_in_stratum"] = fmt_count(cells["exposed"][0] + cells["exposed"][1])
    return estimates


def write_calibration(per_pair, df, estimates, path=None):
    path = path or CAL_PATH
    with open(path) as f:
        cal = json.load(f)
    cal["mimic_iv"] = {
        "version": "3.1",
        "retrieved": time.strftime("%Y-%m-%d"),
        "outcome": "in-hospital death (admissions.hospital_expire_flag)",
        "method": "ln OR(stratum->death | pair co-prescribed) - ln OR(stratum->death | one drug only); Woolf SE",
        "adoption_rule": "all 8 cells >= 11 and 95% CI lower bound > 0; else spec placeholder",
        "adopted_strata": sorted(name for name, est in estimates.items() if est.get("adopted")),
        "n_exposed_admissions": fmt_count(int(df["exposed"].sum())),
        "n_comparator_admissions": fmt_count(int((~df["exposed"]).sum())),
        "n_admissions_per_pair": {f"{a}+{b}": fmt_count(len(h)) for (a, b), h in per_pair.items()},
        "estimates": estimates,
        "limitations": "crude, unadjusted, single-centre (BIDMC); co-prescription ignores timing; "
                       "substring drug match (omeprazole also matches esomeprazole); not a validation",
    }
    cal.setdefault("sources", {})["mimic_iv"] = "https://physionet.org/content/mimiciv/3.1/ (credentialed)"
    with open(path, "w") as f:
        json.dump(cal, f, indent=1, sort_keys=True)


def report(per_pair, df, estimates):
    print("Admissions per co-prescribed pair:")
    for (a, b), h in per_pair.items():
        print(f"  {a} + {b}: {fmt_count(len(h))}")
    print(f"Exposed admissions: {fmt_count(int(df['exposed'].sum()))} | "
          f"comparator: {fmt_count(int((~df['exposed']).sum()))}")
    print(f"{'stratum':12s} {'n_exp':>7s} {'ln_OR_int':>10s} {'95% CI':>20s}  status")
    for name, e in estimates.items():
        ci = e.get("ci95")
        ci_txt = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"
        val = f"{e['ln_or_interaction']:+.3f}" if "ln_or_interaction" in e else "-"
        print(f"{name:12s} {e['n_exposed_in_stratum']:>7s} {val:>10s} {ci_txt:>20s}  {e['status']}")


def main():
    hadms = drug_admissions()
    per_pair, exposed, comparator = cohorts(hadms)
    df = add_icd_flags(add_lab_flags(admission_frame(exposed, comparator)))
    estimates = estimate_all(df)
    report(per_pair, df, estimates)
    write_calibration(per_pair, df, estimates)
    print(f"Wrote mimic_iv to {CAL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # exception messages can quote MIMIC cell values: print type + location only
        frame = traceback.extract_tb(e.__traceback__)[-1]
        sys.exit(f"{type(e).__name__} at {os.path.basename(frame.filename)}:{frame.lineno}")
