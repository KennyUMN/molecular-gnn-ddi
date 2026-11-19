"""Pure helpers of the MIMIC cohort counter (no MIMIC data needed)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from calibrate_mimic import (  # noqa: E402
    egfr_ckd_epi_2021,
    fmt_count,
    is_hepatic_icd,
    is_pregnancy_icd,
)


@pytest.mark.parametrize(
    "scr,age,female,expected",
    [(1.0, 60, False, 86.2), (1.0, 60, True, 64.5), (0.5, 40, True, 121.5)],
)
def test_egfr_ckd_epi_2021_reference_values(scr, age, female, expected):
    assert egfr_ckd_epi_2021(scr, age, female) == pytest.approx(expected, abs=0.5)


def test_hepatic_icd_codes():
    assert is_hepatic_icd("K7030", 10)
    assert is_hepatic_icd("5715", 9)
    assert not is_hepatic_icd("K80", 10)
    assert not is_hepatic_icd("5740", 9)


def test_pregnancy_icd_codes():
    assert is_pregnancy_icd("O24410", 10)
    assert is_pregnancy_icd("Z3A20", 10)
    assert is_pregnancy_icd("64893", 9)
    assert is_pregnancy_icd("V220", 9)
    assert not is_pregnancy_icd("E119", 10)
    assert not is_pregnancy_icd("V5861", 9)


def test_small_cells_are_suppressed():
    assert fmt_count(0) == "0"
    assert fmt_count(5) == "<11"
    assert fmt_count(11) == "11"


def test_interaction_estimate_adopts_only_with_large_cells_and_positive_ci():
    from calibrate_mimic import interaction_estimate

    strong = interaction_estimate([200, 300, 100, 1400], [100, 900, 100, 1900])
    assert strong["status"] == "adopted" and strong["adopted"]
    assert strong["ln_or_interaction"] > 0 and strong["ci95"][0] > 0
    assert strong["cells_exposed"] == [200, 300, 100, 1400]

    null = interaction_estimate([50, 450, 50, 450], [50, 450, 50, 450])
    assert null["status"] == "ci_includes_zero_or_negative" and not null["adopted"]


def test_interaction_estimate_suppresses_small_cells():
    from calibrate_mimic import interaction_estimate

    small = interaction_estimate([3, 20, 100, 1400], [100, 900, 100, 1900])
    assert small["status"] == "insufficient_n" and not small["adopted"]
    assert "cells_exposed" not in small and "cells_comparator" not in small
    assert interaction_estimate([0, 20, 100, 1400], [100, 900, 100, 1900])["status"] == "insufficient_n"


def test_end_to_end_on_synthetic_mimic(tmp_path, monkeypatch):
    """Tiny fake MIMIC dir: pipeline runs, writes mimic_iv, publishes no small cells."""
    import json

    import pandas as pd

    import calibrate_mimic as cm

    hosp = tmp_path / "hosp"
    hosp.mkdir()
    hadm = list(range(1, 41))
    pd.DataFrame({"subject_id": hadm, "gender": ["F", "M"] * 20, "anchor_age": [70, 40] * 20,
                  "anchor_year": [2150] * 40}).to_csv(hosp / "patients.csv.gz", index=False)
    pd.DataFrame({"subject_id": hadm, "hadm_id": hadm, "admittime": ["2150-01-01 00:00:00"] * 40,
                  "hospital_expire_flag": [1, 0, 0, 0] * 10}).to_csv(hosp / "admissions.csv.gz", index=False)
    drugs = [("Warfarin", "Aspirin") if h <= 20 else ("Warfarin", "Heparin") for h in hadm]
    pd.DataFrame({"hadm_id": [h for h in hadm for _ in (0, 1)],
                  "drug": [d for pair in drugs for d in pair]}).to_csv(hosp / "prescriptions.csv.gz", index=False)
    pd.DataFrame({"hadm_id": hadm, "icd_code": ["K7030" if h % 3 == 0 else "E119" for h in hadm],
                  "icd_version": [10] * 40}).to_csv(hosp / "diagnoses_icd.csv.gz", index=False)
    pd.DataFrame({"itemid": [50912, 50861], "label": ["Creatinine", "Alanine Aminotransferase (ALT)"],
                  "fluid": ["Blood", "Blood"]}).to_csv(hosp / "d_labitems.csv.gz", index=False)
    pd.DataFrame({"hadm_id": hadm, "itemid": [50912] * 40, "charttime": ["2150-01-01 01:00:00"] * 40,
                  "valuenum": [2.5 if h % 2 else 0.8 for h in hadm]}).to_csv(hosp / "labevents_filtered.csv.gz", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"sources": {}}))

    monkeypatch.setattr(cm, "MIMIC_DIR", str(tmp_path))
    monkeypatch.setattr(cm, "CAL_PATH", str(cal))
    cm.main()

    out = json.loads(cal.read_text())["mimic_iv"]
    assert out["n_admissions_per_pair"]["warfarin+aspirin"] == "20"
    assert set(out["estimates"]) == {"hepatic", "pregnant", "age_65_plus", "egfr_lt_60"}
    for est in out["estimates"].values():
        assert not est["adopted"]  # every cell here is < 11
        assert "cells_exposed" not in est


def test_personalization_uses_mimic_delta_only_when_adopted(monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src import personalization as p

    cal = {"mimic_iv": {"estimates": {
        "hepatic": {"adopted": True, "ln_or_interaction": 0.31},
        "pregnant": {"adopted": False, "ln_or_interaction": -0.8},
    }}}
    monkeypatch.setattr(p, "_CAL", cal)
    assert p._mimic_delta("hepatic", 0.12) == 0.31
    assert p._mimic_delta("pregnant", 0.10) == 0.10
    assert p._mimic_delta("egfr_lt_60", 0.25) == 0.25
