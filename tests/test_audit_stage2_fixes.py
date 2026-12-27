"""Regression tests for the Stage 2 / API audit fixes (S2-03, S2-07, S2-09..S2-12, S2-14)."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.personalization import PatientRiskAdjustment, is_qt_prolonging, reload_qt_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestQtGating(unittest.TestCase):
    """S2-07: the QTc penalty is gated when a user supplies a local QTdrugs list
    and degrades conservatively when no local list is configured."""

    def setUp(self):
        self.adj = PatientRiskAdjustment()
        self.profile = {"tier": 3, "baseline_qtc": 485.0}
        self._tmp = tempfile.mkdtemp()
        self._qt_path = os.path.join(self._tmp, "local_qt.json")
        with open(self._qt_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "risk_categories": {
                        "known_risk": {"drugs": ["synthetic_known_qt"]},
                        "possible_risk": {"drugs": ["synthetic_possible_qt"]},
                    }
                },
                f,
            )

    def tearDown(self):
        reload_qt_table()
        shutil.rmtree(self._tmp)

    def test_local_qt_map_is_read(self):
        reload_qt_table(self._qt_path)
        self.assertTrue(is_qt_prolonging(["Simvastatin", "synthetic_known_qt"]))
        self.assertTrue(is_qt_prolonging(["synthetic_possible_qt"]))
        self.assertFalse(is_qt_prolonging(["Simvastatin", "Metformin"]))

    def test_no_qt_drug_no_cardiac_penalty_when_local_table_present(self):
        reload_qt_table(self._qt_path)
        res = self.adj.adjust(0.40, self.profile, drugs=("Simvastatin", "Metformin"))
        self.assertEqual(res["delta_cardiac"], 0.0)
        self.assertEqual(res["risk_score"], 0.40)
        self.assertIn("cardiac_penalty_skipped", res["detail"])

    def test_qt_drug_keeps_cardiac_penalty_when_local_table_present(self):
        reload_qt_table(self._qt_path)
        res = self.adj.adjust(0.40, self.profile, drugs=("Warfarin", "synthetic_known_qt"))
        self.assertAlmostEqual(res["delta_cardiac"], 0.35, places=6)

    def test_without_drugs_behaviour_is_unchanged(self):
        self.assertAlmostEqual(self.adj.adjust(0.40, self.profile)["delta_cardiac"], 0.35, places=6)

    def test_api_does_not_apply_heuristic_cardiac_penalty(self):
        from api.app import build_prediction, DRUG_DB
        res = build_prediction(DRUG_DB["Simvastatin"], DRUG_DB["Metformin"],
                               patient_profile=self.profile, drug1="Simvastatin", drug2="Metformin")
        self.assertFalse(res["heuristic_penalties_applied"])
        self.assertEqual(res["risk_deltas"], {})


class TestHepaticPenalty(unittest.TestCase):
    """S2-10: only hepatic impairment triggers the hepatic penalty."""

    def test_comorbidity_and_ulcer_do_not_trigger_hepatic(self):
        adj = PatientRiskAdjustment()
        for key in ("comorbidity", "has_ulcer_history"):
            res = adj.adjust(0.40, {"tier": 2, "age": 40, key: True})
            self.assertNotIn("hepatic_penalty", res["detail"], key)
            self.assertEqual(res["delta_demo"], 0.0, key)

    def test_hepatic_impairment_triggers(self):
        res = PatientRiskAdjustment().adjust(0.40, {"tier": 2, "hepatic_impairment": True})
        self.assertAlmostEqual(res["delta_demo"], PatientRiskAdjustment.DELTA_HEPATIC, places=6)


class TestHerbalMatching(unittest.TestCase):
    """S2-11: exact key / english-name match; empty and 1-2 char strings ignored."""

    def herbal(self, herbs):
        return PatientRiskAdjustment().adjust(0.40, {"tier": 3, "herbal_supplements": herbs})["delta_herbal"]

    def test_empty_and_short_strings_are_ignored(self):
        for junk in ([""], ["a"], ["it"], ["  "]):
            self.assertEqual(self.herbal(junk), 0.0, junk)

    def test_substrings_do_not_match_grapefruit(self):
        for junk in (["fruit"], ["juice"], ["grape"]):
            self.assertAlmostEqual(self.herbal(junk), PatientRiskAdjustment.DELTA_HERBAL_DEFAULT, places=6, msg=junk)

    def test_exact_key_and_english_name_match(self):
        self.assertAlmostEqual(self.herbal(["Grapefruit"]), 0.30, places=6)
        self.assertAlmostEqual(self.herbal(["grapefruit juice"]), 0.30, places=6)
        self.assertAlmostEqual(self.herbal(["Kunyit"]), 0.15, places=6)


class TestTierCapIsReported(unittest.TestCase):
    """S2-12: a requested tier below the supplied data discards inputs loudly."""

    def test_capped_inputs_are_reported(self):
        res = PatientRiskAdjustment().adjust(0.42, {"tier": 2, "age": 70, "egfr": 20})
        self.assertEqual(res["tier_used"], 2)
        self.assertEqual(res["delta_renal"], 0.0)
        self.assertIn("tier_cap_ignored_inputs", res["detail"])

    def test_no_cap_no_warning(self):
        res = PatientRiskAdjustment().adjust(0.42, {"tier": 3, "age": 70, "egfr": 20})
        self.assertNotIn("tier_cap_ignored_inputs", res["detail"])


class TestCalibrateRerun(unittest.TestCase):
    """S2-09: rerunning calibrate_deltas.py keeps the hand-curated tables."""

    def test_rerun_keeps_herbal_and_extra_genes_and_strips_crediblemeds(self):
        sys.path.insert(0, os.path.join(ROOT, "data"))
        import calibrate_deltas as cd
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "delta_calibration.json")
            seed_cal = json.load(open(os.path.join(ROOT, "data", "delta_calibration.json")))
            # Inject a legacy crediblemeds_qtc block to verify rerun strips it.
            seed_cal["crediblemeds_qtc"] = {"risk_categories": {"known_risk": {"drugs": ["synthetic_qt"]}}}
            seed_cal.setdefault("sources", {})["crediblemeds_qtc"] = "legacy"
            with open(path, "w") as f:
                json.dump(seed_cal, f)
            with mock.patch.object(cd, "pull_allele_functions", return_value={"CYP2C9": {"*2": "decreased"}}), \
                    mock.patch.object(cd, "pull_faers_age_ror", return_value={"fatal_outcome": {
                        "ror_age65_vs_0_64": 1.0, "ln_ror": 0.0, "n_reports_with_age": 1}}):
                cd.main(path=path)
            out = json.load(open(path))
            self.assertTrue(out["herbal_interactions"]["herbals"]["grapefruit"])
            self.assertNotIn("crediblemeds_qtc", out)
            self.assertNotIn("crediblemeds_qtc", out.get("sources", {}))
            self.assertIn("SLCO1B1", out["pgx_allele_function"])
            self.assertIn("HLA-B", out["pgx_allele_function"])
        finally:
            shutil.rmtree(tmp)

    def test_rerun_refuses_missing_herbal_table(self):
        sys.path.insert(0, os.path.join(ROOT, "data"))
        import calibrate_deltas as cd
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "d.json")
            json.dump({"faers_age": {}}, open(path, "w"))
            with self.assertRaises(AssertionError):
                cd.main(path=path)
        finally:
            shutil.rmtree(tmp)


class TestApiHostAndCuration(unittest.TestCase):
    def test_server_binds_loopback_by_default_and_env_overrides(self):
        import api.app as app
        with mock.patch.object(app, "ThreadingHTTPServer") as srv, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DDI_HOST", None)
            app.run_server(port=9999)
            self.assertEqual(srv.call_args[0][0], ("127.0.0.1", 9999))
            with mock.patch.dict(os.environ, {"DDI_HOST": "0.0.0.0"}):
                app.run_server(port=9999)
            self.assertEqual(srv.call_args[0][0], ("0.0.0.0", 9999))

    def test_every_known_rule_is_labelled_author_curated(self):
        from api.app import KNOWN_RULES
        for pair, rule in KNOWN_RULES.items():
            self.assertIn("author-curated", rule["source"], pair)

    def test_curated_response_carries_source(self):
        from api.app import build_prediction, DRUG_DB
        res = build_prediction(DRUG_DB["Paracetamol"], DRUG_DB["Ibuprofen"], drug1="Paracetamol", drug2="Ibuprofen")
        self.assertTrue(res["clinical_curation_applied"])
        self.assertIn("author-curated", res["curation_source"])


if __name__ == "__main__":
    unittest.main()
