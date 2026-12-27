"""AZCERT licenses the CredibleMeds QTdrugs list to individually registered users
and prohibits public redistribution, so this repository must ship without any
copy of the list (neither standalone nor embedded in delta_calibration.json).
An empty table would make every drug look QT-safe and silently zero the cardiac
QTc penalty for every patient. These tests pin both halves of the contract:
  1. Git carries neither copy, so cloning the repository cannot redistribute
     the list, and _load_table never falls back to delta_calibration.json.
     Tracking is the thing tested, not working-tree presence: a registered
     user is told to supply their own copy at exactly that path.
  2. Without a local user-supplied table, ECG-triggered QTc risk tiers are
     retained conservatively unscreened with an explicit detail message, while
     supplying a registered local JSON file restores drug-pair QT gating.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import personalization
from src.personalization import PatientRiskAdjustment, is_qt_prolonging, reload_qt_table

ROOT = Path(__file__).resolve().parents[1]


class TestQtTableAbsenceIsExplicit(unittest.TestCase):
    def setUp(self):
        # A registered AZCERT user is told to put their own copy at
        # DEFAULT_QT_TABLE_PATH or to point PHARMAGNN_QT_TABLE at one, so the
        # "no table" half of the contract has to be tested against a forced
        # absence rather than against their machine. Without this, following
        # the documented setup turned three of these tests red.
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        os.environ.pop(personalization.QT_TABLE_ENV_VAR, None)
        self.addCleanup(env.stop)
        absent = mock.patch.object(
            personalization, "DEFAULT_QT_TABLE_PATH",
            str(ROOT / "data" / "no_qt_table_in_this_test.json"))
        absent.start()
        self.addCleanup(absent.stop)
        reload_qt_table()
        self.adj = PatientRiskAdjustment()
        self.severe_profile = {"tier": 3, "baseline_qtc": 485.0}
        self.borderline_profile = {"tier": 3, "baseline_qtc": 458.0}
        self.safe_pair = ("Simvastatin", "Metformin")

    def tearDown(self):
        reload_qt_table()

    def test_azcert_qt_list_is_not_redistributed_in_this_checkout(self):
        tracked = subprocess.run(
            ["git", "ls-files", "--", "data/crediblemeds_qtc.json"],
            cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(tracked.returncode, 0, "git ls-files failed")
        self.assertEqual(
            tracked.stdout.strip(), "",
            "data/crediblemeds_qtc.json is tracked by git, so cloning this "
            "repository redistributes the AZCERT QTdrugs list",
        )
        cal = json.loads((ROOT / "data" / "delta_calibration.json").read_text(encoding="utf-8"))
        self.assertNotIn("crediblemeds_qtc", cal)
        self.assertNotIn("crediblemeds_qtc", cal.get("sources", {}))
        self.assertFalse(personalization.QT_TABLE_AVAILABLE)
        self.assertEqual(personalization._QT_DRUGS, set())

    def test_load_table_never_falls_back_to_delta_calibration(self):
        fake_cal = {
            "crediblemeds_qtc": {
                "risk_categories": {"known_risk": {"drugs": ["synthetic_qt_drug"]}}
            }
        }
        with mock.patch.object(personalization, "_CAL", fake_cal):
            # A registered user's own data/crediblemeds_qtc.json may legitimately
            # sit there, and _load_table reads data/<name>.json by name, so the
            # invariant is that nothing reaches the caller from _CAL. Asserting
            # an empty return instead made this fail for exactly the user the
            # documented setup is written for.
            self.assertNotIn(
                "synthetic_qt_drug",
                json.dumps(personalization._load_table("crediblemeds_qtc")),
                "_load_table read the restricted block out of delta_calibration.json",
            )
            self.assertNotIn(
                "synthetic_qt_drug", json.dumps(personalization.load_qt_table()),
                "load_qt_table read the restricted block out of delta_calibration.json",
            )
            # And with no table file anywhere, both must come back empty rather
            # than reaching for the calibration artifact.
            with tempfile.TemporaryDirectory() as empty:
                with mock.patch.object(personalization, "_DATA_DIR", empty):
                    self.assertEqual(personalization._load_table("crediblemeds_qtc"), {})
                self.assertEqual(
                    personalization.load_qt_table(os.path.join(empty, "absent.json")), {})

    def test_absent_table_retains_both_qtc_tiers_instead_of_clearing_them(self):
        self.assertIsNone(is_qt_prolonging(self.safe_pair))

        res_severe = self.adj.adjust(0.40, self.severe_profile, drugs=self.safe_pair)
        self.assertAlmostEqual(
            res_severe["delta_cardiac"],
            PatientRiskAdjustment.DELTA_CARDIAC_QTC,
            places=6,
        )
        self.assertEqual(res_severe["detail"]["cardiac_qtc_risk"], "severe_prolongation")
        self.assertIn("qt_screening_unavailable", res_severe["detail"])
        self.assertNotIn("cardiac_penalty_skipped", res_severe["detail"])

        res_borderline = self.adj.adjust(0.40, self.borderline_profile, drugs=self.safe_pair)
        self.assertAlmostEqual(
            res_borderline["delta_cardiac"],
            PatientRiskAdjustment.DELTA_CARDIAC_POSSIBLE,
            places=6,
        )
        self.assertEqual(res_borderline["detail"]["cardiac_qtc_risk"], "borderline_prolongation")
        self.assertIn("qt_screening_unavailable", res_borderline["detail"])
        self.assertNotIn("cardiac_penalty_skipped", res_borderline["detail"])

    def test_user_supplied_local_table_enables_qt_gating(self):
        sample_table = {
            "risk_categories": {
                "known_risk": {"drugs": ["synth_known_qt"]},
                "possible_risk": {"drugs": ["synth_possible_qt"]},
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "local_crediblemeds.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(sample_table, f)
            with mock.patch.dict(os.environ, {personalization.QT_TABLE_ENV_VAR: path}):
                self.assertTrue(reload_qt_table())
                self.assertTrue(personalization.QT_TABLE_AVAILABLE)
                self.assertTrue(is_qt_prolonging(["Simvastatin", "synth_known_qt"]))
                self.assertTrue(is_qt_prolonging(["synth_possible_qt"]))
                self.assertFalse(is_qt_prolonging(self.safe_pair))

                cleared = self.adj.adjust(0.40, self.severe_profile, drugs=self.safe_pair)
                self.assertEqual(cleared["delta_cardiac"], 0.0)
                self.assertIn("cardiac_penalty_skipped", cleared["detail"])
                self.assertNotIn("qt_screening_unavailable", cleared["detail"])

                kept = self.adj.adjust(
                    0.40, self.severe_profile, drugs=("Simvastatin", "synth_known_qt")
                )
                self.assertAlmostEqual(
                    kept["delta_cardiac"],
                    PatientRiskAdjustment.DELTA_CARDIAC_QTC,
                    places=6,
                )
                self.assertNotIn("cardiac_penalty_skipped", kept["detail"])

    def test_availability_flag_tracks_the_loaded_table(self):
        self.assertEqual(
            personalization.QT_TABLE_AVAILABLE,
            bool(personalization._QT_DRUGS),
        )


if __name__ == "__main__":
    unittest.main()
