"""AZCERT licenses the CredibleMeds QTdrugs list to individually registered users,
so a clone of this repository may legitimately ship without the table. An empty
table makes every drug look QT-safe, which silently zeroed the cardiac QTc penalty
for every patient. These tests pin the conservative behaviour: an unscreened pair
keeps its penalty and says why, instead of being reported as cleared.
"""
import unittest
from unittest import mock

from src import personalization
from src.personalization import PatientRiskAdjustment


class TestQtTableAbsenceIsExplicit(unittest.TestCase):
    def setUp(self):
        self.adj = PatientRiskAdjustment()
        self.profile = {"tier": 3, "baseline_qtc": 485.0}
        self.safe_pair = ("Simvastatin", "Metformin")

    def test_table_is_present_in_this_checkout(self):
        self.assertTrue(personalization.QT_TABLE_AVAILABLE)
        self.assertIn("amiodarone", personalization._QT_DRUGS)

    def test_absent_table_retains_the_penalty_instead_of_clearing_it(self):
        with mock.patch.object(personalization, "QT_TABLE_AVAILABLE", False), \
                mock.patch.object(personalization, "_QT_DRUGS", frozenset()):
            res = self.adj.adjust(0.40, self.profile, drugs=self.safe_pair)
        self.assertGreater(res["delta_cardiac"], 0.0,
                           "an unscreened pair must not be treated as QT-cleared")
        self.assertIn("qt_screening_unavailable", res["detail"])
        self.assertNotIn("cardiac_penalty_skipped", res["detail"])

    def test_present_table_still_clears_a_pair_with_no_qt_drug(self):
        res = self.adj.adjust(0.40, self.profile, drugs=self.safe_pair)
        self.assertEqual(res["delta_cardiac"], 0.0)
        self.assertIn("cardiac_penalty_skipped", res["detail"])
        self.assertNotIn("qt_screening_unavailable", res["detail"])

    def test_availability_flag_tracks_the_loaded_table(self):
        self.assertEqual(personalization.QT_TABLE_AVAILABLE,
                         bool(personalization._QT_DRUGS))


if __name__ == "__main__":
    unittest.main()
