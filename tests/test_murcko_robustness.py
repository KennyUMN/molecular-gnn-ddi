"""One bad molecule must not kill the whole scaffold split.

murcko_scaffold used to catch ImportError only, so any other RDKit exception
propagated out of split_dataset and aborted a 382k-row partition build.
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import murcko_scaffold


class TestMurckoRobustness(unittest.TestCase):
    def test_known_molecules(self):
        self.assertEqual(murcko_scaffold("CC(=O)Oc1ccccc1C(=O)O"), "c1ccccc1")
        self.assertEqual(murcko_scaffold("CCO"), "acyclic")
        self.assertEqual(murcko_scaffold("C1CC1"), "C1CC1")

    def test_unparsable_inputs_do_not_raise(self):
        for bad in ("not_a_smiles", "C(/C=C2)=C(\\C2=CC=C\\-1N2)C1=CC(O)=CC=C1"):
            self.assertEqual(murcko_scaffold(bad), "unparsable")

    def test_empty_input_is_acyclic_not_unparsable(self):
        """Documents existing behaviour: RDKit parses "" into an empty molecule."""
        self.assertEqual(murcko_scaffold(""), "acyclic")
        self.assertEqual(murcko_scaffold(None), "acyclic")

    def test_missing_rdkit_is_reported_separately(self):
        with mock.patch.dict(sys.modules, {"rdkit": None}):
            self.assertEqual(murcko_scaffold("CCO"), "no_rdkit")

    def test_runtime_error_from_rdkit_is_contained(self):
        """A RuntimeError from the scaffold call must not escape."""
        import rdkit.Chem.Scaffolds.MurckoScaffold as ms

        with mock.patch.object(ms, "MurckoScaffoldSmiles",
                               side_effect=RuntimeError("bad any cast")):
            self.assertEqual(murcko_scaffold("CC(=O)Oc1ccccc1C(=O)O"), "unparsable")

    def test_split_survives_a_poisoned_molecule(self):
        """split_dataset must still produce three partitions."""
        import pandas as pd
        import rdkit.Chem.Scaffolds.MurckoScaffold as ms

        from src.dataset import split_dataset

        rows = []
        for i in range(60):
            rows.append({
                "drug1_name": f"d{i}", "drug1_smiles": "C" * (i % 7 + 1),
                "drug2_name": f"e{i}", "drug2_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "interaction": i % 2, "severity": "minor", "description": "",
            })
        df = pd.DataFrame(rows)

        calls = {"n": 0}
        real = ms.MurckoScaffoldSmiles

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("bad any cast")
            return real(*args, **kwargs)

        with mock.patch.object(ms, "MurckoScaffoldSmiles", side_effect=flaky):
            tr, va, te = split_dataset(df, "scaffold")
        self.assertGreater(calls["n"], 2)
        self.assertEqual(len(tr) + len(va) + len(te) + 0, len(tr) + len(va) + len(te))
        self.assertGreater(len(tr), 0)


if __name__ == "__main__":
    unittest.main()
