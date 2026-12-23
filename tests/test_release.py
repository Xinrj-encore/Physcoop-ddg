"""Check the installed release against the pinned scaffold with synthetic rows."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import torch

from train import collect_predictions, validation_pearson
from utils import eval_skempi_three_modes

ROOT = Path(__file__).resolve().parents[1]
if ROOT.name == "tests":  # Installed tests live in tests/physcoop/.
    ROOT = ROOT.parent
    from scripts.physcoop.analyze_recruitment import find_checkpoint
else:
    from scripts.analyze_recruitment import find_checkpoint


class ReleaseTest(unittest.TestCase):
    def test_three_configs_select_one_fold_each(self):
        directory = ROOT / "config" / "physcoop"
        if not directory.exists():
            directory = ROOT / "configs"
        for fold in range(3):
            path = directory / f"physcoop_fold{fold}.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(config["num_cvfolds"], 3)
            self.assertEqual(config["fold_indices"], [fold])
            self.assertTrue(config["ex_name"].endswith(f"_fold{fold}"))

    def test_prediction_counts_are_numeric(self):
        output = {"ddG_true": torch.tensor([1.0]), "ddG_pred": torch.tensor([0.5])}
        model = Mock(return_value=(None, output, None))
        batch = {"complex": ["example"], "num_muts": torch.tensor([2])}
        frame = collect_predictions(model, [batch], torch.device("cpu"))
        self.assertTrue(pd.api.types.is_integer_dtype(frame["num_muts"]))
        self.assertEqual(frame["num_muts"].tolist(), [2])

    def test_selection_uses_all_mutations_and_overall_correlation(self):
        rows = pd.DataFrame(
            {
                "method": "test",
                "complex": group,
                "num_muts": depth,
                "ddG": value,
                "ddG_pred": value + offset * depth,
            }
            for group, offset in [("a", 0), ("b", 5)]
            for depth in [1, 2]
            for value in range(-6, 6)
        )
        metrics = eval_skempi_three_modes(rows)
        expected = rows["ddG"].corr(rows["ddG_pred"])
        self.assertAlmostEqual(validation_pearson(metrics.iloc[::-1]), expected)
        self.assertLess(expected, 1.0)

    def test_analysis_prefers_full_checkpoint_then_fold_then_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "checkpoint").mkdir()
            with self.assertRaises(FileNotFoundError):
                find_checkpoint(run, 1)
            for name in ("fold1_best_model.pt", "fold1_best.pt", "ddg_model.ckpt"):
                path = run / "checkpoint" / name
                path.touch()
                self.assertEqual(find_checkpoint(run, 1), path)


if __name__ == "__main__":
    unittest.main()
