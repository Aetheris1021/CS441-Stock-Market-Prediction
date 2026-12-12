"""Regression checks for no-data replay, stale artifacts and frozen inputs."""

import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from result_replay import expected_calibration_error, metric_values, replay_results


def fingerprints(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


class ResultReplayTest(unittest.TestCase):
    def test_replay_without_raw_data_and_reject_stale_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(PROJECT_ROOT / "results", root / "results")
            self.assertFalse((root / "data").exists())
            before = fingerprints(root)
            outputs = replay_results(root)
            for obsolete in [
                "report/all_model_results.csv", "report/final_sec_ablation_table.csv",
                "robustness/primary_tabular_predictions_current.csv",
                "robustness/legacy_xgboost_predictions.csv", "models/lstm_predictions.csv",
            ]:
                self.assertFalse((root / "results" / obsolete).exists(), obsolete)
            replay_results(root, check=True)
            after = fingerprints(root)
            derived = {"results/" + name for name in outputs}
            for path, digest in before.items():
                if path not in derived:
                    self.assertEqual(digest, after[path], path)
            for relative in ["report/final_primary_model_table.csv", "analysis/validation_reliability.png"]:
                path = root / "results" / relative
                original = path.read_bytes()
                path.write_bytes(b"stale output")
                snapshot = fingerprints(root)
                with self.assertRaisesRegex(ValueError, "Stale report artifacts"):
                    replay_results(root, check=True)
                self.assertEqual(snapshot, fingerprints(root), "--check must not write")
                path.write_bytes(original)

    def test_inconsistent_canonical_labels_fail_before_outputs_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(PROJECT_ROOT / "results", root / "results")
            path = root / "results/models/sequence_model_predictions.csv"
            lines = path.read_text().splitlines()
            values = lines[1].split(",")
            values[4] = str(1 - float(values[4]))
            lines[1] = ",".join(values)
            path.write_text("\n".join(lines) + "\n")
            before = fingerprints(root)
            with self.assertRaises((AssertionError, ValueError)):
                replay_results(root)
            self.assertEqual(before, fingerprints(root))

    def test_self_consistent_stale_calibration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(PROJECT_ROOT / "results", root / "results")
            prediction_path = root / "results/calibration/calibrated_test_predictions.csv"
            metric_path = root / "results/calibration/calibration_results.csv"
            predictions = pd.read_csv(prediction_path)
            metrics = pd.read_csv(metric_path)
            predictions.loc[0, "predicted_probability"] = 0.123456
            ticker, model = predictions.loc[0, ["Ticker", "Model"]]
            group = predictions[predictions.Ticker.eq(ticker) & predictions.Model.eq(model)]
            scores = metric_values(group.target_up_next_session, group.predicted_probability)
            affected = metrics.Ticker.eq(ticker) & metrics.Model.eq(model) & metrics.Probability.eq("raw")
            for metric in ["log_loss", "brier_score"]:
                metrics.loc[affected, metric] = scores[metric]
            metrics.loc[affected, "ece"] = expected_calibration_error(
                group.target_up_next_session, group.predicted_probability
            )
            predictions.to_csv(prediction_path, index=False)
            metrics.to_csv(metric_path, index=False)
            before = fingerprints(root)
            # Matching calibration scores are insufficient: raw probabilities must
            # also match the primary F1 predictions on each stock/date/model.
            with self.assertRaises(AssertionError):
                replay_results(root)
            self.assertEqual(before, fingerprints(root))


if __name__ == "__main__":
    unittest.main()
