import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from src.data import DEFAULT_DATA, FEATURES, load_dataset
from src.stage2 import (
    ROOT, development_analysis, development_thresholds, file_hash, load_frozen_predictions,
    run_analysis, verify_stage1,
)
from src.stage2_statistics import paired_bootstrap, paired_statistics, threshold_metrics


class StatisticalTests(unittest.TestCase):
    def test_paired_draws_match_reference_metrics_with_ties_and_duplicates(self):
        actual = np.array([0, 1, 0, 1, 0, 1])
        predicted = np.array([0, 0, 1, 1, 0, 1])
        margin = np.array([-1.0, -0.1, 0.2, 0.2, -0.1, 1.2])
        draws = np.array([[0, 1, 2, 3, 4, 5], [2, 3, 1, 1, 5, 0], [5, 2, 5, 2, 3, 1]])
        results = paired_statistics(actual, predicted, margin, draws)
        for i, rows in enumerate(draws):
            y_true, y_pred, scores = actual[rows], predicted[rows], margin[rows]
            with self.subTest(draw=i):
                self.assertAlmostEqual(results["macro_f1"][i], f1_score(y_true, y_pred, average="macro"))
                self.assertAlmostEqual(results["roc_auc"][i], roc_auc_score(y_true, scores))
                self.assertAlmostEqual(results["average_precision"][i], average_precision_score(y_true, scores))

    def test_bootstrap_reproduces_and_excludes_undefined_metrics(self):
        inputs = ([0, 1], [0, 1], [-1.0, 1.0])
        results = paired_bootstrap(*inputs, draws=500, seed=23)
        self.assertEqual(results, paired_bootstrap(*inputs, draws=500, seed=23))
        self.assertEqual(results["macro_f1"]["valid"], 500)
        self.assertLess(results["roc_auc"]["valid"], 500)
        self.assertGreater(results["roc_auc"]["valid"], 0)
        self.assertEqual(results["roc_auc"], results["average_precision"])
        self.assertEqual(results["roc_auc"]["low"], 1)
        single = paired_bootstrap([0, 0], [0, 0], [0.0, 1.0], draws=100)
        self.assertEqual(single["roc_auc"], {"estimate": None, "low": None, "high": None, "valid": 0})
        self.assertEqual(single["roc_auc"], single["average_precision"])
        self.assertEqual(single["roc_auc"], single["positive_precision"])
        self.assertEqual(single["negative_recall"]["valid"], 100)
        empty = paired_bootstrap([], [], [], draws=100)
        self.assertTrue(all(metric["valid"] == 0 for metric in empty.values()))

    def test_threshold_ties_map_to_class_zero(self):
        actual = np.array([0, 1, 1, 0])
        margin = np.array([-1.0, 0.0, 0.5, 0.5])
        self.assertEqual(threshold_metrics(actual, margin, 0)["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(threshold_metrics(actual, margin, 0.5)["confusion_matrix"], [[2, 0], [2, 0]])
        self.assertIsNone(development_thresholds(actual, margin)["selected_threshold"])

    def test_manifest_verification_rejects_an_unexpected_stage1_digest(self):
        def corrupt_one(path):
            return "changed" if path == ROOT / "reports/run-2/manifest.json" else file_hash(path)

        with patch("src.stage2.file_hash", side_effect=corrupt_one):
            with self.assertRaisesRegex(ValueError, "run-2/manifest"):
                verify_stage1(ROOT)

    def test_public_checkout_without_backup_and_reject_present_corrupt_backup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("run-1", "run-2"):
                copytree(ROOT / "reports" / name, root / "reports" / name)
            manifest = json.loads((root / "reports/run-1/manifest.json").read_text())
            paths = [".python-version", "requirements.txt", *(f"src/{name}" for name in manifest["code_sha256"])]
            for name in paths:
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / name).read_bytes())
            self.assertEqual(verify_stage1(root), manifest)
            backup = root / "backups/stage1-original.tar.gz"
            backup.parent.mkdir()
            backup.write_bytes(b"corrupt archive")
            with self.assertRaisesRegex(ValueError, "Original backup hash mismatch"):
                verify_stage1(root)


class Stage2PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.output_dir = Path(directory.name) / "analysis"
        cls.calibration_calls = []
        cls.events = []
        cls.manifest = verify_stage1(ROOT)
        cls.features, cls.outcome, _ = load_dataset(DEFAULT_DATA)

        original_fit = CalibratedClassifierCV.fit

        def capture_calibration(estimator, x, y, **kwargs):
            partitions = list(estimator.cv.split(x, y))
            cls.calibration_calls.append((x.index.copy(), y.index.copy(), partitions))
            return original_fit(estimator, x, y, **kwargs)

        def capture_development(model, x, y, folds):
            cls.events.append("development")
            cls.model_hash_before = joblib.hash(model)
            result = development_analysis(model, x, y, folds)
            cls.model_hash_after = joblib.hash(model)
            cls.frozen_model = model
            cls.development_features = x
            cls.oof = result[0]
            return result

        def capture_thresholds(y, margin):
            cls.events.append("thresholds")
            cls.threshold_indices = margin.index.copy()
            return development_thresholds(y, margin)

        def capture_holdout(*args):
            cls.events.append("frozen holdout")
            return load_frozen_predictions(*args)

        with (
            patch("src.stage2_development.CalibratedClassifierCV.fit", autospec=True,
                  side_effect=capture_calibration),
            patch("src.stage2.development_analysis", side_effect=capture_development),
            patch("src.stage2.development_thresholds", side_effect=capture_thresholds),
            patch("src.stage2.load_frozen_predictions", side_effect=capture_holdout),
        ):
            cls.results = run_analysis(cls.output_dir)

    def test_thresholds_use_614_oof_development_rows_before_holdout_is_read(self):
        dev, holdout = self.manifest["development_rows"], self.manifest["holdout_rows"]
        self.assertEqual(self.events, ["development", "thresholds", "frozen holdout"])
        self.assertEqual(self.threshold_indices.tolist(), sorted(dev))
        self.assertTrue(set(self.threshold_indices).isdisjoint(holdout))
        for fold, rows in enumerate(self.manifest["cv_validation_rows"], start=1):
            self.assertEqual(self.oof[self.oof["fold"] == fold].index.tolist(), sorted(rows))
        self.assertIsNone(self.results["thresholds"]["selected_threshold"])
        for record in self.results["thresholds"]["comparison"]:
            expected = confusion_matrix(self.oof["outcome"], self.oof["model_score"] > record["threshold"])
            self.assertEqual(record["confusion_matrix"], expected.tolist())

    def test_calibration_fit_only_receives_outer_training_development_data(self):
        dev = set(self.manifest["development_rows"])
        holdout = set(self.manifest["holdout_rows"])
        self.assertEqual(len(self.calibration_calls), 5)
        for outer_validation, (indices, y_indices, partitions) in zip(
            self.manifest["cv_validation_rows"], self.calibration_calls, strict=True,
        ):
            self.assertEqual(set(indices), dev.difference(outer_validation))
            self.assertTrue(set(y_indices).isdisjoint(holdout))
            self.assertTrue(indices.equals(y_indices))
            self.assertEqual(len(partitions), 4)
            for inner_train, inner_validation in partitions:
                self.assertTrue(set(inner_train).isdisjoint(inner_validation))
                self.assertTrue(set(indices[inner_validation]).isdisjoint(outer_validation))
            self.assertEqual(sorted(np.concatenate([p[1] for p in partitions])), list(range(len(indices))))
        for stats in self.results["calibration"].values():
            self.assertEqual(sum(bin_info["count"] for bin_info in stats["bins"]), len(dev))
            self.assertEqual(len(stats["by_fold"]), 5)
            self.assertGreater(stats["brier"], 0)
            self.assertGreater(stats["log_loss"], 0)

    def test_feature_analysis_preserves_frozen_model_and_development_inputs(self):
        self.assertEqual(self.model_hash_before, self.model_hash_after)
        self.assertEqual(self.model_hash_before, joblib.hash(self.frozen_model))
        self.assertTrue(self.development_features.equals(self.features.loc[self.manifest["development_rows"]]))
        feature = self.results["features"]
        self.assertEqual(tuple(feature["coefficients"]), FEATURES)
        self.assertEqual(len(feature["correlation_pairs"]), 3)
        for i, stats in enumerate(feature["coefficients"].values()):
            self.assertEqual(stats["standardized_coefficient"], self.frozen_model["classifier"].coef_[0, i])
            self.assertEqual(len(stats["fold_coefficients"]), 5)
        self.assertTrue(all(len(value["folds"]) == 5 for value in feature["permutation_importance"].values()))

    def test_subgroups_join_the_correct_frozen_predictions_and_count_all_rows(self):
        with (ROOT / "reports/run-1/holdout_predictions.csv").open(newline="") as handle:
            frozen = list(csv.DictReader(handle))
        groups = self.results["subgroups"]
        filters = (lambda age: 21 <= age <= 29, lambda age: 30 <= age <= 49, lambda age: age >= 50)
        for group, in_group in zip(groups, filters, strict=True):
            rows = [row for row in frozen if in_group(self.features.loc[int(row["row_index"]), "Age"])]
            actual = [int(row["outcome"]) for row in rows]
            predicted = [int(row["predicted_outcome"]) for row in rows]
            self.assertEqual(group["counts"]["holdout"], {
                "n": len(rows), "class_0": actual.count(0), "class_1": actual.count(1),
            })
            self.assertAlmostEqual(group["metrics"]["macro_f1"]["estimate"], f1_score(actual, predicted, average="macro"))
        self.assertEqual(sum(group["counts"]["all"]["n"] for group in groups), len(self.features))
        self.assertTrue(groups[-1]["small"])

    def test_robustness_reports_and_cli_use_frozen_schema(self):
        robustness = self.results["robustness"]
        self.assertEqual(robustness["canonical_order"], FEATURES)
        self.assertTrue(robustness["reversed_keys_match"])
        self.assertEqual(len(robustness["rejections"]), 10)
        command = [
            sys.executable, "-m", "src.predict", "--model", "reports/run-1/pipeline.joblib",
            "--pregnancies", "0", "--glucose", "nan", "--bp", "78", "--skin", "missing",
            "--insulin", "120", "--bmi", "34.2", "--dpf", "0.58", "--age", "46",
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Glucose must be a finite number", result.stderr)

    def test_outputs_match_manifest_and_stage1_hashes_still_validate(self):
        self.assertEqual(self.manifest, verify_stage1(ROOT))
        manifest = json.loads((self.output_dir / "manifest.json").read_text())
        self.assertEqual(manifest["stage1_files_sha256"], self.manifest["artifacts_sha256"])
        artifacts = manifest["artifacts_sha256"]
        self.assertEqual(set(artifacts), {path.name for path in self.output_dir.iterdir()} - {"manifest.json"})
        for name, digest in artifacts.items():
            self.assertEqual(sha256((self.output_dir / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(len((self.output_dir / "development_oof.csv").read_text().splitlines()), 615)
        for path in self.output_dir.glob("*.md"):
            self.assertIn("may overlap records previously inspected", path.read_text())
        with self.assertRaises(FileExistsError):
            run_analysis(self.output_dir)


if __name__ == "__main__":
    unittest.main()
