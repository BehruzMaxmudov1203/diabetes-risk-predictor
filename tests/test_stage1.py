import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, train_test_split

from src.data import FEATURES, TARGET, ZERO_AS_MISSING, load_dataset, validate_dataset, zero_to_missing
from src.models import model_scores
from src.predict import predict_outcome
from src.train import evaluate_holdout, run_benchmark, select_model


def synthetic_dataset():
    rng = np.random.default_rng(42)
    rows = 100
    outcome = np.tile([0, 1], rows // 2)
    frame = pd.DataFrame({
        "Pregnancies": rng.integers(0, 10, rows),
        "Glucose": rng.integers(65, 120, rows) + outcome * 35,
        "BloodPressure": rng.integers(25, 110, rows),
        "SkinThickness": rng.integers(10, 90, rows),
        "Insulin": rng.integers(15, 250, rows),
        "BMI": rng.uniform(15, 55, rows),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 2, rows),
        "Age": rng.integers(21, 80, rows),
        TARGET: outcome,
    })
    frame.loc[0, "Pregnancies"] = 0
    frame.loc[0, list(ZERO_AS_MISSING)] = 0
    return frame


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_dataset()

    def test_schema_accepts_only_expected_columns_and_excludes_target(self):
        predictors, target = validate_dataset(self.frame.loc[:, self.frame.columns[::-1]])
        self.assertEqual(tuple(predictors.columns), FEATURES)
        self.assertEqual(target.name, TARGET)
        for frame in (
            self.frame.drop(columns="Glucose"),
            self.frame.assign(Extra=1),
            pd.concat([self.frame, self.frame[["Age"]]], axis=1),
        ):
            with self.subTest(columns=list(frame.columns)), self.assertRaisesRegex(ValueError, "exactly"):
                validate_dataset(frame)

    def test_target_requires_both_binary_labels_and_no_missing_values(self):
        for invalid in (2, 0.25, None, "positive", True, complex(0, 1)):
            changed = self.frame[TARGET].astype(object)
            changed.iloc[0] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Outcome"):
                validate_dataset(self.frame.assign(Outcome=changed))
        with self.assertRaisesRegex(ValueError, "both labels"):
            validate_dataset(self.frame.assign(Outcome=1))

    def test_only_the_five_measurement_zeros_become_missing(self):
        self.frame.loc[0, "DiabetesPedigreeFunction"] = 0
        features, _ = validate_dataset(self.frame)
        converted = zero_to_missing(features)
        self.assertEqual(tuple(converted.columns[converted.loc[0].isna()]), ZERO_AS_MISSING)
        self.assertEqual(converted.loc[0, "Pregnancies"], 0)
        self.assertEqual(converted.loc[0, "DiabetesPedigreeFunction"], 0)
        self.assertEqual(features.loc[0, "Glucose"], 0)
        pd.testing.assert_frame_equal(converted.iloc[1:], features.iloc[1:])
        with self.assertRaisesRegex(ValueError, "exactly"):
            zero_to_missing(self.frame)

    def test_csv_contract_and_missing_local_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            with self.assertRaises(FileNotFoundError):
                load_dataset(path)
            path.write_text(self.frame.to_csv(index=False) + "1,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV fields"):
                load_dataset(path)
            path.write_text(self.frame.rename(columns={"Glucose": "Age"}).to_csv(index=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly"):
                load_dataset(path)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.csv = root / "data.csv"
        cls.run_1, cls.run_2 = root / "run-1", root / "run-2"
        synthetic_dataset().to_csv(cls.csv, index=False)
        cls.features, cls.target, cls.data_hash = load_dataset(cls.csv)
        cls.fitted_folds = []

        def capture_folds(pipeline, features, outcome, **options):
            results = cross_validate(pipeline, features, outcome, return_estimator=True, **options)
            cls.fitted_folds.append(list(zip(options["cv"], results["estimator"], strict=True)))
            return results

        with (
            patch("src.train.cross_validate", side_effect=capture_folds),
            patch("src.train.select_model", wraps=select_model) as select,
            patch("src.train.evaluate_holdout", wraps=evaluate_holdout) as evaluate,
        ):
            run_benchmark(cls.csv, cls.run_1)
        cls.selection_calls = select.call_args_list
        cls.evaluation_calls = evaluate.call_args_list
        cls.manifest = json.loads((cls.run_1 / "manifest.json").read_text())
        cls.metrics = json.loads((cls.run_1 / "metrics.json").read_text())
        cls.fitted = joblib.load(cls.run_1 / "pipeline.joblib")

    def test_fold_local_imputation_and_scaling_for_every_candidate(self):
        development = self.features.loc[self.manifest["development_rows"]]
        self.assertEqual(len(self.fitted_folds), 4)
        for candidate_folds in self.fitted_folds:
            self.assertEqual(len(candidate_folds), 5)
            for ((train, validation), fitted), recorded_validation in zip(
                candidate_folds, self.manifest["cv_validation_rows"], strict=True,
            ):
                with self.subTest(classifier=type(fitted["classifier"]).__name__, validation=validation[:2]):
                    training = zero_to_missing(development.iloc[train])
                    expected_median = training.median()
                    np.testing.assert_allclose(fitted["imputer"].statistics_, expected_median, atol=0)
                    np.testing.assert_allclose(fitted["scaler"].mean_, training.fillna(expected_median).mean())
                    self.assertEqual(fitted["scaler"].n_samples_seen_, len(train))
                    self.assertTrue(set(train).isdisjoint(validation))
                    self.assertEqual(development.index[validation].tolist(), recorded_validation)

    def test_holdout_isolation_and_selection_rule(self):
        development, holdout = train_test_split(
            self.features.index.to_numpy(), test_size=0.2, stratify=self.target, random_state=42,
        )
        self.assertTrue(set(development).isdisjoint(holdout))
        self.assertEqual(len(self.selection_calls), 1)
        self.assertEqual(len(self.evaluation_calls), 1)
        x_dev, y_dev = self.selection_calls[0].args
        _, x_holdout, y_holdout = self.evaluation_calls[0].args
        self.assertEqual(x_dev.index.tolist(), development.tolist())
        self.assertEqual(y_dev.index.tolist(), development.tolist())
        self.assertEqual(x_holdout.index.tolist(), holdout.tolist())
        self.assertEqual(y_holdout.index.tolist(), holdout.tolist())
        self.assertEqual(sorted(sum(self.manifest["cv_validation_rows"], [])), sorted(development))
        expected = max(self.metrics["cv"], key=lambda name: (
            self.metrics["cv"][name]["macro_f1"]["mean"], self.metrics["cv"][name]["roc_auc"]["mean"],
        ))
        self.assertEqual(expected, self.metrics["selected_model"])
        np.testing.assert_allclose(
            self.fitted["imputer"].statistics_, zero_to_missing(x_dev).median(),
        )
        self.assertEqual(self.fitted["scaler"].n_samples_seen_, len(development))

    def test_missing_and_invalid_inference_inputs(self):
        raw = self.features.iloc[0].to_dict()
        explicitly_missing = dict(raw, **dict.fromkeys(ZERO_AS_MISSING))
        self.assertEqual(predict_outcome(self.fitted, raw), predict_outcome(self.fitted, explicitly_missing))
        for name, invalid in (
            ("Age", None), ("Pregnancies", -1), ("Age", 20), ("Age", 21.5), ("Glucose", 501),
            ("BMI", -1), ("BMI", "23.5"), ("Insulin", False), ("SkinThickness", np.nan),
            ("BloodPressure", np.inf), ("Glucose", 10**400),
        ):
            with self.subTest(name=name, invalid=invalid), self.assertRaisesRegex(ValueError, name):
                predict_outcome(self.fitted, dict(raw, **{name: invalid}))
        del raw["Glucose"]
        with self.assertRaisesRegex(ValueError, "exactly"):
            predict_outcome(self.fitted, raw)

    def test_serialization_and_training_inference_parity(self):
        with (self.run_1 / "holdout_predictions.csv").open(newline="") as handle:
            recorded = list(csv.DictReader(handle))
        train_fitted = self.evaluation_calls[0].args[0]
        rows = self.features.loc[[int(row["row_index"]) for row in recorded]]
        np.testing.assert_array_equal(train_fitted.predict(rows), self.fitted.predict(rows))
        np.testing.assert_array_equal(model_scores(train_fitted, rows)[0], model_scores(self.fitted, rows)[0])
        for (_, features), saved in zip(rows.iterrows(), recorded, strict=True):
            result = predict_outcome(self.fitted, features.to_dict())
            self.assertEqual(int(saved["predicted_outcome"]), result["predicted_outcome"])
            self.assertAlmostEqual(float(saved["model_score"]), result["model_score"], places=12)
            self.assertEqual(result["score_kind"], self.metrics["holdout"]["score_kind"])

    def test_cli_requires_all_values_and_returns_pipeline_result(self):
        command = [
            sys.executable, "-m", "src.predict", "--model", str(self.run_1 / "pipeline.joblib"),
            "--pregnancies", "0", "--glucose", "175", "--bp", "78", "--skin", "missing",
            "--insulin", "120", "--bmi", "34.2", "--dpf", "0.58", "--age", "46",
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        raw = dict(zip(FEATURES, [0, 175, 78, None, 120, 34.2, 0.58, 46], strict=True))
        self.assertEqual(json.loads(result.stdout), predict_outcome(self.fitted, raw))
        missing = subprocess.run(command[:-2], check=False, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("--age", missing.stderr)

    def test_reproducibility_in_separate_process(self):
        subprocess.run(
            [sys.executable, "-m", "src.train", "--data", str(self.csv), "--output", str(self.run_2)],
            check=True, capture_output=True, text=True,
        )
        expected = {
            "manifest.json", "metrics.json", "holdout_predictions.csv", "pipeline.joblib",
            "cv_scores.png", "holdout_evaluation.png",
        }
        self.assertEqual({path.name for path in self.run_1.iterdir()}, expected)
        self.assertEqual({path.name for path in self.run_2.iterdir()}, expected)
        self.assertEqual(self.manifest["dataset_sha256"], self.data_hash)
        for name in expected:
            with self.subTest(name=name):
                data = (self.run_1 / name).read_bytes()
                self.assertEqual(data, (self.run_2 / name).read_bytes())
                if name != "manifest.json":
                    self.assertEqual(sha256(data).hexdigest(), self.manifest["artifacts_sha256"][name])
        with self.assertRaises(FileExistsError):
            run_benchmark(self.csv, self.run_1)


if __name__ == "__main__":
    unittest.main()
