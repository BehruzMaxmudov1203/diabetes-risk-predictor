"""
Training & Evaluation Pipeline for Diabetes Diagnosis.

This script loads the diabetes dataset, applies clinical preprocessing
(imputing physiologically impossible 0s with feature medians), scales features,
trains multiple classification models, and evaluates their performance.
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib


DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/anvarnarz/praktikum_datasets/main/diabetes.csv"
)
ZERO_FEATURES = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path_or_url: str) -> pd.DataFrame:
    """Load dataset from local file path or remote URL."""
    if os.path.exists(path_or_url):
        print(f"[INFO] Loading dataset from local file: {path_or_url}")
        return pd.read_csv(path_or_url)
    print(f"[INFO] Loading dataset from URL: {path_or_url}")
    return pd.read_csv(path_or_url)


def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    """
    Handle missing values disguised as zeros and separate features/target.

    In medical datasets, glucose, blood pressure, insulin, skin thickness,
    and BMI cannot realistically be 0. We treat 0 as NaN and impute with median.
    """
    data = df.copy()
    medians: Dict[str, float] = {}

    for feature in ZERO_FEATURES:
        if feature in data.columns:
            data[feature] = data[feature].replace(0, np.nan)
            median_val = float(data[feature].median())
            medians[feature] = median_val
            data[feature] = data[feature].fillna(median_val)

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"].astype(int)
    return X, y, medians


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    save_dir: str = "models",
) -> None:
    """Train multiple classifiers and report performance metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            random_state=random_state, max_iter=1000
        ),
        "Random Forest": RandomForestClassifier(
            random_state=random_state
        ),
        "Support Vector Machine": SVC(
            probability=True, random_state=random_state
        ),
    }

    results: Dict[str, float] = {}
    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE COMPARISON (ROC-AUC)")
    print("=" * 50)

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        score = roc_auc_score(y_test, y_proba)
        results[name] = score
        print(f"  * {name:<25s} : ROC-AUC = {score:.4f}")

    best_name = max(results, key=results.get)
    best_model = models[best_name]

    print("\n" + "=" * 50)
    print(f"BEST MODEL: {best_name} (ROC-AUC: {results[best_name]:.4f})")
    print("=" * 50)

    y_pred = best_model.predict(X_test_scaled)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "Diabetic"]))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, "best_diabetes_model.joblib")
        scaler_path = os.path.join(save_dir, "scaler.joblib")
        joblib.dump(best_model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\n[INFO] Saved best model to: {model_path}")
        print(f"[INFO] Saved scaler to: {scaler_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate diabetes prediction models."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/diabetes.csv",
        help="Path to CSV dataset or URL (default: data/diabetes.csv)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="models",
        help="Directory to save trained models (default: models)",
    )
    args = parser.parse_args()

    # Fallback to URL if local file is missing
    data_path = args.data
    if not os.path.exists(data_path):
        data_path = DEFAULT_DATA_URL

    df = load_data(data_path)
    X, y, _ = preprocess_data(df)
    train_and_evaluate(X, y, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
