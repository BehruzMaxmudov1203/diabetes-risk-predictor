"""Candidate pipelines and their class-1 ranking scores."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.data import zero_to_missing


SEED = 42


def candidate_pipelines():
    classifiers = (
        ("Dummy", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)),
        ("Support Vector Classifier", SVC(random_state=SEED)),
    )
    return {
        name: Pipeline([
            ("zero_to_missing", FunctionTransformer(zero_to_missing, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ])
        for name, classifier in classifiers
    }


def model_scores(pipeline, features):
    """Return a class-1 ranking score on the estimator's native margin scale."""
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(features), "class_1_decision_margin"
    # Binary difference between class-1 and class-0 outputs, centered at zero.
    class_outputs = pipeline.predict_proba(features)
    return 2 * class_outputs[:, 1] - 1, "class_1_centered_score"
