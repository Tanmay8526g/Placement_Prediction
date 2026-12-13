"""Predict placement for a new student using the saved model."""

import logging
import math
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

from src.features import FEATURES

LIMITS = {
    "cgpa": (0.0, 10.0), "internships_count": (0, 8), "projects_count": (0, 13),
    "certifications_count": (0, 11), "coding_skill_score": (0.0, 100.0),
    "aptitude_score": (0.0, 100.0), "communication_skill_score": (0.0, 100.0),
    "mock_interview_score": (0.0, 100.0), "attendance_percentage": (0.0, 100.0),
    "backlogs": (0, 6),
}
INTEGER_FEATURES = {
    "internships_count", "projects_count", "certifications_count", "backlogs",
}


def load_model(path=MODEL_PATH):
    """Load a trusted model artifact and check its input feature contract."""
    try:
        artifact = joblib.load(path)
    except FileNotFoundError:
        logger.error("Model file not found: %s", path)
        raise
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Unsupported model artifact format: {path}")
    if artifact.get("features") != FEATURES:
        raise ValueError("Saved model feature order does not match the application")
    return artifact


def validate_input(student):
    """Check presence, numeric type, finiteness, range, and integer counts."""
    missing = [f for f in FEATURES if f not in student]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    for name, (low, high) in LIMITS.items():
        value = student[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
        if name in INTEGER_FEATURES and not float(value).is_integer():
            raise ValueError(f"{name} must be a whole number, got {value!r}")


def predict_student(student, model=None):
    """Return a predicted label and only an evidence-supported probability."""
    validate_input(student)
    artifact = load_model() if model is None else model
    row = pd.DataFrame([[student[f] for f in FEATURES]], columns=FEATURES)
    estimator = artifact["model"]
    prediction = int(estimator.predict(row)[0])
    label = "Likely Placed" if prediction == 1 else "Likely Not Placed"
    prob = None
    if artifact.get("probability_supported", False):
        prob = float(estimator.predict_proba(row)[0, 1])
    return label, prob


def predict_model_score(student, model=None):
    """Return the model's Placed-class score without claiming it is calibrated."""
    validate_input(student)
    artifact = load_model() if model is None else model
    estimator = artifact["model"]
    if not hasattr(estimator, "predict_proba"):
        return None
    row = pd.DataFrame([[student[f] for f in FEATURES]], columns=FEATURES)
    return float(estimator.predict_proba(row)[0, 1])


def explain(student, model=None):
    """Return signed scaled-feature contributions for a linear classifier."""
    validate_input(student)
    artifact = load_model() if model is None else model
    calibrated_model = artifact["model"]
    fitted_pipeline = calibrated_model.calibrated_classifiers_[0].estimator
    classifier = fitted_pipeline.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return None
    row = pd.DataFrame([[student[f] for f in FEATURES]], columns=FEATURES)
    scaled = fitted_pipeline.named_steps["preprocessor"].transform(row)[0]
    coefs = classifier.coef_[0]
    return pd.Series(scaled * coefs, index=FEATURES).sort_values()


if __name__ == "__main__":
    example = {
        "cgpa": 7.5, "internships_count": 2, "projects_count": 3,
        "certifications_count": 2, "coding_skill_score": 75.0,
        "aptitude_score": 65.0, "communication_skill_score": 70.0,
        "mock_interview_score": 68.0, "attendance_percentage": 85.0, "backlogs": 0,
    }
    label, prob = predict_student(example)
    print(f"{label} (probability of placed: {prob:.1%})")