"""Predict placement for a new student using the saved model."""

import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

FEATURES = [
    "cgpa", "internships_count", "projects_count", "certifications_count",
    "coding_skill_score", "aptitude_score", "communication_skill_score",
    "mock_interview_score", "attendance_percentage", "backlogs",
]

# Allowed range for every input (used to reject invalid values)
LIMITS = {
    "cgpa": (0.0, 10.0), "internships_count": (0, 8), "projects_count": (0, 13),
    "certifications_count": (0, 11), "coding_skill_score": (0.0, 100.0),
    "aptitude_score": (0.0, 100.0), "communication_skill_score": (0.0, 100.0),
    "mock_interview_score": (0.0, 100.0), "attendance_percentage": (0.0, 100.0),
    "backlogs": (0, 6),
}


def load_model(path=MODEL_PATH):
    """Load the saved model. Only load model files you created yourself."""
    try:
        return joblib.load(path)
    except FileNotFoundError:
        logger.error("Model file not found: %s", path)
        raise


def validate_input(student):
    """Check that every feature is present and inside its allowed range."""
    missing = [f for f in FEATURES if f not in student]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    for name, (low, high) in LIMITS.items():
        value = student[name]
        if not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")


def predict_student(student, model=None):
    """Return (label, probability_of_placed) for one student (a dictionary)."""
    validate_input(student)
    model = model or load_model()
    row = pd.DataFrame([[student[f] for f in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0, 1])
    label = "Likely Placed" if prob >= 0.5 else "Likely Not Placed"
    return label, prob


def explain(student, model=None):
    """For Logistic Regression: how much each feature pushed the result up or down."""
    model = model or load_model()
    if not hasattr(model, "named_steps"):
        return None
    row = pd.DataFrame([[student[f] for f in FEATURES]], columns=FEATURES)
    scaled = model.named_steps["scaler"].transform(row)[0]
    coefs = model.named_steps["clf"].coef_[0]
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