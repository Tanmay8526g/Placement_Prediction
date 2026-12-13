"""Feature selection and training-fitted preprocessing for PlaceWise."""

import logging
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CLEANED_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "cleaned_placement_data.csv"
TARGET = "placement_status"
TARGET_MAPPING = {"Not Placed": 0, "Placed": 1}

# The 10 features we selected (these are the things companies usually check)
FEATURES = [
    "cgpa", "internships_count", "projects_count", "certifications_count",
    "coding_skill_score", "aptitude_score", "communication_skill_score",
    "mock_interview_score", "attendance_percentage", "backlogs",
]

# Columns we do NOT use, with the reason (the brief asks us to explain this)
EXCLUDED = {
    "student_id": "only an identifier, does not help prediction",
    "salary_package_lpa": "0 for every Not Placed student, so it leaks the answer",
    "gender": "to avoid an unfair prediction; EDA also showed no difference",
    "branch": "to avoid an unfair prediction; EDA also showed no difference",
    "college_tier": "to avoid an unfair prediction; EDA also showed no difference",
}


def add_skill_average(df):
    """Create a new feature: average of the four skill scores."""
    skill_cols = ["coding_skill_score", "aptitude_score",
                  "communication_skill_score", "mock_interview_score"]
    df = df.copy()
    df["skill_average"] = df[skill_cols].mean(axis=1)
    logger.info("Created feature 'skill_average'")
    return df


def select_features(df, use_engineered=False):
    """Return X (selected features) and y (target as text)."""
    try:
        features = FEATURES + (["skill_average"] if use_engineered else [])
        if use_engineered:
            df = add_skill_average(df)
        X = df[features]
        y = df[TARGET]
        logger.info("Selected %d features", len(features))
        return X, y
    except KeyError as e:
        logger.error("Column not found: %s", e)
        raise


def encode_target(y):
    """Map the known target labels explicitly: Not Placed=0, Placed=1."""
    unexpected = set(y.dropna().unique()).difference(TARGET_MAPPING)
    if unexpected:
        raise ValueError(f"Unexpected placement labels: {sorted(unexpected)}")
    return y.map(TARGET_MAPPING).astype("int8")


def make_preprocessor():
    """Build numeric preprocessing to be fitted only inside each training fold."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def prepare_data(path=CLEANED_PATH, use_engineered=False):
    """Load validated data, exclude unlabelled rows, and return features and labels."""
    df = pd.read_csv(path)
    missing_targets = int(df[TARGET].isna().sum())
    if missing_targets:
        logger.warning("Excluding %d row(s) without a placement target", missing_targets)
        df = df.loc[df[TARGET].notna()].copy()
    X, y_text = select_features(df, use_engineered)
    if X.empty:
        raise ValueError("No labelled rows are available for model training")
    y = encode_target(y_text)
    return X, y


if __name__ == "__main__":
    for col, reason in EXCLUDED.items():
        logger.info("Excluded '%s': %s", col, reason)
    X, y = prepare_data()
    logger.info("X shape: %s, y shape: %s", X.shape, y.shape)
    logger.info("Class counts: %s", pd.Series(y).value_counts().to_dict())