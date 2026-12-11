"""Feature selection and encoding for the Placement Eligibility project."""

import logging

import pandas as pd
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CLEANED_PATH = "data/processed/cleaned_placement_data.csv"
TARGET = "placement_status"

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
    """Convert Placed / Not Placed into 1 / 0 using LabelEncoder."""
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
    logger.info("Target encoding: %s", mapping)
    return y_encoded, encoder


def prepare_data(path=CLEANED_PATH, use_engineered=False):
    """Load the cleaned CSV and return X, y (encoded) and the encoder."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        logger.error("File not found: %s. Run src/cleaning.py first.", path)
        raise
    X, y_text = select_features(df, use_engineered)
    y, encoder = encode_target(y_text)
    return X, y, encoder


if __name__ == "__main__":
    for col, reason in EXCLUDED.items():
        logger.info("Excluded '%s': %s", col, reason)
    X, y, enc = prepare_data()
    logger.info("X shape: %s, y shape: %s", X.shape, y.shape)
    logger.info("Class counts: %s", pd.Series(y).value_counts().to_dict())