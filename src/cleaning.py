"""Validate the source CSV without silently changing student records."""

import logging
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.features import FEATURES, TARGET

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT_DIR / "data" / "raw" / "student_placement_prediction_dataset_2026.csv"
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "cleaned_placement_data.csv"

NUMERIC_BOUNDS = {
    "student_id": (0, None),
    "age": (0, 120),
    "cgpa": (0, 10),
    "internships_count": (0, None),
    "projects_count": (0, None),
    "certifications_count": (0, None),
    "coding_skill_score": (0, 100),
    "aptitude_score": (0, 100),
    "communication_skill_score": (0, 100),
    "logical_reasoning_score": (0, 100),
    "hackathons_participated": (0, None),
    "github_repos": (0, None),
    "linkedin_connections": (0, None),
    "mock_interview_score": (0, 100),
    "attendance_percentage": (0, 100),
    "backlogs": (0, None),
    "extracurricular_score": (0, 100),
    "leadership_score": (0, 100),
    "sleep_hours": (0, 24),
    "study_hours_per_day": (0, 24),
    "salary_package_lpa": (0, None),
}
INTEGER_COLUMNS = {
    "student_id", "age", "internships_count", "projects_count",
    "certifications_count", "hackathons_participated", "github_repos", "backlogs",
}
CATEGORICAL_VALUES = {
    "gender": {"Female", "Male"},
    "branch": {"CSE", "Civil", "ECE", "EEE", "IT", "Mechanical"},
    "college_tier": {"Tier 1", "Tier 2", "Tier 3"},
    "volunteer_experience": {"Yes", "No"},
}


def load_data(path):
    """Read the CSV file and return it as a DataFrame."""
    df = pd.read_csv(path)
    logger.info("Loaded data with shape %s", df.shape)
    return df


def remove_duplicates(df):
    """Drop duplicate rows and log how many were removed."""
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows", before - len(df))
    return df


def validate_data(df):
    """Check required columns, numeric feature types, labels and known value bounds."""
    required = set(FEATURES + [TARGET])
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    for column in FEATURES:
        if not is_numeric_dtype(df[column]):
            raise TypeError(f"Feature '{column}' must be numeric, got {df[column].dtype}")

    target_values = set(df[TARGET].dropna().unique())
    allowed_targets = {"Placed", "Not Placed"}
    unexpected_targets = target_values.difference(allowed_targets)
    if unexpected_targets:
        raise ValueError(f"Unexpected '{TARGET}' labels: {sorted(unexpected_targets)}")

    if "student_id" in df and df["student_id"].duplicated().any():
        duplicates = int(df["student_id"].duplicated(keep=False).sum())
        raise ValueError(
            f"Found {duplicates} row(s) with non-unique student_id values. "
            "Resolve duplicate identifiers against the source; records are not removed."
        )

    for column, (low, high) in NUMERIC_BOUNDS.items():
        if column not in df:
            continue
        if not is_numeric_dtype(df[column]):
            raise TypeError(f"Column '{column}' must be numeric, got {df[column].dtype}")
        invalid = pd.Series(False, index=df.index)
        if low is not None:
            invalid |= df[column].notna() & (df[column] < low)
        if high is not None:
            invalid |= df[column].notna() & (df[column] > high)
        if column in INTEGER_COLUMNS:
            invalid |= df[column].notna() & (df[column] % 1 != 0)
        if invalid.any():
            raise ValueError(
                f"Column '{column}' has {int(invalid.sum())} value(s) outside "
                f"the valid range [{low}, {high}] or with invalid precision. "
                "Correct the source data; "
                "values are not clipped or discarded."
            )

    for column, allowed in CATEGORICAL_VALUES.items():
        if column in df:
            unexpected = set(df[column].dropna().unique()).difference(allowed)
            if unexpected:
                raise ValueError(
                    f"Column '{column}' contains unexpected categories: "
                    f"{sorted(unexpected)}"
                )

    missing = df.isna().sum()
    nonzero_missing = missing[missing > 0]
    if nonzero_missing.empty:
        logger.info("No missing values found")
    else:
        logger.info(
            "Missing values preserved for training-time imputation: %s",
            nonzero_missing.to_dict(),
        )
    return df


def clean_data(df):
    """Remove exact duplicate records, then validate without altering values."""
    return validate_data(remove_duplicates(df))


def main():
    raw = load_data(RAW_PATH)
    cleaned = clean_data(raw)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_PATH, index=False)
    logger.info("Saved validated data to %s with shape %s", PROCESSED_PATH, cleaned.shape)


if __name__ == "__main__":
    main()