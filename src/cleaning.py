"""Cleaning functions for the Placement Eligibility project."""

import logging
import os

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_PATH = "data/raw/student_placement_prediction_dataset_2026.csv"
PROCESSED_PATH = "data/processed/cleaned_placement_data.csv"

# Columns that must stay between 0 and 100
PERCENT_COLS = [
    "coding_skill_score", "aptitude_score", "communication_skill_score",
    "logical_reasoning_score", "mock_interview_score",
    "attendance_percentage", "extracurricular_score", "leadership_score",
]


def load_data(path):
    """Read the CSV file and return it as a DataFrame."""
    try:
        df = pd.read_csv(path)
        logger.info("Loaded data with shape %s", df.shape)
        return df
    except FileNotFoundError:
        logger.error("File not found: %s", path)
        raise


def remove_duplicates(df):
    """Drop duplicate rows and log how many were removed."""
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows", before - len(df))
    return df


def handle_missing(df):
    """Fill missing values: median for number columns, mode for text columns."""
    total_missing = 0
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing == 0:
            continue
        total_missing += n_missing
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
        logger.info("Filled %d missing values in '%s'", n_missing, col)
    if total_missing == 0:
        logger.info("No missing values found")
    return df


def fix_invalid_values(df):
    """Clip scores/percentages to 0-100 and CGPA to 0-10."""
    for col in PERCENT_COLS:
        if col in df.columns:
            bad = ((df[col] < 0) | (df[col] > 100)).sum()
            if bad > 0:
                logger.warning("Fixed %d out-of-range values in '%s'", bad, col)
            df[col] = df[col].clip(0, 100)
    if "cgpa" in df.columns:
        bad = ((df["cgpa"] < 0) | (df["cgpa"] > 10)).sum()
        if bad > 0:
            logger.warning("Fixed %d out-of-range values in 'cgpa'", bad)
        df["cgpa"] = df["cgpa"].clip(0, 10)
    logger.info("Invalid value check done")
    return df


def clean_data(df):
    """Run all cleaning steps in order."""
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = fix_invalid_values(df)
    return df


if __name__ == "__main__":
    try:
        raw = load_data(RAW_PATH)
        cleaned = clean_data(raw)
        os.makedirs("data/processed", exist_ok=True)
        cleaned.to_csv(PROCESSED_PATH, index=False)
        logger.info("Saved cleaned data to %s with shape %s", PROCESSED_PATH, cleaned.shape)
    except Exception as e:
        logger.error("Cleaning failed: %s", e)