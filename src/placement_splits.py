"""Ingest and validate externally supplied placement train/validation/test splits."""

import logging
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_SPLIT_DIR = ROOT_DIR / "data" / "raw" / "placement_splits"
PROCESSED_SPLIT_DIR = ROOT_DIR / "data" / "processed" / "placement_splits"

COLUMN_MAPPING = {
    "CGPA": "cgpa",
    "Internships": "internships_count",
    "Projects": "projects_count",
    "Workshops/Certifications": "certifications_count",
    "AptitudeTestScore": "aptitude_test_score",
    "SoftSkillsRating": "soft_skills_rating",
    "ExtracurricularActivities": "extracurricular_activities",
    "PlacementTraining": "placement_training",
    "SSC_Marks": "ssc_marks",
    "HSC_Marks": "hsc_marks",
    "PlacementStatus": "placement_status",
}

NUMERIC_BOUNDS = {
    "cgpa": (6.5, 10.0),
    "internships_count": (0, 2),
    "projects_count": (0, 3),
    "certifications_count": (0, 3),
    "aptitude_test_score": (60, 90),
    "soft_skills_rating": (3.0, 4.8),
    "ssc_marks": (55, 90),
    "hsc_marks": (57, 90),
}

TARGET_MAPPING = {"NotPlaced": 0, "Placed": 1}
CATEGORICAL_COLUMNS = {
    "extracurricular_activities": {"Yes", "No"},
    "placement_training": {"Yes", "No"},
}


class SplitQualityError(ValueError):
    """Raised when split labels or feature overlaps make training unsafe."""


def load_split(name):
    """Load one named split and normalize it to project column names."""
    path = RAW_SPLIT_DIR / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {name} split: {path}. Place the attached CSV at "
            f"{RAW_SPLIT_DIR / (name + '.csv')}."
        )
    frame = pd.read_csv(path)
    missing = set(COLUMN_MAPPING).difference(frame.columns)
    unexpected = set(frame.columns).difference(COLUMN_MAPPING)
    if missing:
        raise ValueError(f"{name} split is missing columns: {sorted(missing)}")
    if unexpected:
        raise ValueError(f"{name} split has unexpected columns: {sorted(unexpected)}")
    frame = frame.rename(columns=COLUMN_MAPPING)
    target_values = set(frame["placement_status"].dropna().unique())
    invalid_targets = target_values.difference(TARGET_MAPPING)
    if invalid_targets:
        raise ValueError(
            f"{name} split has unexpected placement labels: "
            f"{sorted(invalid_targets)}"
        )
    frame["placement_status"] = frame["placement_status"].map(TARGET_MAPPING)
    return frame


def validate_split(name, frame):
    """Validate ranges and types without clipping or inventing values."""
    if frame.isna().sum().sum():
        raise SplitQualityError(
            f"{name} split contains missing values; imputation or source correction "
            "is required before training."
        )

    for column, (low, high) in NUMERIC_BOUNDS.items():
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"{name}.{column} must be numeric")
        invalid = frame[column].lt(low) | frame[column].gt(high)
        if invalid.any():
            raise SplitQualityError(
                f"{name}.{column} has {int(invalid.sum())} value(s) outside "
                f"[{low}, {high}]"
            )

    integer_columns = [
        "internships_count", "projects_count",
        "certifications_count", "ssc_marks", "hsc_marks",
    ]
    for column in integer_columns:
        invalid = frame[column].mod(1).ne(0)
        if invalid.any():
            raise SplitQualityError(
                f"{name}.{column} has {int(invalid.sum())} non-integer value(s)"
            )

    for column, allowed in CATEGORICAL_COLUMNS.items():
        unexpected = set(frame[column].unique()).difference(allowed)
        if unexpected:
            raise SplitQualityError(
                f"{name}.{column} has unexpected categories: "
                f"{sorted(unexpected)}"
            )
    return frame


def remove_exact_duplicates(name, frame):
    """Remove exact repeated records within one split and log the count."""
    before = len(frame)
    frame = frame.drop_duplicates().copy()
    removed = before - len(frame)
    if removed:
        logger.warning("Removed %d exact duplicate rows from %s", removed, name)
    return frame


def find_cross_split_overlap(splits):
    """Report distinct feature vectors shared across pairs of splits."""
    feature_columns = [
        column for column in splits["train"].columns
        if column != "placement_status"
    ]
    findings = {}
    names = ("train", "validation", "test")
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1:]:
            left = splits[left_name][feature_columns + ["placement_status"]]
            right = splits[right_name][feature_columns + ["placement_status"]]
            overlap = left.drop_duplicates(feature_columns).merge(
                right.drop_duplicates(feature_columns),
                on=feature_columns,
                suffixes=(f"_{left_name}", f"_{right_name}"),
                how="inner",
            )
            left_target = f"placement_status_{left_name}"
            right_target = f"placement_status_{right_name}"
            conflicts = int(
                (overlap[left_target] != overlap[right_target]).sum()
            )
            findings[f"{left_name}-{right_name}"] = {
                "rows": len(overlap),
                "label_conflicts": conflicts,
            }
    return findings


def find_within_split_conflicts(splits):
    """Count distinct feature vectors associated with multiple labels per split."""
    conflicts = {}
    for name, frame in splits.items():
        feature_columns = [
            column for column in frame.columns if column != "placement_status"
        ]
        label_counts = frame.groupby(feature_columns, dropna=False)[
            "placement_status"
        ].nunique()
        conflicts[name] = int((label_counts > 1).sum())
    return conflicts


def prepare_splits():
    """Load, clean, validate and guard all attached splits."""
    splits = {
        name: remove_exact_duplicates(name, validate_split(name, load_split(name)))
        for name in ("train", "validation", "test")
    }
    overlap = find_cross_split_overlap(splits)
    cross_split_conflicts = {
        pair: result["label_conflicts"]
        for pair, result in overlap.items()
        if result["label_conflicts"]
    }
    within_split_conflicts = find_within_split_conflicts(splits)
    within_split_conflicts = {
        name: count for name, count in within_split_conflicts.items() if count
    }
    if cross_split_conflicts or within_split_conflicts:
        raise SplitQualityError(
            "The supplied splits contain feature vectors with conflicting labels. "
            f"Within-split conflicts: {within_split_conflicts}; "
            f"cross-split conflicts: {cross_split_conflicts}. "
            "No model was trained."
        )

    PROCESSED_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(PROCESSED_SPLIT_DIR / f"{name}.csv", index=False)
    logger.info("Prepared split shapes: %s",
                {name: frame.shape for name, frame in splits.items()})
    logger.info("Cross-split feature overlap: %s", overlap)
    return splits, overlap


def main():
    prepare_splits()


if __name__ == "__main__":
    main()
