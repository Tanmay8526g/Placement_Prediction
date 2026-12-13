import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.placement_splits import (
    COLUMN_MAPPING,
    SplitQualityError,
    find_cross_split_overlap,
    find_within_split_conflicts,
    load_split,
    remove_exact_duplicates,
    validate_split,
)


def valid_split():
    return pd.DataFrame([{
        "cgpa": 7.5,
        "internships_count": 1,
        "projects_count": 2,
        "certifications_count": 1,
        "aptitude_test_score": 75,
        "soft_skills_rating": 4.1,
        "extracurricular_activities": "Yes",
        "placement_training": "No",
        "ssc_marks": 80,
        "hsc_marks": 78,
        "placement_status": 1,
    }])


class PlacementSplitTests(unittest.TestCase):
    def test_load_split_normalizes_known_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch("src.placement_splits.RAW_SPLIT_DIR", path):
                frame = pd.DataFrame([{
                    "CGPA": 7.5,
                    "Internships": 1,
                    "Projects": 2,
                    "Workshops/Certifications": 1,
                    "AptitudeTestScore": 75,
                    "SoftSkillsRating": 4.1,
                    "ExtracurricularActivities": "Yes",
                    "PlacementTraining": "No",
                    "SSC_Marks": 80,
                    "HSC_Marks": 78,
                    "PlacementStatus": "Placed",
                }])
                frame.to_csv(path / "train.csv", index=False)
                loaded = load_split("train")

        self.assertEqual(list(loaded.columns),
                         list(COLUMN_MAPPING.values()))
        self.assertEqual(loaded.iloc[0]["placement_status"], 1)

    def test_exact_duplicates_are_removed_within_a_split(self):
        frame = pd.concat([valid_split(), valid_split()], ignore_index=True)
        cleaned = remove_exact_duplicates("train", frame)
        self.assertEqual(len(cleaned), 1)

    def test_out_of_range_value_is_rejected(self):
        frame = valid_split()
        frame["cgpa"] = 10.1
        with self.assertRaisesRegex(SplitQualityError, "outside"):
            validate_split("test", frame)

    def test_missing_value_is_not_filled_silently(self):
        frame = valid_split()
        frame["cgpa"] = None
        with self.assertRaisesRegex(SplitQualityError, "missing values"):
            validate_split("test", frame)

    def test_cross_split_conflicts_are_explicit(self):
        train = valid_split()
        validation = valid_split().copy()
        validation["placement_status"] = 0
        test = valid_split()
        overlap = find_cross_split_overlap({
            "train": train,
            "validation": validation,
            "test": test,
        })
        self.assertEqual(overlap["train-validation"]["rows"], 1)
        self.assertEqual(overlap["train-validation"]["label_conflicts"], 1)

    def test_conflicting_labels_within_one_split_are_detected(self):
        frame = pd.concat([valid_split(), valid_split()], ignore_index=True)
        frame.loc[1, "placement_status"] = 0
        conflicts = find_within_split_conflicts({
            "train": frame,
            "validation": valid_split(),
            "test": valid_split(),
        })
        self.assertEqual(conflicts, {"train": 1, "validation": 0, "test": 0})

    def test_cross_split_overlap_counts_unique_feature_vectors(self):
        train = pd.concat([valid_split(), valid_split()], ignore_index=True)
        validation = valid_split()
        overlap = find_cross_split_overlap({
            "train": train,
            "validation": validation,
            "test": valid_split(),
        })
        self.assertEqual(overlap["train-validation"]["rows"], 1)


if __name__ == "__main__":
    unittest.main()
