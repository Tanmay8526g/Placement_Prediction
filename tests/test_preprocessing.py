import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.cleaning import clean_data
from src.features import FEATURES, make_preprocessor
from src.train import make_pipeline


def valid_row():
    row = {feature: 1 for feature in FEATURES}
    row["cgpa"] = 7.5
    row["placement_status"] = "Placed"
    return row


class PreprocessingTests(unittest.TestCase):
    def test_preprocessor_statistics_come_from_training_data(self):
        train = pd.DataFrame({"score": [1.0, 3.0, None]})
        test = pd.DataFrame({"score": [1000.0]})
        preprocessor = make_preprocessor()
        preprocessor.fit(train)
        transformed = preprocessor.transform(test)

        self.assertEqual(preprocessor.named_steps["imputer"].statistics_[0], 2.0)
        self.assertGreater(transformed[0, 0], 100.0)

    def test_model_pipeline_keeps_imputation_inside_estimator(self):
        model = make_pipeline(LogisticRegression())
        self.assertIsInstance(model, Pipeline)
        self.assertIn("preprocessor", model.named_steps)
        self.assertEqual(
            model.named_steps["preprocessor"]
            .named_steps["imputer"].strategy,
            "median",
        )

    def test_cleaning_preserves_missing_values_and_removes_only_duplicates(self):
        row = valid_row()
        row["cgpa"] = np.nan
        frame = pd.DataFrame([row, row.copy()])

        cleaned = clean_data(frame)

        self.assertEqual(len(cleaned), 1)
        self.assertTrue(pd.isna(cleaned.iloc[0]["cgpa"]))

    def test_cleaning_rejects_out_of_range_values_instead_of_clipping(self):
        row = valid_row()
        row["cgpa"] = 11

        with self.assertRaisesRegex(ValueError, "outside the valid range"):
            clean_data(pd.DataFrame([row]))

    def test_cleaning_rejects_reused_student_ids_without_dropping_records(self):
        first = valid_row()
        second = dict(first, cgpa=8.0)
        first["student_id"] = 42
        second["student_id"] = 42

        with self.assertRaisesRegex(ValueError, "non-unique student_id"):
            clean_data(pd.DataFrame([first, second]))

    def test_cleaning_rejects_unknown_categorical_values(self):
        row = dict(valid_row(), branch="Unknown")

        with self.assertRaisesRegex(ValueError, "unexpected categories"):
            clean_data(pd.DataFrame([row]))


if __name__ == "__main__":
    unittest.main()
