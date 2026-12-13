import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from src.features import FEATURES
from src.predict import (
    load_model,
    predict_model_score,
    predict_student,
    validate_input,
)


class FixedEstimator:
    def predict(self, frame):
        assert list(frame.columns) == FEATURES
        return [1]

    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        return np.array([[0.2, 0.8]])


def valid_student():
    return {
        "cgpa": 7.5,
        "internships_count": 2,
        "projects_count": 3,
        "certifications_count": 2,
        "coding_skill_score": 75.0,
        "aptitude_score": 65.0,
        "communication_skill_score": 70.0,
        "mock_interview_score": 68.0,
        "attendance_percentage": 85.0,
        "backlogs": 0,
    }


class PredictionTests(unittest.TestCase):
    def test_prediction_hides_unsupported_probability(self):
        artifact = {
            "model": FixedEstimator(),
            "features": FEATURES,
            "probability_supported": False,
        }

        self.assertEqual(predict_student(valid_student(), artifact),
                         ("Likely Placed", None))

    def test_prediction_returns_probability_when_supported(self):
        artifact = {
            "model": FixedEstimator(),
            "features": FEATURES,
            "probability_supported": True,
        }

        self.assertEqual(predict_student(valid_student(), artifact),
                         ("Likely Placed", 0.8))

    def test_model_score_is_available_without_claiming_probability_support(self):
        artifact = {
            "model": FixedEstimator(),
            "features": FEATURES,
            "probability_supported": False,
        }

        self.assertEqual(predict_model_score(valid_student(), artifact), 0.8)

    def test_validation_rejects_nonfinite_and_noninteger_values(self):
        for field, value in (("cgpa", float("nan")),
                             ("coding_skill_score", float("inf")),
                             ("backlogs", 1.5),
                             ("internships_count", True)):
            student = valid_student()
            student[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_input(student)

    def test_model_artifact_load_checks_feature_contract(self):
        artifact = {
            "model": FixedEstimator(),
            "features": FEATURES,
            "probability_supported": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(artifact, path)

            loaded = load_model(path)

        self.assertEqual(loaded["features"], FEATURES)
        self.assertEqual(predict_student(valid_student(), loaded),
                         ("Likely Placed", None))


if __name__ == "__main__":
    unittest.main()
