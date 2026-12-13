import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class PredictionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_directory = tempfile.TemporaryDirectory()
        cls.previous_jwt_secret = os.environ.get("JWT_SECRET")
        cls.previous_database_url = os.environ.get("DATABASE_URL")
        os.environ["JWT_SECRET"] = secrets.token_urlsafe(48)
        database_path = Path(cls.temp_directory.name) / "api-test.db"
        os.environ["DATABASE_URL"] = f"sqlite:///{database_path}"

        from backend.database import engine
        from backend.main import app
        from backend.ml_service import PredictionResult
        from fastapi.testclient import TestClient

        cls.engine = engine
        cls.prediction_mock = patch(
            "backend.main.predict_student",
            return_value=PredictionResult(
                probability=None,
                label="Placed",
                factors=[],
            ),
        )
        cls.prediction_mock.start()
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        cls.prediction_mock.stop()
        cls.engine.dispose()
        cls.temp_directory.cleanup()
        if cls.previous_jwt_secret is None:
            os.environ.pop("JWT_SECRET", None)
        else:
            os.environ["JWT_SECRET"] = cls.previous_jwt_secret
        if cls.previous_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = cls.previous_database_url

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_prediction_endpoint_hides_unverified_probability(self):
        response = self.client.post("/api/predict", json={
            "cgpa": 7.5,
            "internships_count": 2,
            "projects_count": 3,
            "certifications_count": 2,
            "coding_skill_score": 75,
            "aptitude_score": 65,
            "communication_skill_score": 70,
            "mock_interview_score": 68,
            "attendance_percentage": 85,
            "backlogs": 0,
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "Placed")
        self.assertIsNone(response.json()["probability"])
        self.assertFalse(response.json()["probability_supported"])
        self.assertFalse(response.json()["saved"])

    def test_prediction_endpoint_rejects_out_of_range_input(self):
        response = self.client.post("/api/predict", json={
            "cgpa": 11,
            "internships_count": 2,
            "projects_count": 3,
            "certifications_count": 2,
            "coding_skill_score": 75,
            "aptitude_score": 65,
            "communication_skill_score": 70,
            "mock_interview_score": 68,
            "attendance_percentage": 85,
            "backlogs": 0,
        })

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
