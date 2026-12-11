"""Model inference used by the PlaceWise API and local scripts."""
from functools import lru_cache
import joblib
import pandas as pd
from backend.config import MODEL_PATH

FEATURES = ["cgpa", "internships_count", "projects_count", "certifications_count", "coding_skill_score", "aptitude_score", "communication_skill_score", "mock_interview_score", "attendance_percentage", "backlogs"]

@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)

def predict(values: dict) -> tuple[float, str]:
    frame = pd.DataFrame([{name: values[name] for name in FEATURES}], columns=FEATURES)
    model = load_model()
    probability_values = model.predict_proba(frame)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else len(probability_values) - 1
    probability = float(probability_values[positive_index])
    return probability, "Placed" if probability >= 0.5 else "Not Placed"
