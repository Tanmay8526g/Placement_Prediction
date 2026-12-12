from dataclasses import dataclass
from src.predict import predict_student as run_prediction

@dataclass(frozen=True)
class PredictionResult:
    probability: float
    label: str
    model_version: str = "best_model.joblib"

def predict_student(values: dict) -> PredictionResult:
    label, probability = run_prediction(values)
    normalized_label = "Placed" if label == "Likely Placed" else "Not Placed"
    return PredictionResult(probability=probability, label=normalized_label)
