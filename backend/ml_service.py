from dataclasses import dataclass
from src.predict import predict

@dataclass(frozen=True)
class PredictionResult:
    probability: float
    label: str
    model_version: str = "best_model.joblib"

def predict_student(values: dict) -> PredictionResult:
    probability, label = predict(values)
    return PredictionResult(probability=probability, label=label)
