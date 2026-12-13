from dataclasses import dataclass
from functools import lru_cache

from src.predict import (
    explain as explain_prediction,
    load_model,
    predict_student as run_prediction,
)

@dataclass(frozen=True)
class PredictionResult:
    probability: float | None
    label: str
    model_version: str = "best_model.joblib"
    factors: list[dict[str, str | float]] | None = None


@lru_cache(maxsize=1)
def _load_model():
    return load_model()

def predict_student(values: dict) -> PredictionResult:
    model = _load_model()
    label, probability = run_prediction(values, model=model)
    normalized_label = "Placed" if label == "Likely Placed" else "Not Placed"
    contributions = explain_prediction(values, model=model)
    factors = None
    if contributions is not None:
        factors = [
            {"feature": str(name), "contribution": float(value)}
            for name, value in contributions.items()
        ]
    return PredictionResult(
        probability=probability, label=normalized_label, factors=factors
    )
