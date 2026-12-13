"""Evaluate the persisted model once on the untouched stratified test split."""

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import FEATURES, prepare_data
from src.train import MODEL_PATH, split_data

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "reports" / "figures"
METRICS_PATH = ROOT_DIR / "reports" / "final_metrics.csv"
CLASSIFICATION_REPORT_PATH = ROOT_DIR / "reports" / "classification_report.csv"


def load_model(path=MODEL_PATH):
    """Load a trusted PlaceWise model artifact and check its feature contract."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Unsupported model artifact format: {path}")
    if artifact.get("features") != FEATURES:
        raise ValueError("Saved model feature order does not match the application")
    return artifact


def calculate_metrics(artifact, X_train, X_test, y_train, y_test):
    """Return holdout metrics and baseline-relative calibration evidence."""
    model = artifact["model"]
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_probability = [float(y_train.mean())] * len(y_test)
    brier = brier_score_loss(y_test, y_prob)
    baseline_brier = brier_score_loss(y_test, baseline_probability)

    metrics = {
        "selected_model": artifact["selected_model"],
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "brier_score": brier,
        "majority_baseline_accuracy": accuracy_score(y_test, baseline_pred),
        "base_rate_brier_score": baseline_brier,
        "probability_supported": False,
    }
    logger.info(
        "Classification report (held-out test):\n%s",
        classification_report(
            y_test, y_pred, labels=[0, 1],
            target_names=["Not Placed", "Placed"], zero_division=0,
        ),
    )
    return metrics, y_pred, y_prob


def save_plots(y_test, y_pred, y_prob):
    """Save confusion, ROC and calibration plots for the held-out test data."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=["Not Placed", "Placed"],
    ).plot(cmap="Blues")
    plt.title("Confusion Matrix (held-out test)")
    plt.savefig(FIG_DIR / "06_confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.legend()
    plt.title("ROC Curve (held-out test)")
    plt.savefig(FIG_DIR / "07_roc_curve.png", dpi=120, bbox_inches="tight")
    plt.close()

    CalibrationDisplay.from_predictions(
        y_test, y_prob, n_bins=10, strategy="quantile"
    )
    plt.title("Probability Calibration (held-out test)")
    plt.savefig(FIG_DIR / "11_calibration_curve.png", dpi=120, bbox_inches="tight")
    plt.close()


def save_feature_importance(artifact):
    """Plot model coefficients or tree importances without implying causality."""
    calibrated_model = artifact["model"]
    fitted_pipeline = calibrated_model.calibrated_classifiers_[0].estimator
    classifier = fitted_pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
        title = f"{artifact['selected_model']} coefficients (scaled features)"
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        title = f"{artifact['selected_model']} feature importance"
    else:
        logger.info("%s does not expose built-in feature importance",
                    artifact["selected_model"])
        return

    series = pd.Series(values, index=FEATURES).sort_values()
    series.plot(kind="barh", figsize=(7, 5), title=title)
    plt.xlabel("Relative model weight (not a causal effect)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Model feature weights:\n%s", series.to_string())


def main():
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    artifact = load_model()
    metrics, y_pred, y_prob = calculate_metrics(
        artifact, X_train, X_test, y_train, y_test
    )
    report = classification_report(
        y_test, y_pred, labels=[0, 1],
        target_names=["Not Placed", "Placed"], zero_division=0,
        output_dict=True,
    )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
    pd.DataFrame(report).transpose().to_csv(CLASSIFICATION_REPORT_PATH)
    save_plots(y_test, y_pred, y_prob)
    save_feature_importance(artifact)
    logger.info("Held-out test metrics: %s", metrics)
    logger.info("Confusion matrix:\n%s", confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
