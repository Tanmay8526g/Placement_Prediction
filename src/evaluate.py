"""Evaluate the saved model on the unseen test data."""

import logging
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.features import prepare_data
from src.train import MODEL_PATH, split_data

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

FIG_DIR = "reports/figures/"
METRICS_PATH = "reports/final_metrics.csv"


def load_model(path=MODEL_PATH):
    """Load the saved model from disk."""
    try:
        model = joblib.load(path)
        logger.info("Loaded model from %s", path)
        return model
    except FileNotFoundError:
        logger.error("Model not found: %s. Run src/train.py first.", path)
        raise


def calculate_metrics(model, X_test, y_test):
    """Return a dictionary of metrics for the test data."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


def save_plots(model, X_test, y_test):
    """Save the confusion matrix and the ROC curve."""
    os.makedirs(FIG_DIR, exist_ok=True)

    cm = confusion_matrix(y_test, model.predict(X_test))
    ConfusionMatrixDisplay(cm, display_labels=["Not Placed", "Placed"]).plot(cmap="Blues")
    plt.title("Confusion Matrix (test data)")
    plt.savefig(FIG_DIR + "06_confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.legend()
    plt.title("ROC Curve (test data)")
    plt.savefig(FIG_DIR + "07_roc_curve.png", dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Saved confusion matrix and ROC curve to %s", FIG_DIR)
    return cm


def save_feature_importance(model, feature_names):
    """Save a chart of which features matter most for the model."""
    if hasattr(model, "named_steps"):          # Logistic Regression pipeline
        values = model.named_steps["clf"].coef_[0]
        title = "Logistic Regression coefficients (scaled features)"
    else:                                      # Random Forest
        values = model.feature_importances_
        title = "Random Forest feature importance"
    series = pd.Series(values, index=feature_names).sort_values()
    series.plot(kind="barh", figsize=(7, 5), title=title)
    plt.savefig(FIG_DIR + "08_feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Top features:\n%s", series.sort_values(key=abs, ascending=False).round(4).to_string())


def main():
    X, y, _ = prepare_data()
    _, X_test, _, y_test = split_data(X, y)
    model = load_model()

    metrics = calculate_metrics(model, X_test, y_test)
    for name, value in metrics.items():
        logger.info("%s: %.4f", name, value)
    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)

    cm = save_plots(model, X_test, y_test)
    logger.info("Confusion matrix:\n%s", cm)
    save_feature_importance(model, X.columns)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error("Evaluation failed: %s", e)