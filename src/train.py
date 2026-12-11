"""Train and compare models for the Placement Eligibility project."""

import logging
import os

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import prepare_data

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = "models/best_model.joblib"
RESULTS_PATH = "reports/model_comparison.csv"
RANDOM_STATE = 42


def split_data(X, y):
    """80:20 split. random_state keeps it the same every run,
    stratify keeps the Placed / Not Placed ratio equal in both parts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def run_baseline(X_train, X_test, y_train, y_test):
    """Baseline: always predict the most common class."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    acc = accuracy_score(y_test, dummy.predict(X_test))
    logger.info("Baseline accuracy (always predict Placed): %.4f", acc)
    return acc


def train_logistic(X_train, y_train):
    """Logistic Regression with scaling. Returns model and CV ROC-AUC."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    score = cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc").mean()
    model.fit(X_train, y_train)
    logger.info("Logistic Regression CV ROC-AUC: %.4f", score)
    return model, score


def train_random_forest(X_train, y_train):
    """Random Forest tuned with GridSearchCV. Returns model and CV ROC-AUC."""
    param_grid = {
        "max_depth": [5, 10],
        "min_samples_leaf": [50, 200],
    }
    grid = GridSearchCV(
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid, cv=3, scoring="roc_auc")
    grid.fit(X_train, y_train)
    logger.info("Random Forest best params: %s", grid.best_params_)
    logger.info("Random Forest CV ROC-AUC: %.4f", grid.best_score_)
    return grid.best_estimator_, grid.best_score_


def main():
    X, y, _ = prepare_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    baseline_acc = run_baseline(X_train, X_test, y_train, y_test)

    lr_model, lr_score = train_logistic(X_train, y_train)
    rf_model, rf_score = train_random_forest(X_train, y_train)

    results = pd.DataFrame({
        "model": ["Logistic Regression", "Random Forest"],
        "cv_roc_auc": [lr_score, rf_score],
    })
    os.makedirs("reports", exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    if lr_score >= rf_score:
        best, name = lr_model, "Logistic Regression"
    else:
        best, name = rf_model, "Random Forest"
    logger.info("Best model: %s", name)

    os.makedirs("models", exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    logger.info("Saved best model to %s (baseline accuracy was %.4f)", MODEL_PATH, baseline_acc)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error("Training failed: %s", e)