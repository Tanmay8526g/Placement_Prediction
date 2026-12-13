"""Train, compare, and persist the PlaceWise classification pipeline."""

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.features import FEATURES, make_preprocessor, prepare_data

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
RESULTS_PATH = ROOT_DIR / "reports" / "model_comparison.csv"
RANDOM_STATE = 42
CV_SPLITS = 5


def split_data(X, y):
    """Create one reproducible stratified 80:20 holdout split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train size: %d, test size: %d", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def make_pipeline(classifier):
    """Keep preprocessing and classification together for CV and inference."""
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier),
    ])


def candidate_models():
    """Return a modest, reproducible set of classification candidates."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=50, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=8, min_samples_leaf=50,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(
            C=0.1, max_iter=5000, random_state=RANDOM_STATE
        ),
    }


def compare_models(X_train, y_train):
    """Compare baselines and candidates on the same stratified CV folds."""
    cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    candidates = {"Majority baseline": DummyClassifier(strategy="most_frequent")}
    candidates.update(candidate_models())

    rows = []
    for name, classifier in candidates.items():
        scores = cross_validate(
            make_pipeline(classifier), X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
        )
        row = {"model": name}
        for metric in scoring:
            row[f"cv_{metric}_mean"] = scores[f"test_{metric}"].mean()
            row[f"cv_{metric}_std"] = scores[f"test_{metric}"].std()
        rows.append(row)
        logger.info(
            "%s: CV ROC-AUC %.4f (+/- %.4f), accuracy %.4f",
            name, row["cv_roc_auc_mean"], row["cv_roc_auc_std"],
            row["cv_accuracy_mean"],
        )

    results = pd.DataFrame(rows).sort_values(
        "cv_roc_auc_mean", ascending=False
    ).reset_index(drop=True)
    eligible = results[results["model"] != "Majority baseline"]
    top = eligible.iloc[0]
    one_standard_error = top["cv_roc_auc_std"] / (CV_SPLITS ** 0.5)
    threshold = top["cv_roc_auc_mean"] - one_standard_error
    within_one_standard_error = set(
        eligible.loc[eligible["cv_roc_auc_mean"] >= threshold, "model"]
    )
    simplicity_order = [
        "Logistic Regression", "Linear SVM", "Decision Tree",
        "Random Forest", "Gradient Boosting",
    ]
    best_name = next(
        name for name in simplicity_order if name in within_one_standard_error
    )
    logger.info(
        "Selected %s using the one-standard-error rule (CV ROC-AUC threshold %.4f)",
        best_name, threshold,
    )
    return results, best_name


def main():
    X, y = prepare_data()
    X_train, _, y_train, _ = split_data(X, y)

    results, best_name = compare_models(X_train, y_train)
    best_pipeline = make_pipeline(candidate_models()[best_name])
    calibrated_model = CalibratedClassifierCV(
        estimator=best_pipeline,
        method="sigmoid",
        cv=StratifiedKFold(
            n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
        ),
        ensemble=False,
    )
    calibrated_model.fit(X_train, y_train)
    results["selected"] = results["model"].eq(best_name)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": calibrated_model,
        "features": FEATURES,
        "selected_model": best_name,
        "probability_supported": False,
    }, MODEL_PATH)
    logger.info("Saved selected %s pipeline to %s",
                best_name, MODEL_PATH)


if __name__ == "__main__":
    main()
