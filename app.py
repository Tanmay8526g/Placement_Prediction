"""PlaceWise - Placement Eligibility Predictor (Streamlit app)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import explain, predict_model_score, predict_student

BASE = Path(__file__).parent
FIGURE_DIR = BASE / "reports" / "figures"
REPORT_DIR = BASE / "reports"

HISTORICAL_METRICS = {
    "selected_model": "Logistic Regression",
    "accuracy": 0.5669,
    "precision": 0.5753785830178475,
    "recall": 0.7813991920675726,
    "f1": 0.6627472356330789,
    "roc_auc": 0.5818757055135171,
    "majority_baseline_accuracy": 0.5446,
}
HISTORICAL_COMPARISON = [
    {"model": "Logistic Regression", "cv_accuracy_mean": 0.568525, "cv_accuracy_std": 0.0033386,
     "cv_roc_auc_mean": 0.5818263, "cv_roc_auc_std": 0.005254, "selected": True},
    {"model": "Linear SVM", "cv_accuracy_mean": 0.5685125, "cv_accuracy_std": 0.0034911,
     "cv_roc_auc_mean": 0.581832, "cv_roc_auc_std": 0.0052564, "selected": False},
    {"model": "Random Forest", "cv_accuracy_mean": 0.5662125, "cv_accuracy_std": 0.0027473,
     "cv_roc_auc_mean": 0.5788499, "cv_roc_auc_std": 0.0043039, "selected": False},
    {"model": "Gradient Boosting", "cv_accuracy_mean": 0.5657, "cv_accuracy_std": 0.0027095,
     "cv_roc_auc_mean": 0.5774577, "cv_roc_auc_std": 0.0045294, "selected": False},
    {"model": "Decision Tree", "cv_accuracy_mean": 0.5600875, "cv_accuracy_std": 0.0023706,
     "cv_roc_auc_mean": 0.5618281, "cv_roc_auc_std": 0.0026304, "selected": False},
    {"model": "Majority baseline", "cv_accuracy_mean": 0.5445875, "cv_accuracy_std": 0.0000306,
     "cv_roc_auc_mean": 0.5, "cv_roc_auc_std": 0.0, "selected": False},
]
HISTORICAL_CLASSIFICATION_REPORT = [
    {"class": "Not Placed", "precision": 0.5428, "recall": 0.3104, "f1-score": 0.3949, "support": 9108},
    {"class": "Placed", "precision": 0.5754, "recall": 0.7814, "f1-score": 0.6627, "support": 10892},
]

st.set_page_config(page_title="PlaceWise", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    """Load the trusted model artifact once and reuse it for every user."""
    from src.predict import load_model as load_prediction_model
    return load_prediction_model()


def load_report(name, fallback):
    """Load a local historical report, or use the documented prior summary."""
    path = REPORT_DIR / name
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame(fallback)


def show_figure(name, caption):
    """Display a local evaluation figure when it is available."""
    path = FIGURE_DIR / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
        return True
    return False


def page_home():
    st.title("🎓 PlaceWise")
    st.subheader("Placement Eligibility Prediction")
    st.write(
        "PlaceWise is an educational prototype that estimates whether a "
        "student may be Placed or Not Placed. Predictions are rough guidance "
        "signals, not final eligibility or hiring decisions."
    )
    if not (BASE / "models" / "best_model.joblib").is_file():
        st.warning(
            "Predictions are unavailable because the compatible model artifact "
            "is missing from this deployment. Verify that "
            "models/best_model.joblib is present in the deployed revision."
        )


def page_predict():
    st.header("Predict placement")
    st.caption(
        "Enter the student details. Inputs are checked against supported ranges; "
        "the estimate is not an eligibility or hiring decision."
    )

    left, right = st.columns([2, 1])
    with left:
        a, b = st.columns(2)
        cgpa = a.number_input("CGPA (0 to 10)", 0.0, 10.0, 7.5, 0.1)
        backlogs = b.number_input("Backlogs", 0, 6, 0)
        internships = a.number_input("Internships", 0, 8, 1)
        projects = b.number_input("Projects", 0, 13, 3)
        certs = a.number_input("Certifications", 0, 11, 2)
        attendance = b.slider("Attendance %", 0, 100, 85)
        coding = st.slider("Coding skill score", 0, 100, 70)
        aptitude = st.slider("Aptitude score", 0, 100, 65)
        comm = st.slider("Communication skill score", 0, 100, 68)
        mock = st.slider("Mock interview score", 0, 100, 65)
        go = st.button("Predict", type="primary")
    with right:
        st.markdown("**What the fields mean**")
        st.caption(
            "The model uses these ten fields together. Dataset associations are weak "
            "and do not show that changing a feature causes a placement outcome."
        )

    if go:
        student = {
            "cgpa": cgpa, "internships_count": internships,
            "projects_count": projects, "certifications_count": certs,
            "coding_skill_score": coding, "aptitude_score": aptitude,
            "communication_skill_score": comm, "mock_interview_score": mock,
            "attendance_percentage": attendance, "backlogs": backlogs,
        }
        try:
            artifact = load_model()
            label, probability = predict_student(student, model=artifact)
        except FileNotFoundError:
            st.error(
                "Prediction is unavailable because the compatible model "
                "artifact is missing from this deployment. Verify that "
                "models/best_model.joblib is present in the deployed revision."
            )
            return
        except ValueError as exc:
            st.error(f"Could not make a prediction: {exc}")
            return

        st.divider()
        st.subheader("Result")
        if label == "Likely Placed":
            st.success("Likely **Placed**")
        else:
            st.warning("Likely **Not Placed**")
        if probability is not None:
            st.metric("Calibrated estimate", f"{probability:.1%}")
            st.progress(probability)
        else:
            model_score = predict_model_score(student, model=artifact)
            if model_score is not None:
                st.metric("Model score (not a probability)", f"{model_score:.1%}")
                st.progress(model_score)
                st.info(
                    "This percentage is the model's score, not the student's "
                    "chance of placement. The score has not been independently "
                    "validated or established as reliably calibrated."
                )
            else:
                st.info(
                    "This model does not provide a score that can be shown as "
                    "a percentage."
                )
        contributions = explain(student, model=artifact)
        if contributions is not None:
            st.markdown("**How these inputs influenced the model score**")
            feature_labels = {
                "cgpa": "CGPA",
                "internships_count": "Internships",
                "projects_count": "Projects",
                "certifications_count": "Certifications",
                "coding_skill_score": "Coding skill",
                "aptitude_score": "Aptitude",
                "communication_skill_score": "Communication",
                "mock_interview_score": "Mock interview",
                "attendance_percentage": "Attendance",
                "backlogs": "Backlogs",
            }
            st.bar_chart(
                pd.DataFrame({
                    "Model contribution": contributions.rename(index=feature_labels)
                }),
                horizontal=True,
            )
            st.caption(
                "Positive and negative values show direction in this linear model's "
                "score, not causal effects or guaranteed ways to change an outcome."
            )
        st.caption(
            "This model has weak predictive performance and is not validated for "
            "real placement decisions. Treat the result as an uncertain estimate, "
            "not a guarantee."
        )


def page_insights():
    st.header("Dataset information")
    st.warning(
        "The figures below summarize a historical local dataset copy. Its "
        "source, identity, collection process, and reuse rights are unverified; "
        "these summaries are not evidence about real student populations."
    )
    with st.container(horizontal=True):
        st.metric("Historical records", "100,000", border=True)
        st.metric("Historical columns", "26", border=True)
        st.metric("Placed label share", "54.46%", border=True)
        st.metric("Not Placed label share", "45.54%", border=True)

    distribution = pd.DataFrame({
        "Placement status": ["Not Placed", "Placed"],
        "Records in historical copy": [45541, 54459],
    })
    st.subheader("Historical target distribution")
    st.bar_chart(
        distribution,
        x="Placement status",
        y="Records in historical copy",
    )
    st.caption(
        "Counts are from the prior local-file audit. The data file itself is "
        "not included in this repository and the records' provenance is not verified."
    )

    st.subheader("Exploratory figures")
    left, right = st.columns(2)
    with left:
        show_figure("03_placement_rate_groups.png",
                    "Historical placement-rate comparisons by group")
        show_figure("01_target_distribution.png",
                    "Historical target distribution")
    with right:
        show_figure("04_correlation_with_target.png",
                    "Historical feature correlations; associations are not causal")
        show_figure("02_histograms.png",
                    "Historical distributions of selected numeric fields")
    if not any((FIGURE_DIR / name).is_file() for name in (
        "01_target_distribution.png",
        "02_histograms.png",
        "03_placement_rate_groups.png",
        "04_correlation_with_target.png",
    )):
        st.info(
            "Detailed historical figures are available only in the local "
            "working copy; generated report images are not published."
        )


def page_model():
    st.header("Model results")
    st.warning(
        "These are historical results from the previous local run on data of "
        "unverified provenance. They have not been independently reproduced "
        "from this public deployment and do not establish real-world performance."
    )
    metrics_frame = load_report("final_metrics.csv", [HISTORICAL_METRICS])
    metrics = metrics_frame.iloc[0]
    with st.container(horizontal=True):
        st.metric("Accuracy", f"{metrics['accuracy']:.4f}", border=True)
        st.metric("Precision (Placed)", f"{metrics['precision']:.4f}", border=True)
        st.metric("Recall (Placed)", f"{metrics['recall']:.4f}", border=True)
        st.metric("F1-score (Placed)", f"{metrics['f1']:.4f}", border=True)
    with st.container(horizontal=True):
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}", border=True)
        st.metric(
            "Majority baseline accuracy",
            f"{metrics['majority_baseline_accuracy']:.4f}",
            border=True,
        )
    st.caption(
        f"Selected historical model: {metrics['selected_model']}. Accuracy was "
        f"{(metrics['accuracy'] - metrics['majority_baseline_accuracy']) * 100:.2f} "
        "percentage points above the majority baseline; the recorded predictive signal is weak."
    )

    st.subheader("Historical five-fold cross-validation comparison")
    comparison = load_report("model_comparison.csv", HISTORICAL_COMPARISON)
    display_columns = [
        "model", "cv_accuracy_mean", "cv_accuracy_std",
        "cv_roc_auc_mean", "cv_roc_auc_std", "selected",
    ]
    st.dataframe(
        comparison[display_columns].rename(columns={
            "model": "Model",
            "cv_accuracy_mean": "Accuracy mean",
            "cv_accuracy_std": "Accuracy SD",
            "cv_roc_auc_mean": "ROC-AUC mean",
            "cv_roc_auc_std": "ROC-AUC SD",
            "selected": "Selected",
        }),
        hide_index=True,
    )

    st.subheader("Historical held-out classification report")
    report_path = REPORT_DIR / "classification_report.csv"
    if report_path.is_file():
        classification = pd.read_csv(report_path, index_col=0)
        classification.index.name = "Class"
        st.dataframe(classification, width="stretch")
    else:
        st.dataframe(
            pd.DataFrame(HISTORICAL_CLASSIFICATION_REPORT),
            hide_index=True,
        )

    st.subheader("Historical evaluation figures")
    left, right = st.columns(2)
    with left:
        show_figure("06_confusion_matrix.png",
                    "Confusion matrix from the historical holdout")
        show_figure("08_feature_importance.png",
                    "Historical model weights; these are not causal effects")
    with right:
        show_figure("07_roc_curve.png",
                    "ROC curve from the historical holdout")
        show_figure("11_calibration_curve.png",
                    "Calibration plot from the historical holdout")
    if not any((FIGURE_DIR / name).is_file() for name in (
        "06_confusion_matrix.png",
        "07_roc_curve.png",
        "08_feature_importance.png",
        "11_calibration_curve.png",
    )):
        st.info(
            "Historical charts are not included in the public repository. "
            "The metrics above are the documented historical summary."
        )


def page_about():
    st.header("About this project")
    st.markdown("""
**Dataset:** student_placement_prediction_dataset_2026.csv, 100,000 rows and 26 columns.
This is a historical local dataset size; its source, licence, identity, and
collection process have not been independently verified.

**Data decisions**
- `student_id` removed: only an identifier.
- `salary_package_lpa` removed: it is 0 for every Not Placed student, so it leaks the answer.
- Gender, branch and college tier are excluded to reduce unfair prediction
  risks; this does not establish that the model is fair.

**Method:** exact duplicates are removed; invalid values are reported rather than silently
clipped. Missing feature values are imputed inside a training-fitted pipeline. A fixed
stratified 80:20 holdout is reserved for final evaluation; candidate models are compared
with five-fold stratified cross-validation on the training portion.

**Limitations:** cross-validated ROC-AUC is close to random ranking, and test accuracy
is only modestly above the majority baseline. The original source and collection process
are unverified; results may not generalize to a real institution or placement cycle.
""")


PAGES = {"Home": page_home, "Predict": page_predict, "Insights": page_insights,
         "Model": page_model, "About": page_about}
choice = st.sidebar.radio("PlaceWise", list(PAGES))
PAGES[choice]()