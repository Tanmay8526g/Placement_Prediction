"""PlaceWise - Placement Eligibility Predictor (Streamlit app)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import explain, predict_student

BASE = Path(__file__).parent

st.set_page_config(page_title="PlaceWise", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    """Load the trusted model artifact once and reuse it for every user."""
    from src.predict import load_model as load_prediction_model
    return load_prediction_model()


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
            "Predictions are unavailable because a compatible model artifact "
            "has not been provisioned. The public repository does not include "
            "a model."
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
                "Prediction is unavailable: a compatible model artifact has "
                "not been provisioned. Training requires an approved local "
                "dataset; no model is included in this repository."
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
            st.info(
                "A probability is not shown: this dataset has no independent "
                "validation cohort to establish reliable calibration."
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
    st.info(
        "Dataset files are not included. The provenance and reuse rights of "
        "previously inspected local data have not been independently verified."
    )


def page_model():
    st.header("Model results")
    st.info(
        "Historical evaluation outputs are not included in the public "
        "repository and are not independently reproducible here."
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