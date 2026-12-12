"""PlaceWise - Placement Eligibility Predictor (Streamlit app)."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "best_model.joblib"
FIG_DIR = BASE / "reports" / "figures"

FEATURES = [
    "cgpa", "internships_count", "projects_count", "certifications_count",
    "coding_skill_score", "aptitude_score", "communication_skill_score",
    "mock_interview_score", "attendance_percentage", "backlogs",
]

st.set_page_config(page_title="PlaceWise", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    """Load the trained model once and reuse it for every user."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(name):
    path = BASE / "reports" / name
    return pd.read_csv(path) if path.exists() else None


def show_figure(name, caption):
    path = FIG_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def page_home():
    st.title("🎓 PlaceWise")
    st.subheader("Know your placement readiness early")
    st.write("PlaceWise predicts whether a student is likely to be **Placed** or "
             "**Not Placed** from 10 student details. It was trained on a dataset "
             "of 100,000 students.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Students analysed", "100,000")
    c2.metric("Features used", "10")
    c3.metric("Placed in data", "54.5%")
    st.info("Go to **Predict** in the sidebar to try it.")


def page_predict():
    st.header("Predict placement")
    st.caption("Enter the student details. All values are checked to stay in a valid range.")
    model = load_model()

    left, right = st.columns([2, 1])
    with left:
        a, b = st.columns(2)
        cgpa = a.number_input("CGPA (0 to 10)", 0.0, 10.0, 7.5, 0.1)
        backlogs = b.number_input("Backlogs", 0, 20, 0)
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
        st.caption("Backlogs lower the chance. Internships, projects, coding skill "
                   "and mock interview score raise it the most in this data.")

    if go:
        row = pd.DataFrame([[cgpa, internships, projects, certs, coding, aptitude,
                             comm, mock, attendance, backlogs]], columns=FEATURES)
        prob = float(model.predict_proba(row)[0, 1])
        st.divider()
        st.subheader("Result")
        if prob >= 0.5:
            st.success(f"Likely **Placed** (probability {prob:.0%})")
        else:
            st.warning(f"Likely **Not Placed** (probability {prob:.0%})")
        st.progress(prob)
        st.caption("Warning: the model is only about 57% accurate. "
                   "Use it as a rough guide, not a final decision.")


def page_insights():
    st.header("Insights from 100,000 students")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("01_target_distribution.png", "Placed vs Not Placed")
        show_figure("03_placement_rate_groups.png", "Placement rate is almost the same in every group")
    with c2:
        show_figure("04_correlation_with_target.png", "All relationships with placement are weak")
        show_figure("08_feature_importance.png", "What the model uses")


def page_model():
    st.header("Model results")
    metrics = load_csv("final_metrics.csv")
    if metrics is not None:
        m = metrics.iloc[0]
        cols = st.columns(5)
        for col, name in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(name.upper(), f"{m[name]:.4f}")
    st.caption("Baseline accuracy (always predict Placed): 0.5446")
    comp = load_csv("model_comparison.csv")
    if comp is not None:
        st.subheader("Model comparison (cross-validated ROC-AUC)")
        st.dataframe(comp, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        show_figure("06_confusion_matrix.png", "Confusion matrix")
    with c2:
        show_figure("07_roc_curve.png", "ROC curve")


def page_about():
    st.header("About this project")
    st.markdown("""
**Dataset:** student_placement_prediction_dataset_2026.csv (GitHub), 100,000 rows, 26 columns.

**Data decisions**
- `student_id` removed: only an identifier.
- `salary_package_lpa` removed: it is 0 for every Not Placed student, so it leaks the answer.
- Gender, branch and college tier not used, to avoid an unfair prediction.

**Method:** 80:20 stratified split, Logistic Regression and Random Forest compared with ROC-AUC.

**Limitations:** accuracy is 56.7% against a 54.5% baseline. The columns in this dataset
explain placement only weakly, and the data source is unknown.
""")


PAGES = {"Home": page_home, "Predict": page_predict, "Insights": page_insights,
         "Model": page_model, "About": page_about}
choice = st.sidebar.radio("PlaceWise", list(PAGES))
PAGES[choice]()