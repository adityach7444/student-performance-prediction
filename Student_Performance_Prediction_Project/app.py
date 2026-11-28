from pathlib import Path
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FEATURES = [
    "attendance", "study_hours", "previous_marks",
    "assignment_score", "sleep_hours", "parental_support"
]

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_models():
    reg_path = OUT / "best_regression_model.joblib"
    clf_path = OUT / "best_classification_model.joblib"
    if not reg_path.exists() or not clf_path.exists():
        # First deployment: train the models automatically on the cloud server.
        subprocess.run([sys.executable, str(ROOT / "ml_run.py")], cwd=ROOT, check=True)
    return joblib.load(reg_path), joblib.load(clf_path)

reg_model, clf_model = load_models()

st.title("🎓 Student Performance Prediction")
st.caption("Machine Learning Based System to Predict the Final Score and Pass/Fail Result of Students")
st.info(
    "Academic demonstration project using a synthetic dataset. "
    "Predictions must not be used to make real academic decisions."
)

if reg_model is None or clf_model is None:
    st.error("Trained models were not found. Please run `python ml_run.py` first.")
    st.stop()

left, right = st.columns([1.05, 1])
with left:
    st.subheader("Enter Student Details")
    with st.form("student_form"):
        attendance = st.slider("Attendance (%)", 35, 100, 85)
        study_hours = st.slider("Daily study hours", 0.0, 9.0, 4.0, 0.5)
        previous_marks = st.slider("Previous examination marks", 20, 98, 70)
        assignment_score = st.slider("Assignment score", 10, 100, 75)
        sleep_hours = st.slider("Sleep hours per night", 3.5, 10.0, 7.0, 0.5)
        support_label = st.selectbox(
            "Parental support",
            ["None", "Low", "Medium", "High"],
            index=2
        )
        submitted = st.form_submit_button("Predict Student Performance", use_container_width=True)

    st.caption("Parental support scale: 0 = None, 1 = Low, 2 = Medium, 3 = High.")

with right:
    st.subheader("Prediction Result")
    if submitted:
        support_value = ["None", "Low", "Medium", "High"].index(support_label)
        student = pd.DataFrame([{
            "attendance": attendance,
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "sleep_hours": sleep_hours,
            "parental_support": support_value
        }], columns=FEATURES)

        predicted_score = float(np.clip(reg_model.predict(student)[0], 0, 100))
        predicted_class = int(clf_model.predict(student)[0])
        pass_probability = float(clf_model.predict_proba(student)[0][1])

        c1, c2 = st.columns(2)
        c1.metric("Predicted Final Score", f"{predicted_score:.2f} / 100")
        c2.metric("Pass Probability", f"{pass_probability * 100:.1f}%")
        if predicted_class == 1:
            st.success("Predicted Result: PASS")
        else:
            st.error("Predicted Result: FAIL")

        st.progress(min(max(pass_probability, 0.0), 1.0))
        st.write("**Input summary**")
        st.dataframe(student.rename(columns={
            "attendance": "Attendance (%)",
            "study_hours": "Study hours/day",
            "previous_marks": "Previous marks",
            "assignment_score": "Assignment score",
            "sleep_hours": "Sleep hours",
            "parental_support": "Parental support (0-3)"
        }), use_container_width=True, hide_index=True)
    else:
        st.write("Enter the student's details and click **Predict Student Performance**.")
        st.metric("Predicted Final Score", "—")
        st.metric("Predicted Result", "—")

st.divider()
st.subheader("Project Analytics")

data_path = ROOT / "student_data.csv"
if data_path.exists():
    df = pd.read_csv(data_path)
    a, b, c = st.columns(3)
    a.metric("Dataset Records", f"{len(df):,}")
    b.metric("Average Final Score", f"{df['final_score'].mean():.2f}")
    c.metric("Pass Percentage", f"{df['result'].mean() * 100:.1f}%")
    with st.expander("Preview generated student dataset"):
       st.dataframe(df, use_container_width=True, height=500)
else:
    st.warning("Dataset not found. Run `python ml_run.py` to generate it.")

chart_files = [
    ("Score Distribution", "score_distribution.png"),
    ("Correlation Heatmap", "correlation_heatmap.png"),
    ("Actual vs Predicted", "actual_vs_predicted.png"),
    ("Confusion Matrices", "confusion_matrices.png"),
    ("Feature Importance", "feature_importance.png"),
]
for start in range(0, len(chart_files), 2):
    cols = st.columns(2)
    for col, (title, filename) in zip(cols, chart_files[start:start+2]):
        image_path = OUT / filename
        with col:
            st.markdown(f"**{title}**")
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
            else:
                st.caption(f"{filename} not generated yet.")

results_path = OUT / "results.json"
if results_path.exists():
    with st.expander("View model evaluation metrics"):
       import json
metrics = json.loads(results_path.read_text(encoding="utf-8"))
st.json(metrics)

st.divider()
st.caption("Developed as a Python for Data Science mini project | Student Performance Prediction")
