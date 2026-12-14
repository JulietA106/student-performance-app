# Student Performance Predictor
# Streamlit app for the BCSC 407 midsem model (Logistic Regression pipeline)

import joblib
import pandas as pd
import streamlit as st

# ---------- 1. Page set-up ----------
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.write(
    "Enter a student's details and the model predicts whether they will "
    "**pass or fail** the final exam."
)


# ---------- 2. Load the trained model ----------
# cache_resource loads the file once, not on every click
@st.cache_resource
def load_model():
    return joblib.load("student_model.joblib")


model = load_model()

# ---------- 3. Input form ----------
# The column names must match the ones the model was trained on
with st.form("student_form"):
    st.subheader("Student details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=15, max_value=40, value=22)
        gender = st.selectbox("Gender", ["Female", "Male"])
        programme = st.selectbox(
            "Programme",
            ["Computer Science", "Computer Engineering", "Information Technology"],
        )
        internet = st.selectbox("Internet access", ["Yes", "No"])
        participation = st.selectbox("Participation level", ["Low", "Medium", "High"])

    with col2:
        attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, step=1.0)
        study_hours = st.slider("Study hours per week", 0.0, 40.0, 8.0, step=0.5)
        gpa = st.slider("Previous GPA", 0.0, 4.0, 2.7, step=0.01)
        assignment = st.slider("Assignment score", 0.0, 100.0, 50.0, step=1.0)
        sleep = st.slider("Sleep hours per night", 0.0, 12.0, 7.0, step=0.1)

    submitted = st.form_submit_button("Predict")

# ---------- 4. Make the prediction ----------
if submitted:
    # One row, with exactly the same columns as X in the notebook
    student = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Programme": programme,
        "Attendance_Percent": attendance,
        "Study_Hours_Per_Week": study_hours,
        "Previous_GPA": gpa,
        "Assignment_Score": assignment,
        "Internet_Access": internet,
        "Participation_Level": participation,
        "Sleep_Hours": sleep,
    }])

    # The model was trained with Fail = 0 and Pass = 1, so turn numbers back into words
    def to_word(result):
        return "Pass" if str(result) in ("1", "Pass") else "Fail"

    prediction = to_word(model.predict(student)[0])

    # Probability of each class, e.g. {"Fail": 0.32, "Pass": 0.68}
    probabilities = {
        to_word(c): p for c, p in zip(model.classes_, model.predict_proba(student)[0])
    }
    confidence = probabilities[prediction] * 100

    if prediction == "Pass":
        st.success(f"Prediction: **PASS** ({confidence:.1f}% confidence)")
    else:
        st.error(f"Prediction: **FAIL** ({confidence:.1f}% confidence)")

    st.progress(float(probabilities["Pass"]), text=f"Chance of passing: {probabilities['Pass'] * 100:.1f}%")

# ---------- 5. About the model ----------
with st.expander("About this model"):
    st.write(
        "- **Algorithm:** Logistic Regression (scikit-learn)\n"
        "- **Data:** 400 student records, 10 features\n"
        "- **Preprocessing:** median/most-frequent imputation, scaling, one-hot encoding\n"
        "- **Test accuracy:** 67.5%\n\n"
        "This is a learning project. Predictions are estimates, not final results."
    )
