from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("artifacts/student_grade_model.joblib")
META_PATH = Path("artifacts/metadata.json")

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.write(
    "Estimate a student's final mathematics grade (0–20) from background, "
    "study habits and school-related information."
)
st.info(
    "This is an educational demonstration, not an official grading tool. "
    "Predictions are estimates and should not be used to make decisions about students."
)

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Run `python train.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("prediction_form"):
    st.subheader("Student information")
    c1, c2 = st.columns(2)

    with c1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        age = st.slider("Age", 15, 22, 17)
        address = st.selectbox("Home address", ["U", "R"], help="U = urban, R = rural")
        famsize = st.selectbox("Family size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parents' cohabitation status", ["T", "A"])
        Medu = st.selectbox("Mother's education (0–4)", [0, 1, 2, 3, 4], index=2)
        Fedu = st.selectbox("Father's education (0–4)", [0, 1, 2, 3, 4], index=2)
        Mjob = st.selectbox("Mother's job", ["teacher", "health", "services", "at_home", "other"])
        Fjob = st.selectbox("Father's job", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("Reason for choosing school", ["home", "reputation", "course", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        traveltime = st.selectbox("Travel time (1–4)", [1, 2, 3, 4])
        studytime = st.selectbox("Weekly study time (1–4)", [1, 2, 3, 4])
        failures = st.selectbox("Past class failures", [0, 1, 2, 3])
        schoolsup = st.selectbox("Extra educational support", ["no", "yes"])

    with c2:
        famsup = st.selectbox("Family educational support", ["no", "yes"])
        paid = st.selectbox("Extra paid classes", ["no", "yes"])
        activities = st.selectbox("Extra-curricular activities", ["no", "yes"])
        nursery = st.selectbox("Attended nursery school", ["no", "yes"])
        higher = st.selectbox("Wants higher education", ["no", "yes"])
        internet = st.selectbox("Internet access at home", ["no", "yes"])
        romantic = st.selectbox("In a romantic relationship", ["no", "yes"])
        famrel = st.selectbox("Family relationship quality (1–5)", [1, 2, 3, 4, 5])
        freetime = st.selectbox("Free time after school (1–5)", [1, 2, 3, 4, 5])
        goout = st.selectbox("Going out with friends (1–5)", [1, 2, 3, 4, 5])
        Dalc = st.selectbox("Workday alcohol consumption (1–5)", [1, 2, 3, 4, 5])
        Walc = st.selectbox("Weekend alcohol consumption (1–5)", [1, 2, 3, 4, 5])
        health = st.selectbox("Current health status (1–5)", [1, 2, 3, 4, 5])
        absences = st.number_input("School absences", min_value=0, max_value=100, value=2)
        schoolsup = schoolsup
        famsup = famsup

    submitted = st.form_submit_button("Predict final grade")

if submitted:
    row = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address,
        "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
        "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
        "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
        "activities": activities, "nursery": nursery, "higher": higher,
        "internet": internet, "romantic": romantic, "famrel": famrel,
        "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
        "health": health, "absences": absences,
    }])

    prediction = float(model.predict(row)[0])
    prediction = max(0.0, min(20.0, prediction))
    st.metric("Estimated final grade", f"{prediction:.1f} / 20")
    st.caption("The model estimates a score; it cannot know or guarantee a student's actual result.")
