import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ========== Page Config ==========
st.set_page_config(page_title="🩺 Multi-Disease Prediction", page_icon="🩺", layout="wide")

# ========== Centered Login ==========
def login():
    st.markdown("<h1 style='text-align: center;'>🩺 Multi-Disease Prediction Login</h1>", unsafe_allow_html=True)
    st.image("assets/header.png", use_column_width=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if username == "admin" and password == "password123":
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("❌ Invalid credentials. Please try again.")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login()
    st.stop()

# ========== Show Header ==========
st.image("assets/header.png", use_column_width=True)
st.markdown("## 🩺 **Multi-Disease Prediction System**")

st.sidebar.image("assets/sidebar_logo.png", width=150)
st.sidebar.markdown("### 🔷 Select Disease to Predict")
disease = st.sidebar.radio("Choose disease:", ["Heart Disease", "Stroke", "Diabetes"])

# ========== Load Models ==========
models = {
    "Heart Disease": joblib.load("models/RandomForest.pkl"),
    "Stroke": joblib.load("models/stroke_model.pkl"),
    "Diabetes": joblib.load("models/diabetes_model.pkl")
}
imputer = joblib.load("models/imputer.pkl")
scaler = joblib.load("models/scaler.pkl")

# ========== Forms ==========
def heart_form():
    st.markdown("### ❤️ Heart Disease Prediction")

    col1, col2 = st.columns(2)
    with col1:
        height = st.number_input("Height (m)", 1.0, 2.5, 1.7)
        weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0)
        bmi = weight / (height ** 2)

        smoking = 1 if st.radio("Do you smoke?", ["No", "Yes"]) == "Yes" else 0
        alcohol = 1 if st.radio("Do you drink alcohol?", ["No", "Yes"]) == "Yes" else 0
        stroke = 1 if st.radio("Have you had a stroke?", ["No", "Yes"]) == "Yes" else 0
        physical_health = st.slider("Poor Physical Health (days)", 0, 30, 5)
        mental_health = st.slider("Poor Mental Health (days)", 0, 30, 5)

    with col2:
        diff_walking = 1 if st.radio("Difficulty walking?", ["No", "Yes"]) == "Yes" else 0
        sex = 1 if st.radio("Sex", ["Male", "Female"]) == "Female" else 0
        age = st.slider("Age", 1, 99, 45)

        race = 3  # White

        diabetic = 1 if st.radio("Are you diabetic?", ["No", "Yes"]) == "Yes" else 0
        physical_activity = 1 if st.radio("Do you exercise regularly?", ["No", "Yes"]) == "Yes" else 0

        gen_health_options = {
            "Excellent": 0,
            "Very good": 1,
            "Good": 2,
            "Fair": 3,
            "Poor": 4
        }
        gen_health = gen_health_options[
            st.selectbox("General Health", list(gen_health_options.keys()))
        ]

        sleep_time = st.slider("Average Sleep Time (hours)", 0, 24, 7)
        asthma = 1 if st.radio("Do you have asthma?", ["No", "Yes"]) == "Yes" else 0
        kidney = 1 if st.radio("Do you have kidney disease?", ["No", "Yes"]) == "Yes" else 0

    input_data = [bmi, smoking, alcohol, stroke, physical_health, mental_health,
                  diff_walking, sex, age, race, diabetic, physical_activity,
                  gen_health, sleep_time, asthma, kidney]

    if st.button("🧪 Predict Heart Disease"):
        df = pd.DataFrame([input_data])
        df = imputer.transform(df)
        df = scaler.transform(df)
        proba = models["Heart Disease"].predict_proba(df)[0][1]
        pred = 1 if proba >= 0.5 else 0

        st.success("✅ At Risk of Heart Disease" if pred == 1 else "🟢 No Risk Detected")
        st.progress(int(proba * 100))
        fig, ax = plt.subplots()
        ax.pie([proba, 1 - proba], labels=['Risk', 'Healthy'], autopct='%1.1f%%', colors=['red', 'green'])
        st.pyplot(fig)

def stroke_form():
    st.markdown("### 🧠 Stroke Prediction")

    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    gender = {"Male": 1, "Female": 0, "Other": 2}[gender]

    age = st.number_input("Age", 1, 100, 45)
    hypertension = 1 if st.radio("Hypertension?", ["No", "Yes"]) == "Yes" else 0
    heart_disease = 1 if st.radio("Heart Disease?", ["No", "Yes"]) == "Yes" else 0
    married = 1 if st.radio("Ever Married?", ["No", "Yes"]) == "Yes" else 0
    work = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "Children", "Never_worked"])
    work = {"Private": 2, "Self-employed": 3, "Govt_job": 0, "Children": 1, "Never_worked": 4}[work]
    residence = 1 if st.radio("Residence Type", ["Rural", "Urban"]) == "Urban" else 0
    glucose = st.number_input("Average Glucose Level", 40.0, 300.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    smoking = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])
    smoking = {"never smoked": 2, "formerly smoked": 1, "smokes": 3, "Unknown": 0}[smoking]

    input_data = [[gender, age, hypertension, heart_disease, married, work, residence, glucose, bmi, smoking]]

    if st.button("🧪 Predict Stroke"):
        df = pd.DataFrame(input_data)
        proba = models["Stroke"].predict_proba(df)[0][1]
        pred = 1 if proba >= 0.55 else 0

        st.success("✅ Stroke Risk" if pred == 1 else "🟢 No Stroke Risk")
        st.progress(int(proba * 100))
        fig, ax = plt.subplots()
        ax.pie([proba, 1 - proba], labels=['Risk', 'Healthy'], autopct='%1.1f%%', colors=['red', 'green'])
        st.pyplot(fig)

def diabetes_form():
    st.markdown("### 🍬 Diabetes Prediction")

    input_data = [
        st.number_input("Pregnancies", 0, 20, 2),
        st.number_input("Glucose", 0, 200, 120),
        st.number_input("Blood Pressure", 0, 150, 70),
        st.number_input("Skin Thickness", 0, 100, 20),
        st.number_input("Insulin", 0.0, 900.0, 80.0),
        st.number_input("BMI", 10.0, 60.0, 25.0),
        st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5),
        st.number_input("Age", 10, 100, 33)
    ]

    if st.button("🧪 Predict Diabetes"):
        df = pd.DataFrame([input_data])
        proba = models["Diabetes"].predict_proba(df)[0][1]
        pred = 1 if proba >= 0.5 else 0

        st.success("✅ Diabetes Detected" if pred == 1 else "🟢 No Diabetes")
        st.progress(int(proba * 100))
        fig, ax = plt.subplots()
        ax.pie([proba, 1 - proba], labels=['Risk', 'Healthy'], autopct='%1.1f%%', colors=['red', 'green'])
        st.pyplot(fig)

# ========== Tabs ==========
tab1, tab2 = st.tabs(["🏠 Prediction Form", "📊 Reports & Graphs"])

with tab1:
    if disease == "Heart Disease":
        heart_form()
    elif disease == "Stroke":
        stroke_form()
    elif disease == "Diabetes":
        diabetes_form()

with tab2:
    st.image("plots/RandomForest_conf_matrix.png", caption="Heart Disease Confusion Matrix")
    st.image("plots/stroke_conf_matrix.png", caption="Stroke Confusion Matrix")
