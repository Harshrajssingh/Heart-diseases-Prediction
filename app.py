import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime

# ---------------------
# Page Config
# ---------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Load model & scaler
model = joblib.load("heart_disease_best_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------------
# Sidebar Navigation
# ---------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to:", ["🏠 Prediction Form", "📁 Saved Records"])
st.sidebar.markdown("---")
st.sidebar.info("Developed by **Harsh Raj Singh**")

# ============================================================================
# 🏠 PAGE 1 — PREDICTION PAGE
# ============================================================================
if page == "🏠 Prediction Form":

    st.title("❤️ Heart Disease Prediction")
    st.write("Fill the details below to check the risk of heart disease.")

    st.markdown("### 🧍 Patient Details")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 45)
        sex = st.selectbox("Sex(0 = female, 1 = male)", [0, 1])
        cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
        chol = st.number_input("Cholesterol", 100, 600, 200)

    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl(1 = yes, 0 = no)", [0, 1])
        restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
        exang = st.selectbox("Exercise Induced Angina(1 = yes, 0 = no)", [0, 1])
        oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 10.0, 1.0)

    st.markdown("### 🫀 Heart-Related Features")
    col3, col4 = st.columns(2)

    with col3:
        slope = st.selectbox("Slope (0-2)", [0, 1, 2])

    with col4:
        ca = st.selectbox("No. of Major Vessels (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thal (1-3)(1 = normal, 2 = fixed defect, 3 = reversible defect)", [1, 2, 3])

    # Convert input to DataFrame
    input_df = pd.DataFrame(
        [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
        columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    )

    # Initialize session state for prediction
    if "prediction" not in st.session_state:
        st.session_state.prediction = None

    st.markdown("---")
    if st.button("🔍 Predict", use_container_width=True):
        scaled_data = scaler.transform(input_df)
        st.session_state.prediction = model.predict(scaled_data)[0]

        if st.session_state.prediction == 1:
            st.error("### ⚠️ High Risk of Heart Disease\nImmediate medical consultation recommended.")
        else:
            st.success("### ✅ No Heart Disease Detected\nHealthy heart condition.")

    # Save Prediction
    if st.session_state.prediction is not None:
        if st.button("💾 Save Record", use_container_width=True):
            input_df["prediction"] = st.session_state.prediction
            input_df["date_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            filename = "saved_records.csv"
            if os.path.exists(filename):
                input_df.to_csv(filename, mode="a", header=False, index=False)
            else:
                input_df.to_csv(filename, index=False)
            st.success("✔ Record Saved Successfully!")

# ============================================================================
# 📁 PAGE 2 — SAVED RECORDS
# ============================================================================
elif page == "📁 Saved Records":

    st.title("📄 Saved Patient Records")

    if os.path.exists("saved_records.csv"):
        df = pd.read_csv("saved_records.csv")
        df.columns = [col.upper() for col in df.columns]
        st.dataframe(df, height=400)

        st.download_button(
            label="⬇ Download CSV",
            data=df.to_csv(index=False),
            file_name="saved_records.csv",
            mime="text/csv"
        )
    else:
        st.info("No records saved yet!")
