from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "diabetes_rf_model.pkl"
SCALER_PATH = PROJECT_ROOT / "model" / "diabetes_scaler.pkl"

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_diabetes(input_dict):
    model, scaler = load_artifacts()
    df = pd.DataFrame([input_dict], columns=FEATURE_NAMES)
    scaled = scaler.transform(df)
    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]
    return prediction, probability


st.set_page_config(page_title="Diabetes Prediction")
st.title("Diabetes Prediction")
st.write(
    "This app estimates the likelihood of diabetes from common medical measurements. "
    "It is a portfolio ML demo and should not be used as medical advice."
)

with st.expander("Input guide"):
    st.markdown(
        """
**Pregnancies**
- Number of times pregnant. Enter 0 if not applicable.

**Glucose (mg/dL)**
- Fasting blood glucose, measured before eating.
- Below 100 is normal, 100-125 is prediabetic range, and 126+ is diabetic range.

**Blood Pressure (mm Hg)**
- Enter the diastolic value, the bottom number in a BP reading.
- Example: for 120/80, enter 80.

**Skin Thickness (mm)**
- Triceps skinfold thickness measured using calipers.
- It is used as a body fat indicator.

**Insulin (mu U/ml)**
- Fasting insulin level.
- Higher values can indicate insulin resistance.

**BMI (kg/m2)**
- Body Mass Index.
- Below 18.5 is underweight, 18.5-24.9 is normal, 25-29.9 is overweight, and 30+ is obese.

**Diabetes Pedigree Function**
- Family-history risk score.
- Lower values indicate lower family-history risk.

**Age**
- Age in years.
"""
    )

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 120)
    bloodpressure = st.number_input("BloodPressure", 0, 140, 70)
    skinthickness = st.number_input("SkinThickness", 0, 100, 20)
    insulin = st.number_input("Insulin", 0, 900, 80)

with col2:
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 100, 33)

input_dict = {
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": bloodpressure,
    "SkinThickness": skinthickness,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": dpf,
    "Age": age,
}

if st.button("Predict"):
    pred, prob = predict_diabetes(input_dict)

    if pred == 1:
        st.error("Likely diabetic")
    else:
        st.success("Not diabetic")

    st.metric("Probability of Diabetes", f"{prob * 100:.1f}%")

if st.checkbox("Show model feature importance"):
    model, _ = load_artifacts()
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots()
    ax.barh(np.array(FEATURE_NAMES)[sorted_idx], importances[sorted_idx])
    ax.set_title("Feature Importance (Random Forest)")
    st.pyplot(fig)
