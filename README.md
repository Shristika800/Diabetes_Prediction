# Diabetes Prediction

Streamlit app and notebook for predicting diabetes likelihood from the Pima-style diabetes dataset. The project trains a Random Forest model, saves the fitted model/scaler, and exposes a small interactive app for manual prediction.

## Project Structure

- `app/diabetes_app.py` - Streamlit interface for entering patient measurements and viewing predictions.
- `data/diabetes.csv` - tabular diabetes dataset used by the notebook.
- `model/` - saved Random Forest and scaler artifacts.
- `notebook/Diabetes_Prediction.ipynb` - exploratory training notebook.

## How To Run

```powershell
pip install -r requirements.txt
streamlit run app/diabetes_app.py
```

## Features

- Interactive inputs for pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age.
- Predicted diabetes class with probability score.
- Optional Random Forest feature-importance chart.

## Note

This is a portfolio machine learning project, not a medical diagnostic tool. Real healthcare decisions should involve qualified medical professionals and validated clinical systems.
