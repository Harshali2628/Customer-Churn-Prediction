import json
import time

import joblib
import pandas as pd
import streamlit as st

import features  # noqa: F401  (the saved pipeline needs this module to unpickle)

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")


@st.cache_resource
def load_artifacts():
    """Load the model and its metrics once, not on every Streamlit rerun."""
    model = joblib.load("models/churn_model.pkl")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    return model, metrics


try:
    model, metrics = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python churn_prediction.py` first.")
    st.stop()

threshold = metrics["threshold"]
tuned = metrics["tuned"]

st.title("Customer Churn Prediction")
st.caption("Random Forest trained on the Telco Customer Churn dataset.")

st.sidebar.title("About")
st.sidebar.write("This ML app predicts customer churn using a tuned Random Forest.")
st.sidebar.markdown("### Model performance (held-out test set)")
st.sidebar.metric("Recall (churners caught)", f"{tuned['recall']*100:.0f}%")
st.sidebar.metric("ROC-AUC", f"{tuned['roc_auc']:.3f}")
st.sidebar.metric("F1-score", f"{tuned['f1']:.2f}")
st.sidebar.caption(
    f"Accuracy {tuned['accuracy']*100:.0f}% | decision threshold {threshold:.2f}. "
    "Accuracy alone is misleading here: always predicting 'stay' already "
    f"scores {(1 - metrics['dataset']['churn_rate'])*100:.0f}%."
)

# ------------------------------------------------------------------ user input
gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.slider("Tenure (months)", 0, 72, 12)

PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)

MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=840.0)

data = pd.DataFrame(
    {
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges],
    }
)

# ------------------------------------------------------------------ prediction
if st.button("Predict"):

    start = time.perf_counter()
    probability = float(model.predict_proba(data)[0][1])
    elapsed = time.perf_counter() - start

    if probability >= threshold:
        st.error("Customer is likely to Churn")
    else:
        st.success("Customer is likely to Stay")

    st.metric("Churn probability", f"{probability * 100:.1f}%")
    st.progress(min(probability, 1.0))
    st.caption(f"Prediction time: {elapsed * 1000:.0f} ms")
