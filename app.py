# churn_app.py

import streamlit as st
import pandas as pd
import joblib

# ---------------------------
# 1️⃣ Load trained model & columns
# ---------------------------
model = joblib.load("tele_churn_model.pkl")
train_columns = joblib.load("train_columns.pkl")

# ---------------------------
# 2️⃣ App Title
# ---------------------------
st.title("📊 Telco Customer Churn Prediction")
st.write("Enter customer details below to predict whether they will churn:")

# ---------------------------
# 3️⃣ Input form
# ---------------------------
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=1)
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=100.0)

# ---------------------------
# 4️⃣ Predict button
# ---------------------------
if st.button("Predict Churn"):
    # Collect inputs into DataFrame
    new_customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])
    
    # One-hot encode & align with training columns
    new_encoded = pd.get_dummies(new_customer)
    new_encoded = new_encoded.reindex(columns=train_columns, fill_value=0)
    
    # Predict
    prediction = model.predict(new_encoded)
    probability = model.predict_proba(new_encoded)

    # Display results
    st.subheader("Prediction Result:")
    st.write("✅ **Will Churn**" if prediction[0] else "✅ **Will Not Churn**")
    
    st.subheader("Prediction Probability:")
    st.write(f"Not Churn: {probability[0][0]*100:.2f}%")
    st.write(f"Churn: {probability[0][1]*100:.2f}%")
