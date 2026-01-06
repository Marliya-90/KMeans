import streamlit as st
import joblib
import numpy as np

# Load saved model & scaler
scaler = joblib.load("Scaler.pkl")
kmeans = joblib.load("Kmeans_model.pkl")

st.title("🛍️ Customer Segmentation App")
st.write("Enter customer details to predict the cluster")

# User Inputs
annual_income = st.number_input(
    "Annual Income (k$)", min_value=0.0, max_value=200.0, value=50.0
)
spending_score = st.number_input(
    "Spending Score (1-100)", min_value=1.0, max_value=100.0, value=50.0
)

# Predict button
if st.button("Predict Cluster"):
    data = np.array([[annual_income, spending_score]])
    data_scaled = scaler.transform(data)
    cluster = kmeans.predict(data_scaled)

    st.success(f"🎯 Customer belongs to **Cluster {cluster[0]}**")
