import streamlit as st
import requests
import os

st.set_page_config(page_title="Iris Predictor", layout="centered")

st.title("Iris Classifier — Predict")

st.write("Provide the four iris features and press Predict.")

sepal_length = st.number_input("Sepal length", min_value=0.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width", min_value=0.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length", min_value=0.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width", min_value=0.0, value=0.2, step=0.1)

backend_url = st.text_input("Backend predict URL", value="http://localhost:8000/predict")

if st.button("Predict"):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        resp = requests.post(backend_url, json=payload, timeout=5)
    except Exception as e:
        st.error(f"Request failed: {e}")
    else:
        if resp.status_code == 200:
            data = resp.json()
            st.success(f"Predicted class: {data.get('predicted_class')}")
            probs = data.get('probabilities', {})
            if probs:
                st.subheader("Probabilities")
                for k, v in probs.items():
                    st.write(f"{k}: {v:.4f}")
        else:
            st.error(f"Prediction failed ({resp.status_code}): {resp.text}")
