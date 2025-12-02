
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import matplotlib.pyplot as plt

MODEL_PATH = Path("model.pkl")
FEATURES_PATH = Path("features.json")
ANALYSIS_IMG1 = Path("churn_dist.png")
ANALYSIS_IMG2 = Path("feat_imp.png")

st.set_page_config(page_title="Churn Predictor", layout="wide")

@st.cache_data
def load_features():
    with open(FEATURES_PATH, "r") as f:
        return json.load(f)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def generate_default_input(ui_inputs, model_features):
    defaults = {
        "total_amount": lambda inp: inp["total_orders"] * inp["avg_order_value"],
        "avg_quantity": 1.0,
        "tenure_days": 365,
        "avg_rating": 4.0,
        "num_restaurants": 1,
        "most_common_payment": "Card",
        "city": "Unknown",
        "gender": "Other"
    }
    row = {}
    for feat in model_features:
        if feat in ui_inputs:
            row[feat] = ui_inputs[feat]
        elif feat in defaults:
            val = defaults[feat]
            row[feat] = val(ui_inputs) if callable(val) else val
        else:
            row[feat] = 0
    return row

def plot_churn_dist(save_to):
    plt.figure(figsize=(5,3))
    plt.bar(["Active (0)", "Inactive (1)"], [1500, 1500])
    plt.title("Churn distribution (demo)")
    plt.tight_layout()
    plt.savefig(save_to)
    plt.close()

def plot_feature_imp(save_to):
    plt.figure(figsize=(5,3))
    plt.bar(["total_orders", "recency_days", "orders_per_month"], [0.3, 0.2, 0.1])
    plt.title("Top feature importances (demo)")
    plt.tight_layout()
    plt.savefig(save_to)
    plt.close()

features = load_features()
ui_features = features["ui_features"]
model_features = features["model_features"]

model = load_model()

plot_churn_dist(ANALYSIS_IMG1)
plot_feature_imp(ANALYSIS_IMG2)

st.title("Churn Prediction App")

col1, col2 = st.columns([1,1.2])

with col1:
    st.header("Enter Customer Features")

    ui_values = {}
    for feat in ui_features:
        if feat == "total_orders":
            ui_values[feat] = st.number_input("Total Orders", min_value=0, value=5)
        elif feat == "orders_per_month":
            ui_values[feat] = st.number_input("Orders per Month", min_value=0.0, value=1.0, format="%.2f")
        elif feat == "recency_days":
            ui_values[feat] = st.number_input("Recency (days)", min_value=0, value=30)
        elif feat == "avg_order_value":
            ui_values[feat] = st.number_input("Avg Order Value", min_value=0.0, value=300.0, format="%.2f")

    if st.button("Predict Churn"):
        input_row = generate_default_input(ui_values, model_features)
        X_in = pd.DataFrame([input_row])
        proba = model.predict_proba(X_in)[:,1][0]
        st.metric("Churn Probability", f"{proba*100:.1f} %")
        st.json(input_row)

with col2:
    st.header("Analysis Images")
    st.image(str(ANALYSIS_IMG1), caption="Churn Distribution")
    st.image(str(ANALYSIS_IMG2), caption="Feature Importances")

st.caption("Demo Streamlit App using XGBoost Model")
