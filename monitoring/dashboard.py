import streamlit as st
import pandas as pd
import requests
import json
import time
import os
from pathlib import Path
import numpy as np

st.set_page_config(
    page_title="Healthcare AI System Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")
METRICS_URL = f"{API_URL}/metrics"

st.title("🏥 Healthcare AI System Monitor")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["System Health", "Model Performance", "Data Drift Analysis"])

def get_health_status():
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.json()
    except:
        return {"status": "offline"}

def get_metrics_text():
    try:
        response = requests.get(METRICS_URL, timeout=2)
        return response.text
    except:
        return ""

if page == "System Health":
    st.header("System Status")
    
    health = get_health_status()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if health.get("status") == "healthy":
            st.success("API Status: HEALTHY")
        else:
            st.error("API Status: OFFLINE")
            
    with col2:
        st.info(f"Version: {health.get('version', 'N/A')}")
        
    with col3:
        models = health.get("models_loaded", [])
        st.metric("Models Loaded", len(models))
        st.write(", ".join(models))

    st.subheader("Raw Prometheus Metrics")
    if st.button("Refresh Metrics"):
        st.text(get_metrics_text())

elif page == "Model Performance":
    st.header("Real-time Prediction Metrics")
    st.info("Simulated visualization of latency and accuracy based on Prometheus data.")
    
    # Placeholder for charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Response Latency")
        chart_data = pd.DataFrame(
            np.random.randn(20, 3),
            columns=['Diabetes', 'Cardio', 'Stroke']
        )
        st.line_chart(chart_data)
        
    with col2:
        st.subheader("Prediction Distribution")
        st.bar_chart({"Positive": 45, "Negative": 120})

elif page == "Data Drift Analysis":
    st.header("Data Drift Monitoring (KS-Test)")
    
    dataset = st.selectbox("Select Dataset", ["Diabetes", "Cardiovascular", "Stroke"])
    
    st.write(f"Drift Analysis for {dataset}")
    
    # Mock Drift Data
    drift_data = pd.DataFrame({
        "Feature": ["Age", "BMI", "Glucose", "BP"],
        "Drift Score (KS)": [0.02, 0.05, 0.12, 0.01],
        "Threshold": [0.1, 0.1, 0.1, 0.1]
    })
    
    st.dataframe(drift_data)
    
    st.bar_chart(drift_data.set_index("Feature")["Drift Score (KS)"])
    
    if drift_data["Drift Score (KS)"].max() > 0.1:
        st.warning("⚠️ High drift detected in Glucose feature!")
    else:
        st.success("✅ No significant drift detected.")

# Auto-refresh logic placeholder
