import streamlit as st
import joblib
import numpy as np
import datetime as dt

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="Tirupati Footfall Predictor",
    page_icon="🛕",
    layout="centered"
)

# -----------------------
# Header
# -----------------------
st.markdown("""
# 🛕 Tirupati Temple Footfall Predictor
AI-based visitor prediction using Machine Learning  
""")

st.divider()

# -----------------------
# Load Model
# -----------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

try:
    model = load_model()
except:
    st.error("❌ model.pkl not found. Run train_model.py first.")
    st.stop()

# -----------------------
# Date Section
# -----------------------
st.subheader("📅 Visit Date")

visit_date = st.date_input(
    "Select date",
    value=dt.date.today()
)

month = visit_date.month
day = visit_date.day
dayofweek = visit_date.weekday()
is_weekend = 1 if dayofweek >= 5 else 0

# -----------------------
# Event Factors
# -----------------------
st.subheader("🎉 Special Conditions")

col1, col2 = st.columns(2)

with col1:
    is_festival = st.toggle("Festival Day", value=False)

with col2:
    special_event = st.toggle("Major Temple Event", value=False)

festival_flag = 1 if (is_festival or special_event) else 0

# -----------------------
# Weather Section
# -----------------------
st.subheader("🌤 Weather Conditions")

col1, col2 = st.columns(2)

with col1:
    temp = st.slider("Temperature (°C)", 20, 45, 30)

with col2:
    rain = st.slider("Rainfall (mm)", 0, 60, 5)

# -----------------------
# Historical Trend Inputs
# -----------------------
st.subheader("📊 Recent Footfall Trend")

col1, col2 = st.columns(2)

with col1:
    lag1 = st.number_input(
        "Yesterday Visitors",
        50000, 300000, 90000, step=1000
    )

    lag7 = st.number_input(
        "Last Week Same Day",
        50000, 300000, 100000, step=1000
    )

with col2:
    roll_mean = st.number_input(
        "7-Day Average",
        50000, 300000, 95000, step=1000
    )

    roll_std = st.number_input(
        "7-Day Variation",
        1000, 50000, 8000, step=500
    )

# -----------------------
# Prediction Button
# -----------------------
st.divider()

if st.button("🔮 Predict Footfall", use_container_width=True):

    features = np.array([[month, day, dayofweek,
                          is_weekend, festival_flag,
                          temp, rain,
                          lag1, lag7,
                          roll_mean, roll_std]])

    pred = model.predict(features)[0]

    st.success("Prediction Generated")

    st.metric(
        label="Expected Visitors",
        value=f"{int(pred):,}"
    )

    if pred > 150000:
        st.warning("⚠️ Very High Crowd Expected")
    elif pred > 100000:
        st.info("ℹ️ Moderate–High Crowd")
    else:
        st.success("✅ Normal Crowd Level")

# -----------------------
# Footer
# -----------------------
st.divider()
st.caption("ML Project — Tirupati Footfall Forecasting")
