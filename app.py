import streamlit as st
import numpy as np
import pickle

# Load Model and Scaler
model = pickle.load(open("ridge_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Bike Sharing Demand Prediction")

st.title("🚲 Bike Sharing Demand Prediction")
st.write("Predict the number of bike rentals using Ridge Regression.")

st.header("Enter Input Features")

season = st.selectbox("Season", [1, 2, 3, 4])

yr = st.selectbox(
    "Year",
    [0, 1],
    format_func=lambda x: "2011" if x == 0 else "2012"
)

mnth = st.slider("Month", 1, 12, 1)

holiday = st.selectbox("Holiday", [0, 1])

weekday = st.slider("Weekday (0=Sunday, 6=Saturday)", 0, 6, 0)

workingday = st.selectbox("Working Day", [0, 1])

weathersit = st.selectbox(
    "Weather Situation",
    [1, 2, 3],
    format_func=lambda x: {
        1: "Clear",
        2: "Mist / Cloudy",
        3: "Light Snow / Rain"
    }[x]
)

temp = st.slider("Normalized Temperature", 0.0, 1.0, 0.5)

atemp = st.slider("Normalized Feeling Temperature", 0.0, 1.0, 0.5)

hum = st.slider("Humidity", 0.0, 1.0, 0.5)

windspeed = st.slider("Wind Speed", 0.0, 1.0, 0.2)

if st.button("Predict"):

    features = np.array([[
        season,
        yr,
        mnth,
        holiday,
        weekday,
        workingday,
        weathersit,
        temp,
        atemp,
        hum,
        windspeed
    ]])

    features = scaler.transform(features)

    prediction = model.predict(features)

    st.success(f"🚴 Predicted Bike Rentals: {int(prediction[0])}")