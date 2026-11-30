import streamlit as st
import joblib
import pandas as pd

model = joblib.load("model.joblib")

st.title("Air Quality Prediction")
st.write("Enter the sensor readings to predict the air quality class (based on CO level).")

temp = st.number_input("Temperature (C)", 0.0, 60.0, 30.0)
hum = st.number_input("Humidity (%)", 0.0, 100.0, 65.0)
no2 = st.number_input("NO2 AQI", 0.0, 150.0, 0.4)
so2 = st.number_input("SO2 AQI", 200.0, 400.0, 263.0)

if st.button("Predict"):
    data = pd.DataFrame([[temp, hum, no2, so2]],
                        columns=["Temperature", "Humidity", "NO2_AQI", "SO2_AQI"])
    result = model.predict(data)[0]
    if result == "Good":
        st.success("Air quality: Good")
    elif result == "Moderate":
        st.warning("Air quality: Moderate")
    else:
        st.error("Air quality: Unhealthy")