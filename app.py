import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model and feature columns
@st.cache_resource
def load_artifacts():
    model = joblib.load('ev_model.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, model_columns

model, model_columns = load_artifacts()

st.title("EV Charging Station Profitability Predictor")
st.write("Provide the station metrics below to check if the charging station is predicted to be profitable.")

# Input fields categorized for a clean layout
st.subheader("Station & Location Parameters")
latitude = st.number_input("Latitude", value=30.2672)
longitude = st.number_input("Longitude", value=-97.7431)
power_output_kw = st.number_input("Power Output (kW)", value=150.0)

col1, col2, col3 = st.columns(3)
with col1:
    ports_total = st.number_input("Total Ports", value=6, min_value=1)
with col2:
    ports_available = st.number_input("Ports Available", value=2, min_value=0)
with col3:
    ports_occupied = st.number_input("Ports Occupied", value=3, min_value=0)

utilization_rate = st.slider("Utilization Rate", 0.0, 1.0, 0.5)
avg_session_duration_mins = st.number_input("Avg Session Duration (mins)", value=45)
current_price = st.number_input("Current Price ($/kWh)", value=0.30)

st.subheader("Environmental & Traffic Factors")
temperature_f = st.number_input("Temperature (°F)", value=75.0)
precipitation_mm = st.number_input("Precipitation (mm)", value=0.0)
gas_price_per_gallon = st.number_input("Gas Price per Gallon ($)", value=3.50)
traffic_congestion_index = st.number_input("Traffic Congestion Index", value=50)

st.subheader("Categorical Details")
city = st.selectbox("City", ["Austin", "Sacramento", "San Francisco", "Los Angeles", "Houston", "San Antonio", "New York", "Las Vegas"])
state = st.selectbox("State", ["TX", "CA", "NY", "NV"])
location_type = st.selectbox("Location Type", ["Retail", "Highway", "Urban", "Workplace"])
charger_type = st.selectbox("Charger Type", ["DC Fast", "Level 2"])
station_status = st.selectbox("Station Status", ["Active", "Maintenance"])
weather_condition = st.selectbox("Weather Condition", ["Clear", "Rain", "Snow", "Cloudy"])
pricing_type = st.selectbox("Pricing Type", ["Flat", "Dynamic"])
local_event = st.selectbox("Local Event", ["None", "Sports", "Festival"])

# Calculate derived features used during training
estimated_daily_energy_kwh = utilization_rate * ports_total * (avg_session_duration_mins / 60.0) * power_output_kw
revenue_est = estimated_daily_energy_kwh * current_price
energy_cost = estimated_daily_energy_kwh * 0.13

if st.button("Predict Profitability", type="primary"):
    # Construct input dataframe
    input_data = {
        'latitude': latitude,
        'longitude': longitude,
        'power_output_kw': power_output_kw,
        'ports_total': ports_total,
        'ports_available': ports_available,
        'ports_occupied': ports_occupied,
        'utilization_rate': utilization_rate,
        'estimated_daily_energy_kwh': estimated_daily_energy_kwh,
        'avg_session_duration_mins': avg_session_duration_mins,
        'current_price': current_price,
        'temperature_f': temperature_f,
        'precipitation_mm': precipitation_mm,
        'gas_price_per_gallon': gas_price_per_gallon,
        'traffic_congestion_index': traffic_congestion_index,
        'revenue_est': revenue_est,
        'energy_cost': energy_cost,
        'city': city,
        'state': state,
        'location_type': location_type,
        'charger_type': charger_type,
        'station_status': station_status,
        'weather_condition': weather_condition,
        'pricing_type': pricing_type,
        'local_event': local_event
    }
    
    df_input = pd.DataFrame([input_data])
    
    # Apply get_dummies matching training categorical columns
    categorical_features = ['city', 'state', 'location_type', 'charger_type', 'station_status', 'weather_condition', 'pricing_type', 'local_event']
    df_input = pd.get_dummies(df_input, columns=categorical_features, dummy_na=True)
    
    # Align columns to match the trained model structure
    df_input = df_input.reindex(columns=model_columns, fill_value=0)
    
    # Run prediction
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]
    
    # Display results
    if prediction == 1:
        st.success(f"This EV Charging Station is predicted to be **Profitable**! (Confidence: {probability:.2%})")
    else:
        st.error(f"This EV Charging Station is predicted to be **Not Profitable**. (Confidence: {1-probability:.2%})")