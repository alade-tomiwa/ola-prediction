import streamlit as st
import pandas as pd
import joblib
import numpy as np

#  Page Config 
st.set_page_config(page_title="Ola Bike Demand Predictor", layout="wide")

st.title("🚴‍♂️ Ola Bike Demand Prediction")
st.markdown("This app predicts bike demand using a **pre-trained Ridge Regression model**.")

# 1. Load Model & Utilities 
@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load('ola_model.joblib')
        scaler = joblib.load('ola_scaler.joblib')
        features = joblib.load('model_features.joblib')
        return model, scaler, features
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run 'train_model.py' first to generate 'ola_model.joblib'.")
        st.stop()

model, scaler, feature_names = load_model_artifacts()

#  2. Input Method Selection 
tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📂 Batch Prediction (CSV)", "ℹ️ CSV Requirements"])

#  TAB 1: Single Prediction 
with tab1:
    st.header("Predict for a Single Timepoint")
    
    with st.form("single_pred_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            date_val = st.date_input("Date")
            hour_val = st.slider("Hour (0-23)", 0, 23, 12)
            registered_val = st.number_input("Registered Users", min_value=0, value=100)
            
        with col2:
            season_val = st.selectbox("Season", [1, 2, 3, 4], format_func=lambda x: {1:'Spring', 2:'Summer', 3:'Fall', 4:'Winter'}[x])
            weather_val = st.selectbox("Weather", [1, 2, 3, 4], format_func=lambda x: {1: 'Clear', 2: 'Mist', 3: 'Light Rain', 4: 'Heavy Rain'}[x])
            
        with col3:
            temp_val = st.number_input("Temperature (°C)", value=25.0)
            humidity_val = st.number_input("Humidity (%)", value=50.0)
            windspeed_val = st.number_input("Windspeed", value=10.0)

        submit = st.form_submit_button("Predict Demand")
        
    if submit:
        # Preprocess Input on the fly
        day = date_val.day
        month = date_val.month
        weekday_raw = date_val.weekday()
        weekday = 0 if weekday_raw > 1 else 1 # Mon/Tue=1
        am = 0 if hour_val > 11 else 1
        
        
        input_data = {
            'season': season_val, 'weather': weather_val, 'temp': temp_val,
            'humidity': humidity_val, 'windspeed': windspeed_val,
            'registered': registered_val, 'day': day, 'month': month,
            'hour': hour_val, 'weekday': weekday, 'am': am
        }
        
        input_df = pd.DataFrame([input_data])
        
        # Ensure column order matches training
        try:
            input_df = input_df[feature_names]
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
            
            st.success(f"### Estimated Bike Demand: **{int(prediction)}**")
        except KeyError as e:
            st.error(f"Feature mismatch error: {e}")

# --- TAB 2: Batch Prediction ---
with tab2:
    st.header("Upload CSV for Batch Predictions")
    
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    
    if uploaded_file:
        try:
            df_upload = pd.read_csv(uploaded_file)
            
            # Validation
            required_cols_for_processing = ['datetime', 'season', 'weather', 'temp', 'humidity', 'windspeed', 'registered']
            missing_cols = [col for col in required_cols_for_processing if col not in df_upload.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {missing_cols}")
                st.info("Check the 'CSV Requirements' tab for the correct format.")
            else:
                # Process the uploaded CSV
                df_proc = df_upload.copy()
                df_proc['datetime'] = pd.to_datetime(df_proc['datetime'])
                df_proc['day'] = df_proc['datetime'].dt.day
                df_proc['month'] = df_proc['datetime'].dt.month
                df_proc['hour'] = df_proc['datetime'].dt.hour
                df_proc['weekday_raw'] = df_proc['datetime'].dt.weekday
                df_proc['weekday'] = df_proc['weekday_raw'].apply(lambda x: 0 if x > 1 else 1)
                df_proc['am'] = df_proc['hour'].apply(lambda x: 0 if x > 11 else 1)
                
                # Select features
                X_batch = df_proc[feature_names]
                
                # Predict
                X_batch_scaled = scaler.transform(X_batch)
                predictions = model.predict(X_batch_scaled)
                
                # Add predictions to original dataframe
                df_upload['Predicted_Demand'] = predictions.astype(int)
                
                st.write("### Prediction Results")
                st.dataframe(df_upload.head())
                
                # Download Button
                csv = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button("Download Predictions", csv, "ola_predictions.csv", "text/csv")
                
        except Exception as e:
            st.error(f"An error occurred during processing: {e}")


with tab3:
    st.header("📝 CSV File Requirements")
    st.write("To use the Batch Prediction feature, your CSV file must contain the following columns:")
    
    st.info("""
    | Column Name | Data Type | Description |
    |---|---|---|
    | **datetime** | String/Date | Format: YYYY-MM-DD HH:MM:SS |
    | **season** | Integer | 1: Spring, 2: Summer, 3: Fall, 4: Winter |
    | **weather** | Integer | 1: Clear, 2: Mist, 3: Light Rain, 4: Heavy Rain |
    | **temp** | Float | Temperature in Celsius |
    | **humidity** | Float | Relative Humidity (0-100) |
    | **windspeed** | Float | Windspeed value |
    | **registered**| Integer | Number of registered users (if known) |
    """)
    
    st.warning("**Note:** Do NOT include the 'count' or 'casual' columns, as those are what the model predicts.")