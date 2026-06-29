import pandas as pd
import numpy as np 
import streamlit as st
import pickle


# --- 1. Load Model and Data ---
# Load the saved pipeline
pipe = pickle.load(open('model.pkl', 'rb'))

# Load the dataframe to extract unique values for our dropdown menus
df = pd.read_csv('quick_car_cleaned.csv')

# --- 2. Build the App UI ---
st.title("🚗 Car Price Predictor")
st.write("Enter the details of the car to get an estimated price!")

# Extract unique lists for dropdowns
companies = df['company'].unique()
years = sorted(df['year'].unique(), reverse=True)
fuel_types = df['fuel_type'].unique()

# Create input fields for the user
col1, col2 = st.columns(2)

company = st.selectbox("Select the Company", companies)
    
    # Filter car models so it only shows cars from the selected company!
filtered_cars = df[df['company'] == company]['name'].unique()
car_name = st.selectbox("Select the Car Model", filtered_cars)


year = st.selectbox("Select Year of Purchase", years)
fuel_type = st.selectbox("Select Fuel Type", fuel_types)

kms_driven = st.number_input("Kilometers Driven", min_value=0, value=30000, step=1000)

# --- 3. Make Predictions ---
if st.button("Predict Price"):
    
    # Format the input exactly how your pipeline expects it
    input_df = pd.DataFrame(
        [[company, car_name, year, kms_driven, fuel_type]], 
        columns=['company', 'name', 'year', 'kms_driven', 'fuel_type']
    )
    
    # Run the prediction
    prediction = pipe.predict(input_df)
    
    # Display the result!
    st.success(f"Estimated Price: ₹ {np.round(prediction[0], 2):,}")