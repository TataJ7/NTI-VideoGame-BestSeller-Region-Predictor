import streamlit as st
import pandas as pd
import joblib

# Load files
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("🎮 Video Game Region Predictor")

col1, col2 = st.columns(2)

with col1:
    st.metric("By Team 4", "High confidence")

with col2:
    st.metric("Accuracy", "78.0%")

year = st.number_input("Release Year", 1980, 2025, 2015)

platform = st.selectbox(
    "Platform",
    ["Switch","Wii","DS","3DS","PS4","PS3","PS2","PC","X360","XOne"]
)

genre = st.selectbox(
    "Genre",
    [
        "Adventure","Action","Sports","Shooter","Role-Playing",
        "Racing","Platform","Misc",
        "Simulation","Strategy","Puzzle","Fighting"
    ]
)

publisher = st.selectbox(
    "Publisher Group",
    [
        "Nintendo",
        "EA",
        "Ubisoft",
        "Activision",
        "Sony",
        "Other"
    ]
)

if st.button("Predict"):

    # Create empty dataframe
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Numerical feature
    input_df["Year"] = year

    # Dummy variables
    if f"Platform_{platform}" in input_df.columns:
        input_df[f"Platform_{platform}"] = 1

    if f"Genre_{genre}" in input_df.columns:
        input_df[f"Genre_{genre}"] = 1

    if f"Publisher_grouped_{publisher}" in input_df.columns:
        input_df[f"Publisher_grouped_{publisher}"] = 1

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    region = label_encoder.inverse_transform(prediction)[0]

    st.success(f"🌍 Predicted Region: {region}")