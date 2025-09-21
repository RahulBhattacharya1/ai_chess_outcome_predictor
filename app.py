import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("models/game_outcome_model.pkl")

st.title("Chess Game Outcome Predictor")

# User inputs
white_rating = st.number_input("White Rating", min_value=800, max_value=2800, value=1500)
black_rating = st.number_input("Black Rating", min_value=800, max_value=2800, value=1500)
turns = st.number_input("Estimated Turns", min_value=1, max_value=200, value=40)

if st.button("Predict Outcome"):
    input_data = np.array([[white_rating, black_rating, turns]])
    pred = model.predict(input_data)[0]
    outcome = {0:"White wins", 1:"Black wins", 2:"Draw"}
    st.success(f"Predicted Outcome: {outcome[pred]}")
