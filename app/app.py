import streamlit as st
import pickle
import numpy as np

# Load model
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("House Price Prediction 🏠")

st.write("This app predicts house prices based on area income, house age, rooms, bedrooms, and population.")

# Inputs
income = st.number_input("Avg Area Income", min_value=10000.0, max_value=200000.0)
age = st.number_input("House Age", min_value=0.0, max_value=20.0)
rooms = st.number_input("Number of Rooms", min_value=1.0, max_value=15.0)
bedrooms = st.number_input("Number of Bedrooms", min_value=1.0, max_value=10.0)
population = st.number_input("Population", min_value=1000.0, max_value=100000.0)

# Prediction button
if st.button("Predict"):
    #create features
    features = np.array([income, age, rooms, bedrooms, population]).reshape(1, -1)
    #predict features
    prediction = model.predict(features)
    #show result
    st.success(f"Predicted Price: ₹ {prediction[0]:,.2f}")
    #Graph
    import matplotlib.pyplot as plt

    values = [income, age, rooms, bedrooms, population]
    labels = ["Income", "Age", "Rooms", "Bedrooms", "Population"]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    st.pyplot(fig)

#Footer
st.markdown("---")
st.write("Made by Kanak 🚀")