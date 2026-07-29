import streamlit as st
import pickle
import numpy as np

# Load Model and Scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction App")
st.write("Enter the patient's details to predict whether they have diabetes.")

# Input Fields
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)

glucose = st.number_input("Glucose", min_value=0.0, value=100.0)

blood_pressure = st.number_input("Blood Pressure", min_value=0.0, value=70.0)

skin_thickness = st.number_input("Skin Thickness", min_value=0.0, value=20.0)

insulin = st.number_input("Insulin", min_value=0.0, value=80.0)

bmi = st.number_input("BMI", min_value=0.0, value=25.0)

dpf = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    value=0.5,
    format="%.3f"
)

age = st.number_input("Age", min_value=1, max_value=120, value=25)

# Predict Button
if st.button("Predict"):

    data = np.array([[pregnancies,
                      glucose,
                      blood_pressure,
                      skin_thickness,
                      insulin,
                      bmi,
                      dpf,
                      age]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)

    if prediction[0] == 1:
        st.error("⚠️ The patient is likely Diabetic.")
    else:
        st.success("✅ The patient is likely Not Diabetic.")

    st.write("### Prediction Probability")

    st.write(f"Not Diabetic: {probability[0][0]*100:.2f}%")
    st.write(f"Diabetic: {probability[0][1]*100:.2f}%")