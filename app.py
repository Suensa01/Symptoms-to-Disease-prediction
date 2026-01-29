import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import os

stage1_model = tf.keras.models.load_model("model/stage1_symptom_model.keras", compile=False)
stage2_model = tf.keras.models.load_model("model/stage2_patient_details_model.keras", compile=False)

with open("model/symptoms_list.txt") as f:
    symptom_list = f.read().splitlines()

with open("model/disease_labels.txt") as f:
    stage1_labels = f.read().splitlines()

with open("model/stage2_labels.txt") as f:
    stage2_labels = f.read().splitlines()

st.set_page_config(page_title="Disease Prediction System", layout="centered")
st.title(" Disease Prediction System ")
st.markdown("Predict your most likely disease based on symptoms and vital signs.")

st.subheader("1️⃣ Select Your Symptoms")
selected_symptoms = st.multiselect(
    "Select all symptoms you are experiencing:",
    options=symptom_list
)

st.subheader("2️⃣ Enter Your Details")
age = st.number_input("Age", min_value=1, max_value=120, value=30)
gender = st.selectbox("Gender", ["Male", "Female"])
hr = st.number_input("Heart Rate (bpm)", value=80)
temp = st.number_input("Body Temperature (°C)", value=37.0)
bp = st.number_input("Blood Pressure (mmHg)", value=120)
o2 = st.number_input("Oxygen Saturation (%)", value=98)

if st.button("🔍 Predictgit add .gitignore"):

    if not selected_symptoms:
        st.warning("⚠️ Please select at least one symptom to continue.")
    else:
        st.subheader("🔬 Stage 1: Prediction from Symptoms")

        input_vector = np.zeros(len(symptom_list))
        for symptom in selected_symptoms:
            if symptom in symptom_list:
                input_vector[symptom_list.index(symptom)] = 1

        stage1_probs = stage1_model.predict(np.array([input_vector]))[0]
        top_indices = stage1_probs.argsort()[-3:][::-1]
        stage1_predictions = [(stage1_labels[i], round(stage1_probs[i]*100, 2)) for i in top_indices]

        for disease, confidence in stage1_predictions:
            st.write(f"➡️ **{disease}**: {confidence}%")

        top_stage1_disease, top_stage1_confidence = stage1_predictions[0]

    st.subheader("🧠 Stage 2: Refinement Using Patient Details")

    stage2_input = np.array([
        age,
        1 if gender == "Male" else 0,
        hr,
        temp,
        bp,
        o2
    ]).reshape(1, -1)

    stage2_probs = stage2_model.predict(stage2_input)[0]
    stage2_pred_index = np.argmax(stage2_probs)
    final_prediction = stage2_labels[stage2_pred_index]
    final_confidence = round(stage2_probs[stage2_pred_index] * 100, 2)

    if (top_stage1_confidence > 70) and (final_prediction.lower() == "healthy"):
        final_prediction = top_stage1_disease
        final_confidence = top_stage1_confidence
        st.info("🤝 Stage 1 had high confidence in your symptoms, so its prediction was prioritized.")

    st.success(f"✅ Final Predicted Disease: **{final_prediction}** ({final_confidence}%)")
