import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance Predictor")
st.title("🎓 Student Performance Predictor")
st.caption("Predict whether a student will PASS or FAIL based on performance and background.")

# Load model
model = joblib.load("student_model.pkl")

st.subheader("Enter Student Features")
col1, col2 = st.columns(2)

with col1:
    math = st.slider("Math Score", 0, 100, 70)
    reading = st.slider("Reading Score", 0, 100, 70)
with col2:
    parental_edu = st.selectbox("Parental Education Level", ["none","high school","bachelor","master"])
    lunch = st.selectbox("Lunch Type", ["standard","free/reduced"])
    testprep = st.selectbox("Test Preparation Course", ["yes","no"])

def preprocess(math, reading, parental_edu, lunch, testprep):
    edu_map = {"none":0,"high school":1,"bachelor":2,"master":3}
    lunch_map = {"free/reduced":0,"standard":1}
    test_map = {"no":0,"yes":1}
    # gender dummy 0, sesuai urutan fitur saat training
    return np.array([[0, edu_map[parental_edu], lunch_map[lunch], test_map[testprep], math, reading]])

if st.button("Predict"):
    x = preprocess(math, reading, parental_edu, lunch, testprep)
    prob_pass = model.predict_proba(x)[0][1]
    pred = "✅ PASS" if prob_pass >= 0.5 else "❌ FAIL"

    st.success(f"Prediction: **{pred}** | Probability(Pass): **{prob_pass:.2f}**")

    fig, ax = plt.subplots()
    ax.bar(["PASS","FAIL"], [prob_pass, 1-prob_pass], color=["green","red"])
    ax.set_ylim(0,1)
    ax.set_ylabel("Probability")
    st.pyplot(fig)
