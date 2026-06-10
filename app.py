import streamlit as st
import pickle
import numpy as np

# Load saved model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("🎓 Student Pass/Fail Predictor")
st.write("Fill in the student details below to predict outcome.")

studytime = st.slider("Weekly Study Time (1=low, 4=high)", 1, 4, 2)
failures  = st.slider("Past Class Failures", 0, 3, 0)
absences  = st.slider("School Absences", 0, 75, 5)
Medu      = st.slider("Mother's Education (0-4)", 0, 4, 2)
Fedu      = st.slider("Father's Education (0-4)", 0, 4, 2)
famrel    = st.slider("Family Relationship Quality (1-5)", 1, 5, 3)
freetime  = st.slider("Free Time After School (1-5)", 1, 5, 3)
goout     = st.slider("Going Out with Friends (1-5)", 1, 5, 2)
Dalc      = st.slider("Workday Alcohol Consumption (1-5)", 1, 5, 1)
Walc      = st.slider("Weekend Alcohol Consumption (1-5)", 1, 5, 2)
health    = st.slider("Current Health Status (1-5)", 1, 5, 3)

if st.button("Predict"):
    data = np.array([[studytime, failures, absences,
                      Medu, Fedu, famrel, freetime,
                      goout, Dalc, Walc, health]])
    result = model.predict(data)[0]
    prob   = model.predict_proba(data)[0][1]
    if result == 1:
        st.success(f"✅ Likely to PASS — Confidence: {prob:.0%}")
    else:
        st.error(f"❌ At Risk of FAILING — Confidence: {1-prob:.0%}")