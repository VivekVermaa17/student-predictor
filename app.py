import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="EduPredict", page_icon="🎓", layout="centered")

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("🎓 EduPredict — Will This Student Pass?")
st.markdown("Adjust the sliders below based on a student's profile to predict their exam outcome.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    studytime = st.slider("📚 Weekly Study Time (1=low, 4=high)", 1, 4, 2)
    failures  = st.slider("❌ Past Class Failures", 0, 3, 0)
    absences  = st.slider("🏫 School Absences", 0, 75, 5)
    Medu      = st.slider("👩 Mother's Education (0-4)", 0, 4, 2)
    Fedu      = st.slider("👨 Father's Education (0-4)", 0, 4, 2)
    internet  = st.selectbox("🌐 Internet Access at Home", ["Yes", "No"])

with col2:
    famrel    = st.slider("🏠 Family Relationship Quality (1-5)", 1, 5, 3)
    freetime  = st.slider("⏰ Free Time After School (1-5)", 1, 5, 3)
    goout     = st.slider("🎉 Going Out with Friends (1-5)", 1, 5, 2)
    Dalc      = st.slider("🍺 Workday Alcohol (0-5)", 0, 5, 1)
    Walc      = st.slider("🍻 Weekend Alcohol (0-5)", 0, 5, 2)
    health    = st.slider("💪 Health Status (1-5)", 1, 5, 3)

st.divider()

internet_val = 1 if internet == "Yes" else 0

if st.button("🔮 Predict Outcome", use_container_width=True):
    data = np.array([[studytime, failures, absences,
                      Medu, Fedu, famrel, freetime,
                      goout, Dalc, Walc, health]])
    result = model.predict(data)[0]
    prob   = model.predict_proba(data)[0][1]
    st.divider()
    if result == 1:
        st.success(f"✅ Likely to PASS — Confidence: {prob:.0%}")
        st.balloons()
    else:
        st.error(f"❌ At Risk of FAILING — Confidence: {1-prob:.0%}")
    st.markdown("### 📊 Prediction Breakdown")
    st.progress(int(prob * 100))
    st.caption(f"Model confidence: {prob:.0%} chance of passing")
