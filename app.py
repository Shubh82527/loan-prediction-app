import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Loan Predictor Pro", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.main-title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #00c6ff;
}
.card {
    background: #1c1f26;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
    margin-bottom: 20px;
    transition: 0.3s;
}
.card:hover {
    transform: scale(1.02);
}
.result-success {
    background: linear-gradient(135deg, #00b09b, #96c93d);
    padding: 20px;
    border-radius: 15px;
    color: white;
    font-size: 20px;
    text-align: center;
}
.result-fail {
    background: linear-gradient(135deg, #ff416c, #ff4b2b);
    padding: 20px;
    border-radius: 15px;
    color: white;
    font-size: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown('<p class="main-title">🏦 Loan Approval Predictor Pro</p>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_files():
    model = joblib.load("logistic_regression_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_files()

# ---------------- INPUT UI ----------------
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("👤 Personal Details")
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("💰 Financial Details")
    applicant_income = st.number_input("Applicant Income", 0, 100000, 5000)
    coapplicant_income = st.number_input("Coapplicant Income", 0, 50000, 0)
    loan_amount = st.number_input("Loan Amount", 0, 500, 120)
    loan_term = st.number_input("Loan Term", 0, 480, 360)
    credit_history = st.selectbox("Credit History", [1, 0])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- SMART SUGGESTIONS ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("💡 Smart Insights")

if credit_history == 0:
    st.warning("⚠️ Poor credit history → High rejection risk")

if applicant_income < 2000:
    st.warning("⚠️ Low income may reduce approval chances")

if loan_amount > 300:
    st.warning("⚠️ High loan amount compared to dataset")

if applicant_income > 0:
    ratio = loan_amount / applicant_income
    if ratio > 0.5:
        st.warning("⚠️ Loan too high compared to income")

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PREPROCESS ----------------
def preprocess():
    data = {}

    data["Dependents"] = 3 if dependents == "3+" else int(dependents)
    data["ApplicantIncome"] = applicant_income
    data["CoapplicantIncome"] = coapplicant_income
    data["LoanAmount"] = loan_amount
    data["Loan_Amount_Term"] = loan_term
    data["Credit_History"] = credit_history

    data["Gender_Female"] = 1 if gender == "Female" else 0
    data["Gender_Male"] = 1 if gender == "Male" else 0

    data["Married_No"] = 1 if married == "No" else 0
    data["Married_Yes"] = 1 if married == "Yes" else 0

    data["Education_Graduate"] = 1 if education == "Graduate" else 0
    data["Education_Not Graduate"] = 1 if education == "Not Graduate" else 0

    data["Self_Employed_No"] = 1 if self_employed == "No" else 0
    data["Self_Employed_Yes"] = 1 if self_employed == "Yes" else 0

    data["Property_Area_Rural"] = 1 if property_area == "Rural" else 0
    data["Property_Area_Semiurban"] = 1 if property_area == "Semiurban" else 0
    data["Property_Area_Urban"] = 1 if property_area == "Urban" else 0

    df = pd.DataFrame([data])
    df = df[scaler.feature_names_in_]
    df_scaled = scaler.transform(df)

    return df_scaled

# ---------------- GAUGE METER ----------------
def show_meter(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={'text': "Approval Probability (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "green"},
            'steps': [
                {'range': [0, 40], 'color': "#ff4b2b"},
                {'range': [40, 70], 'color': "#ffa500"},
                {'range': [70, 100], 'color': "#00c853"}
            ],
        }
    ))
    st.plotly_chart(fig, use_container_width=True)

# ---------------- PREDICTION ----------------
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🚀 Predict Loan Status"):
    input_data = preprocess()
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    # SHOW GRAPH
    show_meter(prob)

    # RESULT
    if prediction == 1:
        st.markdown(
            f'<div class="result-success">✅ Loan Approved<br>Confidence: {prob*100:.2f}%</div>',
            unsafe_allow_html=True
        )
        st.balloons()
    else:
        st.markdown(
            f'<div class="result-fail">❌ Loan Rejected<br>Confidence: {(1-prob)*100:.2f}%</div>',
            unsafe_allow_html=True
        )