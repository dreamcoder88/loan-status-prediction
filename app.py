import streamlit as st
import pickle
import numpy as np

try:
    with open("model_logistic.pkl", "rb") as f:
        model_logistic = pickle.load(f)
    with open("model_knn.pkl", "rb") as f:
        model_knn = pickle.load(f)
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'model_logistic.pkl' and 'model_knn.pkl' are in the same directory as this app.")
    st.stop()

gender_mapping = {'female': 0, 'male': 1}
education_mapping = {'Associate': 0, 'Bachelor': 1, 'Doctorate': 2, 'High School': 3, 'Master': 4}
home_ownership_mapping = {'MORTGAGE': 0, 'OTHER': 1, 'OWN': 2, 'RENT': 3}
loan_intent_mapping = {'DEBTCONSOLIDATION': 0, 'EDUCATION': 1, 'HOMEIMPROVEMENT': 2, 'MEDICAL': 3, 'PERSONAL': 4, 'VENTURE': 5}
defaults_mapping = {'No': 0, 'Yes': 1}

st.title("Loan Status Prediction")
st.subheader("Using Logistic Regression and KNN Models")
st.write("Please enter the loan applicant's information below to predict the loan status.")

person_age = st.number_input("Person Age", min_value=18, max_value=150, value=30)
person_gender = st.selectbox("Person Gender", options=['female', 'male'])
person_education = st.selectbox("Person Education", options=['Associate', 'Bachelor', 'Doctorate', 'High School', 'Master'])
person_income = st.number_input("Person Income", min_value=0.0, value=50000.0)
person_emp_exp = st.number_input("Person Employment Experience (years)", min_value=0, value=5)
person_home_ownership = st.selectbox("Person Home Ownership", options=['MORTGAGE', 'OTHER', 'OWN', 'RENT'])
loan_amnt = st.number_input("Loan Amount", min_value=0.0, value=10000.0)
loan_intent = st.selectbox("Loan Intent", options=['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'PERSONAL', 'VENTURE'])
loan_int_rate = st.number_input("Loan Interest Rate (%)", min_value=0.0, value=10.0)
loan_percent_income = st.number_input("Loan Percent Income", min_value=0.0, max_value=1.0, value=0.2)
cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, value=5)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
previous_loan_defaults_on_file = st.selectbox("Previous Loan Defaults on File", options=['No', 'Yes'])

if st.button("Predict"):
    person_gender_encoded = gender_mapping[person_gender]
    person_education_encoded = education_mapping[person_education]
    person_home_ownership_encoded = home_ownership_mapping[person_home_ownership]
    loan_intent_encoded = loan_intent_mapping[loan_intent]
    previous_loan_defaults_on_file_encoded = defaults_mapping[previous_loan_defaults_on_file]

    features = [
        person_age,
        person_gender_encoded,
        person_education_encoded,
        person_income,
        person_emp_exp,
        person_home_ownership_encoded,
        loan_amnt,
        loan_intent_encoded,
        loan_int_rate,
        loan_percent_income,
        cb_person_cred_hist_length,
        credit_score,
        previous_loan_defaults_on_file_encoded
    ]
    
    features_array = np.array(features).reshape(1, -1)
    
    pred_logistic = model_logistic.predict(features_array)[0]
    prob_logistic = model_logistic.predict_proba(features_array)[0][1]  # Probability of class 1
    pred_knn = model_knn.predict(features_array)[0]
    prob_knn = model_knn.predict_proba(features_array)[0][1]  # Probability of class 1
    
    avg_prob = (prob_logistic + prob_knn) / 2
    pred_avg = 1 if avg_prob >= 0.5 else 0
    
    st.subheader("Predictions")
    st.write(f"**Logistic Regression Prediction**: {'Approved' if pred_logistic == 1 else 'Not Approved'} (Probability: {prob_logistic:.2f})")
    st.write(f"**KNN Prediction**: {'Approved' if pred_knn == 1 else 'Not Approved'} (Probability: {prob_knn:.2f})")
    st.write(f"**Combined Prediction**: {'Approved' if pred_avg == 1 else 'Not Approved'} (Average Probability: {avg_prob:.2f})")