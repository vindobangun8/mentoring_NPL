import streamlit as st
import requests

st.header("NPL Prediction")

with st.form(key = "nlp_form"):
    age = st.number_input(label = "Age", min_value = 18, max_value = 100, help = f"Value range from 18 to 100")
    income = st.number_input(label = "Income", min_value = 0, help = f"Value must be greater than or equal to 0")
    person_home_ownership = st.selectbox(label = "Person Home Ownership", options = ["RENT", "OWN", "MORTGAGE", "OTHER"])
    person_emp_length = st.number_input(label = "Person Employment Length", min_value = 0, max_value = 50, help = f"Value range from 0 to 50")
    loan_intent = st.selectbox(label = "Loan Intent", options = ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    loan_grade = st.selectbox(label =   "Loan Grade", options = ["A", "B", "C", "D", "E", "F", "G"])
    loan_amnt = st.number_input(label = "Loan Amount", min_value = 0, help = f"Value must be greater than or equal to 0")
    loan_int_rate = st.number_input(label = "Loan Interest Rate", min_value = 0.0, max_value = 100.0, help = f"Value range from 0.0 to 100.0")
    loan_percent_income = st.number_input(label = "Loan Percent Income", min_value = 0.0, max_value = 100.0, help = f"Value range from 0.0 to 100.0")
    cb_person_default_on_file = st.selectbox(label = "CB Person Default On File", options = ["Y", "N"])
    cb_person_cred_hist_length = st.number_input(label = "Credit History Length", min_value = 0, max_value = 100, help = f"Value range from 0 to 100") 

    submit_button = st.form_submit_button(label = "Predict")

    if submit_button:
        input_data = {
        "person_age": age,
        "person_income": income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
        "cb_person_default_on_file": cb_person_default_on_file
    }
        with st.spinner("Predicting..."):
            response = requests.post("http://localhost:8080/predict", json = input_data)
            result = response.json()

        if response.status_code == 200:
            if result["result"] == 1:
                prediction = f"High Risk of Non-Performing Loan"
                st.error(f"Predicted NPL: {prediction}")
            else:  
                prediction = f"Low Risk of Non-Performing Loan"
                st.success(f"Predicted NPL: {prediction}")

        else:
            st.error("Error occurred while making prediction.")
    


