import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "adaboost_bundle.pkl"


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as file:
        bundle = pickle.load(file)
    return bundle["model"], bundle["feature_columns"]


model, feature_columns = load_artifact()

st.set_page_config(page_title="Medical Insurance Predictor", page_icon="💰", layout="centered")
st.title("Medical Insurance Charge Predictor")
st.write("Enter the patient details below to estimate the insurance charge.")

with st.form("prediction_form"):
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", ["female", "male"])
    bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0, step=0.1)
    children = st.number_input("Children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])
    submitted = st.form_submit_button("Predict Charges")

if submitted:
    input_data = pd.DataFrame(
        [{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
        }]
    )
    input_encoded = pd.get_dummies(input_data, drop_first=True)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)
    prediction = model.predict(input_encoded)[0]
    st.success(f"Predicted insurance charge: ${prediction:,.2f}")
    st.caption("The model was trained on the medical_insurance.csv dataset.")