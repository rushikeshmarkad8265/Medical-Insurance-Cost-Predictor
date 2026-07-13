import streamlit as st
import pandas as pd
from joblib import load
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "insurance_pipeline.pkl"

@st.cache_resource
def load_pipeline():
    return load(MODEL_PATH)

pipe = load_pipeline()

st.title("🏥 Medical Insurance Cost Predictor")

st.write(
    "Predict a customer's annual medical insurance cost using Machine Learning."
)

age = st.slider(
    label='Your Age',min_value=18,value=18,step=1
)
bmi = st.number_input(
    label='BMI',
    min_value=10.0,
    max_value=60.0,
    value=25.0,
    step=0.1
)
children = st.slider(
    label='How many children do you have ?',min_value=0,max_value=5,step=1
)
sex = st.selectbox(
    label='Sex',options=['Male','Female']
)
smoker = st.selectbox(
    label='Smoker ?',options=['Yes','No']
)
region = st.selectbox(
    label='Region',options=['southeast','southwest','northeast','northwest']
)

input_data = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "sex": [sex],
    "smoker": [smoker],
    "region": [region]
})

if st.button(label='Predict Insurance Cost'):

    st.write('User Input')
    st.dataframe(input_data)
    col1,col2 = st.columns(2)
    
    col1 = input_data.keys()
    col2 = input_data.values()

    prediction = pipe.predict(input_data)
    st.metric(
        label="Predicted Insurance Charge",
        value=f"₹ {prediction[0]:,.2f}"
    )