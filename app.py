import streamlit as st
import pandas as pd
from src.components.predict_pipeline import PredictionPipeline


st.set_page_config(page_title="Respiratory Risk Predictor", layout="centered")

st.title("Respiratory Risk Prediction System")
st.write("Enter patient details below:")

st.write("Note: False- 0, True - 1")

st.subheader("Basic Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=40)

with col2:
    smoke = st.selectbox("Smoker?", [0,1])

st.subheader("Pulmonary Function")

col1, col2, col3 = st.columns(3)

with col1:
    fvc = st.number_input("FVC", value=3.0)

with col2:
    fev1 = st.number_input("FEV1", value=2.5)

with col3:
    pefr = st.selectbox("PEFR Abnormal?", [0,1])


st.subheader("Arterial Blood Gas")

col1, col2, col3, col4 = st.columns(4)

with col1:
    o2 = st.selectbox("O2 Abnormal?", [0,1])

with col2:
    abg_po2 = st.selectbox("ABG-P-O2 Abnormal?", [0,1])

with col3:
    abg_pco2 = st.selectbox("ABG-P-CO2 Abnormal?", [0,1])

with col4:
    abg_ph = st.selectbox("ABG-pH Abnormal?", [0,1])

st.subheader("Other Information")
col1, col2, col3 = st.columns(3)

with col1:
    scan = st.selectbox("Scan Type", ["MRI", "X-ray", "CT"])

with col2:
    asthama = st.selectbox("Asthama", [0,1])

with col3:
    other_diseases = st.selectbox("Other Diseases", [0,1])

if st.button("Predict Risk"):

    input_data = {
        "smoke": smoke,
        "FVC": fvc,
        "FEV1": fev1,
        "PEFR": pefr,
        "O2": o2,
        "ABG-P-O2": abg_po2,
        "ABG-P-CO2": abg_pco2,
        "ABG-pH Level": abg_ph,
        "Scan": scan,
        "Asthama": asthama,
        "Other diseaes": other_diseases,
        "Age": age
    }

    input_df = pd.DataFrame([input_data])
    input_df['FEV1_FVC'] = input_df['FEV1']/input_df['FVC'].replace(0, None)

    pipeline = PredictionPipeline()
    prediction, probability = pipeline.predict(input_df)

    risk_prob = probability[0]

    st.subheader("Prediction Result")

    # Probability bar
    st.progress(float(risk_prob))

    if risk_prob > 0.7:
        st.error("🔴 Severe Risk")
    elif risk_prob > 0.3:
        st.warning("🟠 Moderate Risk")
    else:
        st.success("🟢 Low Risk")