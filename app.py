
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# Page configuration
st.set_page_config(page_title='Breast Cancer Classification', layout='wide')

@st.cache_resource
def load_artifacts():
    model = joblib.load('models/best_model.pkl')
    features = joblib.load('models/feature_columns.pkl')
    with open('models/metadata.json', 'r') as f:
        meta = json.load(f)
    return model, features, meta

def main():
    try:
        model, features, meta = load_artifacts()
    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "About Dataset", "About Model", "Prediction", "Developer"])

    if page == "Home":
        st.title("Breast Cancer Classification Project")
        st.image("https://www.bcrf.org/wp-content/uploads/2023/07/BCRF-Main-Image.jpg", use_container_width=True)
        st.write("Welcome to the Breast Cancer Classification Diagnostic tool. This application uses machine learning to predict whether a tumor is Benign or Malignant based on clinical measurements.")

    elif page == "About Dataset":
        st.title("About Dataset")
        st.write("The dataset contains features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass. They describe characteristics of the cell nuclei present in the image.")
        st.write(f"**Target Column:** {meta.get('Target Column', 'N/A')}")
        st.write("**Features:** 30 Numeric clinical measurements.")

    elif page == "About Model":
        st.title("About Model")
        st.write(f"**Model Type:** {meta.get('Best Model', 'N/A')}")
        st.write("**Performance Metrics:**")
        st.json(meta)

    elif page == "Prediction":
        st.title("Tumor Diagnostic Prediction")
        st.write("Enter the clinical measurements below:")
        
        input_data = {}
        cols = st.columns(2)
        for i, feat in enumerate(features):
            with cols[i % 2]:
                # Simple logic for widget type; dataset is entirely numeric in this case
                input_data[feat] = st.number_input(f"{feat}", value=0.0, format="%.4f")

        if st.button("Predict"):
            with st.spinner("Analyzing data..."):
                input_df = pd.DataFrame([input_data])
                prediction = model.predict(input_df)[0]
                
                if prediction == 1:
                    st.error("Prediction: Malignant")
                else:
                    st.success("Prediction: Benign")

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_df)[0]
                    st.write(f"Confidence: {max(proba)*100:.2f}%")

    elif page == "Developer":
        st.title("Developer Information")
        st.write("**Name:** Tanmay Gupta")
        st.write("**Project:** Breast Cancer Classification")
        st.write("**Status:** Portfolio Ready")

if __name__ == '__main__':
    main()
