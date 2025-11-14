import streamlit as st
import pandas as pd
import numpy as np
import joblib

try:
    package = joblib.load('galaxy_model_package.joblib')
    model = package['model']
    imputer = package['imputer']
    scaler = package['scaler']
    columns = package['columns']
except FileNotFoundError:
    st.error("Model package file not found. Make sure 'galaxy_model_package.joblib' is in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model package: {e}")
    st.stop()

st.set_page_config(page_title="Galaxy Morphology Classifier (High Accuracy)", layout="wide")
st.title("Galaxy Morphology Classifier 🌌 (High-Accuracy Model)")
st.write("This app predicts whether a galaxy is **Elliptical** or **Spiral** using a tuned Random Forest model. Adjust the sliders for the **most important features** to see the prediction.")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Input Features")
    st.markdown("Adjust the vote fractions for these key features. All other features will be set to their median value.")
    
    t01_smooth = st.slider(
        't01_smooth_or_features_a01_smooth_debiased (Vote for "Smooth")',
        min_value=0.0, max_value=1.0, value=0.5, step=0.01
    )
    
    t01_features = st.slider(
        't01_smooth_or_features_a02_features_or_disk_debiased (Vote for "Features or Disk")',
        min_value=0.0, max_value=1.0, value=0.5, step=0.01
    )
    
    t03_bar = st.slider(
        't03_bar_a06_bar_debiased (Vote for "Has a Bar")',
        min_value=0.0, max_value=1.0, value=0.2, step=0.01
    )
    
    t04_spiral = st.slider(
        't04_spiral_a08_spiral_debiased (Vote for "Has Spiral Arms")',
        min_value=0.0, max_value=1.0, value=0.3, step=0.01
    )
    
    t05_dominant_bulge = st.slider(
        't05_bulge_prominence_a13_dominant_debiased (Vote for "Dominant Bulge")',
        min_value=0.0, max_value=1.0, value=0.2, step=0.01
    )
    
    t06_odd = st.slider(
        't06_odd_a14_yes_debiased (Vote for "Is it an odd shape?")',
        min_value=0.0, max_value=1.0, value=0.1, step=0.01
    )

if st.button("Classify Galaxy", type="primary"):
    median_values = imputer.statistics_
    galaxy_data = dict(zip(columns, median_values))
    
    galaxy_data['t01_smooth_or_features_a01_smooth_debiased'] = t01_smooth
    galaxy_data['t01_smooth_or_features_a02_features_or_disk_debiased'] = t01_features
    galaxy_data['t03_bar_a06_bar_debiased'] = t03_bar
    galaxy_data['t04_spiral_a08_spiral_debiased'] = t04_spiral
    galaxy_data['t05_bulge_prominence_a13_dominant_debiased'] = t05_dominant_bulge
    galaxy_data['t06_odd_a14_yes_debiased'] = t06_odd

    input_df = pd.DataFrame([galaxy_data], columns=columns)
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)
    
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)

    with col2:
        st.header("Prediction Result")
        
        prob = prediction_proba[0][prediction[0]]
        
        if prediction[0] == 0:
            st.success("Predicted: **Elliptical**")
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/thumb/0/00/A_nearby_elliptical_galaxy_M60.jpg/640px-A_nearby_elliptical_galaxy_M60.jpg",
                caption="Example of an Elliptical Galaxy"
            )
        else:
            st.info("Predicted: **Spiral**")
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c5/M101_hires_STScI-PRC2006-10a.jpg/640px-M101_hires_STScI-PRC2006-10a.jpg",
                caption="Example of a Spiral Galaxy"
            )
            
        st.write(f"Confidence: **{prob*100:.2f}%**")
        st.subheader("Raw Prediction Data:")
        st.write(f"Class: {prediction[0]}")
        st.write(f"Probabilities (0=Elliptical, 1=Spiral): {prediction_proba[0]}")
