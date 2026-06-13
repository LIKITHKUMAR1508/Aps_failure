"""
app.py

Streamlit front-end: upload a CSV of sensor readings, get back a
prediction (APS Failure / Non APS Failure) and a confidence score for
each row.

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
from predict import predict

st.set_page_config(page_title="APS Failure Predictor", page_icon="🚛")

st.title("🚛 Scania Truck APS Failure Predictor")
st.write(
    "Upload a CSV of sensor readings and this tool will predict whether "
    "each truck's failure (if any) is related to the Air Pressure System "
    "(APS) or something else."
)

st.markdown(
    "**Expected format:** same columns as the training data "
    "(sensor columns like `aa_000`, `ag_001`, etc). Missing values can "
    "be left blank or marked as `na` - they'll be handled automatically. "
    "An optional `class` column is fine too, it'll just be ignored."
)

uploaded_file = st.file_uploader("Upload sensor CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Couldn't read that file: {e}")
        st.stop()

    st.write(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    st.dataframe(df.head())

    if st.button("Run Predictions"):
        with st.spinner("Cleaning data and running the model..."):
            results = predict(df)

        st.subheader("Results")

        # show a friendly summary first
        n_failures = (results["prediction"] == "APS Failure").sum()
        st.write(f"**{n_failures}** out of **{len(results)}** trucks flagged as APS failure.")

        # show each row with a simple readable format
        for i, row in results.iterrows():
            conf_pct = row["confidence"] * 100
            if row["prediction"] == "APS Failure":
                st.error(f"Row {i}: Prediction: **APS Failure** — Confidence: {conf_pct:.1f}%")
            else:
                st.success(f"Row {i}: Prediction: **Non APS Failure** — Confidence: {conf_pct:.1f}%")

        # also offer the full results as a downloadable table
        st.download_button(
            "Download results as CSV",
            results.to_csv(index=False),
            file_name="predictions.csv",
            mime="text/csv"
        )

st.markdown("---")
st.caption(
    "This demo was trained on a small synthetic dataset that mimics the "
    "real Scania APS Failure dataset's structure. Retrain on the real "
    "data (run the full pipeline scripts) for results that mean something "
    "in production."
)
