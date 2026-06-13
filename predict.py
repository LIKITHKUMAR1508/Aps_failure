"""
predict.py

Takes a raw uploaded CSV (same format as the training data, including
possible "na" strings and extra columns) and runs it through the exact
same cleaning + scaling steps used during training, then returns
predictions with confidence scores.

Kept separate from app.py so it can be tested on its own:
    python predict.py data/aps_failure_training_set.csv
"""

import sys
import pandas as pd
import numpy as np
import joblib

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
medians = joblib.load("models/imputer.pkl")
final_feature_cols = joblib.load("models/final_feature_columns.pkl")


def prepare_input(df):
    """
    Mirrors cleaning.py + feature_engineering.py for new/incoming data:
      - "na" -> NaN
      - convert to numeric
      - fill missing with the medians saved from training
      - select + order columns to match what the model was trained on
    """
    df = df.copy()

    if "class" in df.columns:
        df = df.drop(columns=["class"])

    df = df.replace("na", np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")

    # Make sure every expected column exists - if the uploaded file is
    # missing a column entirely, fill it with that column's training median
    for col in final_feature_cols:
        if col not in df.columns:
            df[col] = medians.get(col, 0)

    df = df[final_feature_cols]

    # fill any remaining NaNs using the medians learned during training
    for col in final_feature_cols:
        if col in medians.index:
            df[col] = df[col].fillna(medians[col])
        else:
            df[col] = df[col].fillna(0)

    return df


def predict(df):
    X = prepare_input(df)
    X_scaled = scaler.transform(X)

    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)[:, 1]  # probability of "pos" (APS failure)

    results = pd.DataFrame({
        "prediction": np.where(predictions == 1, "APS Failure", "Non APS Failure"),
        "confidence": np.where(
            predictions == 1,
            probabilities,          # confidence in "pos"
            1 - probabilities       # confidence in "neg"
        )
    })
    return results


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/aps_failure_training_set.csv"
    df = pd.read_csv(path)

    # just predict on a handful of rows for a quick sanity check
    sample = df.head(10)
    results = predict(sample)

    for i, row in results.iterrows():
        print(f"Row {i}: {row['prediction']}  (confidence: {row['confidence']*100:.1f}%)")
