"""
cleaning.py

Phases 5 & 6 in one script:
  - Replace the literal "na" strings with proper NaN
  - Convert all sensor columns from object -> float
  - Drop columns that are missing more than 70% of their values
  - Median-impute whatever's left

Why median and not mean?
Sensor readings tend to have occasional extreme spikes (a sensor glitch,
a one-off reading). The mean gets dragged around by those outliers,
but the median doesn't really care - it just looks at what's "typical".
For data like this, median imputation is the safer default.

Run:
    python cleaning.py
"""

import pandas as pd
import numpy as np
import joblib

MISSING_THRESHOLD = 0.70  # drop columns missing more than this fraction


def load_and_clean(path="data/aps_failure_training_set.csv"):
    df = pd.read_csv(path)

    print(f"Loaded shape: {df.shape}")

    # the dataset's missing-value placeholder is the string "na" -
    # swap it for a real NaN so pandas/numpy treat it properly
    df = df.replace("na", np.nan)

    # everything except 'class' should be numeric
    feature_cols = [c for c in df.columns if c != "class"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    print("Converted feature columns to float.")
    return df, feature_cols


def drop_high_missing(df, feature_cols, threshold=MISSING_THRESHOLD):
    missing_pct = df[feature_cols].isna().mean()
    to_drop = missing_pct[missing_pct > threshold].index.tolist()

    print(f"\nColumns with >{threshold*100:.0f}% missing (will be dropped): {len(to_drop)}")
    for col in to_drop:
        print(f"  {col}: {missing_pct[col]*100:.1f}% missing")

    df = df.drop(columns=to_drop)
    remaining_features = [c for c in feature_cols if c not in to_drop]
    return df, remaining_features


def impute_median(df, feature_cols):
    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)

    # save the medians so the Streamlit app can apply the exact same
    # imputation to new uploaded data later
    joblib.dump(medians, "models/imputer.pkl")
    print("\nSaved median values to models/imputer.pkl")

    remaining_na = df[feature_cols].isna().sum().sum()
    print(f"Remaining NaNs after imputation: {remaining_na}")
    return df


if __name__ == "__main__":
    df, feature_cols = load_and_clean()
    df, feature_cols = drop_high_missing(df, feature_cols)
    df = impute_median(df, feature_cols)

    print(f"\nFinal shape: {df.shape}")
    df.to_csv("data/cleaned_data.csv", index=False)
    print("Saved data/cleaned_data.csv")

    # save the final feature column list too - the app needs to know
    # what order/columns the model expects
    joblib.dump(feature_cols, "models/feature_columns.pkl")
    print("Saved models/feature_columns.pkl")
