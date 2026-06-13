"""
generate_sample_data.py

The real Scania "APS Failure at Scania Trucks" dataset wasn't available
in this environment, so this script generates a small synthetic dataset
that mimics its structure closely enough to run the whole pipeline:

  - ~6000 rows (smaller than the real 60k, just to keep things fast)
  - 50 numeric sensor columns named like the real dataset (aa_000, ag_001...)
  - a 'class' column with 'pos' (APS failure) / 'neg' (non-APS failure)
  - heavy class imbalance (like the real data: failures are rare)
  - some missing values stored as the literal string "na" (this is
    exactly how the real Scania dataset stores missing values)

If you have the real dataset, just drop it in as
data/aps_failure_training_set.csv and skip this script - everything
downstream reads from that filename.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

n_rows = 6000
n_features = 50
pos_ratio = 0.02  # ~2% positive class, similar imbalance to the real data

# fake feature names in the same style as the real dataset (letter codes + numbers)
feature_names = []
letters = ["aa", "ab", "ac", "ad", "ag", "ah", "al", "an", "ao", "ap"]
for i in range(n_features):
    letter = letters[i % len(letters)]
    feature_names.append(f"{letter}_{i:03d}")

# Generate the target first so we can shift feature means for positives
n_pos = int(n_rows * pos_ratio)
n_neg = n_rows - n_pos
y = np.array(["neg"] * n_neg + ["pos"] * n_pos)
np.random.shuffle(y)

data = {}
for col in feature_names:
    base = np.random.exponential(scale=1000, size=n_rows)  # sensor data is often right-skewed
    # nudge positive-class rows a bit higher for some features, so the model
    # actually has *something* to learn
    shift = np.random.choice([0, 300, 600])
    base = base + (y == "pos") * shift * np.random.rand(n_rows)
    data[col] = base

df = pd.DataFrame(data)
df.insert(0, "class", y)

# convert sensor columns to object dtype upfront so we can mix in "na" strings
for col in feature_names:
    df[col] = df[col].astype(object)

# Sprinkle missing values in as the literal string "na" (Scania-style),
# more missingness in a few columns to mimic real sensor dropout
for col in feature_names:
    missing_rate = np.random.choice([0.01, 0.05, 0.15, 0.8], p=[0.6, 0.2, 0.15, 0.05])
    mask = np.random.rand(n_rows) < missing_rate
    df.loc[mask, col] = "na"

# Round numeric-looking values to strings to mimic the raw CSV format
# (everything except 'class' will look like text until we clean it)
for col in feature_names:
    df[col] = df[col].apply(lambda v: v if v == "na" else f"{float(v):.2f}")

df.to_csv("data/aps_failure_training_set.csv", index=False)
print(f"Saved {len(df)} rows x {df.shape[1]} columns to data/aps_failure_training_set.csv")
print(df["class"].value_counts())
