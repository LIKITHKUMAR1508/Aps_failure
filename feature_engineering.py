"""
feature_engineering.py

Phase 7: trims down the feature set before modeling.

  1. Drop near-constant (low variance) features - they're basically
     dead weight, the model can't learn anything useful from a column
     that's almost the same value everywhere.
  2. Drop one of each pair of highly correlated features - if two
     sensors are basically telling us the same thing, keeping both
     just adds noise and slows training down.
  3. (Optional) PCA - off by default. With ~45 features left after the
     steps above, PCA isn't really necessary for this dataset size, but
     the option is here and wired up in case you're working with the
     full 170-column version of the real dataset.

Run:
    python feature_engineering.py
"""

import pandas as pd
import joblib
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA

VARIANCE_THRESHOLD = 0.01   # drop features with variance below this
CORR_THRESHOLD = 0.95       # drop one feature from any pair correlated above this
USE_PCA = False             # flip to True if you want PCA applied
PCA_COMPONENTS = 50


def drop_low_variance(df, feature_cols, threshold=VARIANCE_THRESHOLD):
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(df[feature_cols])

    kept_mask = selector.get_support()
    dropped = [col for col, keep in zip(feature_cols, kept_mask) if not keep]
    kept = [col for col, keep in zip(feature_cols, kept_mask) if keep]

    print(f"Dropped {len(dropped)} low-variance features: {dropped}")
    return kept


def drop_correlated(df, feature_cols, threshold=CORR_THRESHOLD):
    corr_matrix = df[feature_cols].corr().abs()

    to_drop = set()
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            col_i, col_j = feature_cols[i], feature_cols[j]
            if col_j in to_drop:
                continue
            if corr_matrix.loc[col_i, col_j] > threshold:
                # keep col_i, drop col_j - arbitrary but consistent choice
                to_drop.add(col_j)

    kept = [c for c in feature_cols if c not in to_drop]
    print(f"Dropped {len(to_drop)} highly correlated features: {sorted(to_drop)}")
    return kept


if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_data.csv")
    feature_cols = [c for c in df.columns if c != "class"]

    print(f"Starting with {len(feature_cols)} features")

    feature_cols = drop_low_variance(df, feature_cols)
    feature_cols = drop_correlated(df, feature_cols)

    print(f"\nFeatures remaining: {len(feature_cols)}")

    final_df = df[["class"] + feature_cols]

    if USE_PCA:
        n_components = min(PCA_COMPONENTS, len(feature_cols))
        pca = PCA(n_components=n_components, random_state=42)
        transformed = pca.fit_transform(final_df[feature_cols])

        pca_cols = [f"pca_{i}" for i in range(n_components)]
        final_df = pd.DataFrame(transformed, columns=pca_cols)
        final_df.insert(0, "class", df["class"].values)

        joblib.dump(pca, "models/pca.pkl")
        print(f"Applied PCA: {len(feature_cols)} -> {n_components} components")
        feature_cols = pca_cols

    final_df.to_csv("data/engineered_data.csv", index=False)
    joblib.dump(feature_cols, "models/final_feature_columns.pkl")

    print(f"\nFinal dataset shape: {final_df.shape}")
    print("Saved data/engineered_data.csv")
    print("Saved models/final_feature_columns.pkl")
