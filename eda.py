"""
eda.py

Step through the data the same way you would in a notebook: shape,
dtypes, missing values, class balance, then a handful of plots.

Run:
    python eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/aps_failure_training_set.csv")

print("=" * 50)
print("SHAPE & DTYPES")
print("=" * 50)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.dtypes.value_counts())

# At this point everything except 'class' is still 'object' dtype because
# of the "na" strings - that's expected, we fix it in cleaning.py

print("\n" + "=" * 50)
print("CLASS DISTRIBUTION")
print("=" * 50)
print(df["class"].value_counts())
print(df["class"].value_counts(normalize=True))

# Count plot + pie chart
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.countplot(x="class", data=df, ax=axes[0])
axes[0].set_title("APS vs Non-APS Failure Count")

df["class"].value_counts().plot(
    kind="pie", autopct="%1.1f%%", ax=axes[1], colors=["lightblue", "salmon"]
)
axes[1].set_title("Class Proportion")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig("data/class_distribution.png", dpi=120)
print("\nSaved class_distribution.png")

print("\n" + "=" * 50)
print("MISSING VALUES (treating 'na' string as missing)")
print("=" * 50)
# replace "na" with actual NaN just for this check, doesn't touch the saved file
temp = df.replace("na", np.nan)
missing_pct = temp.isna().mean().sort_values(ascending=False) * 100
print(missing_pct.head(10))
print(f"\nColumns with >70% missing: {(missing_pct > 70).sum()}")

# Missing value bar chart - top 15 worst columns
plt.figure(figsize=(10, 5))
missing_pct.head(15).plot(kind="bar", color="darkorange")
plt.ylabel("% missing")
plt.title("Top 15 Columns by Missing %")
plt.tight_layout()
plt.savefig("data/missing_values_bar.png", dpi=120)
print("Saved missing_values_bar.png")

# Heatmap of missingness (sampled rows so it's readable)
plt.figure(figsize=(12, 6))
sns.heatmap(temp.iloc[:200, 1:21].isna(), cbar=False, cmap="viridis")
plt.title("Missing Value Heatmap (first 200 rows, first 20 features)")
plt.tight_layout()
plt.savefig("data/missing_heatmap.png", dpi=120)
print("Saved missing_heatmap.png")

print("\n" + "=" * 50)
print("FEATURE DISTRIBUTIONS (numeric columns, sample)")
print("=" * 50)
numeric_cols = [c for c in df.columns if c != "class"]
sample_cols = numeric_cols[:4]

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for i, col in enumerate(sample_cols):
    values = pd.to_numeric(temp[col], errors="coerce").dropna()

    sns.histplot(values, kde=True, ax=axes[0, i], color="steelblue")
    axes[0, i].set_title(f"{col} - distribution")

    sns.boxplot(x=values, ax=axes[1, i], color="lightcoral")
    axes[1, i].set_title(f"{col} - boxplot")

plt.tight_layout()
plt.savefig("data/feature_distributions.png", dpi=120)
print("Saved feature_distributions.png")
print("\nNote: most sensor features here are right-skewed with outliers")
print("- that's normal for this kind of data and is exactly why we use")
print("median imputation later instead of mean.")

print("\n" + "=" * 50)
print("CORRELATION MATRIX (sample of 15 features)")
print("=" * 50)
numeric_df = temp[numeric_cols].apply(pd.to_numeric, errors="coerce")
corr = numeric_df.iloc[:, :15].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Matrix (first 15 features)")
plt.tight_layout()
plt.savefig("data/correlation_matrix.png", dpi=120)
print("Saved correlation_matrix.png")

# Flag highly correlated pairs (just informational at this stage)
high_corr_pairs = []
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.85:
            high_corr_pairs.append((corr.columns[i], corr.columns[j], round(corr.iloc[i, j], 2)))

print(f"\nHighly correlated pairs (|corr| > 0.85) among sampled columns: {len(high_corr_pairs)}")
for pair in high_corr_pairs[:10]:
    print(f"  {pair}")
