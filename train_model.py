"""
train_model.py

This is the big one - Phases 8 through 14 all live here:

  - Train/test split (stratified, so the tiny positive class doesn't
    accidentally end up missing from one side)
  - SMOTE on the training set only (never touch the test set with SMOTE -
    that would leak synthetic copies of test patterns into training)
  - Scale features (StandardScaler - logistic regression especially
    cares about this)
  - Train Logistic Regression, Random Forest, XGBoost
  - Light RandomizedSearchCV tuning for RF and XGBoost
  - Evaluate all three with confusion matrix, precision, recall, F1, ROC-AUC
  - Pick the best model by F1 (since this is an imbalanced problem,
    accuracy alone would be misleading)
  - Pull out XGBoost's top 20 important sensors
  - Save model.pkl + scaler.pkl

A quick note on "why F1 to pick the winner":
For a rare-failure problem like this, a model that just predicts "neg"
every time would still score ~98% accuracy and be completely useless.
F1 balances precision and recall, which is a much more honest signal
for how good the model actually is at catching real APS failures.

Run:
    python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


RANDOM_STATE = 42


def load_data():
    df = pd.read_csv("data/engineered_data.csv")
    X = df.drop(columns=["class"])
    y = (df["class"] == "pos").astype(int)  # pos -> 1, neg -> 0
    return X, y


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n--- {name} ---")
    print("Confusion Matrix:")
    print(cm)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    print(f"ROC-AUC:   {auc:.3f}")

    return {
        "model": name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "fitted_model": model,
    }


def main():
    X, y = load_data()
    print(f"Dataset shape: {X.shape}, positive rate: {y.mean():.4f}")

    # --- Train/test split (80/20, stratified on the target) ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train class counts:\n{y_train.value_counts()}")

    # --- Scale (fit on train only, apply same scaler to test) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, "models/scaler.pkl")

    # --- SMOTE on training data only ---
    print("\nApplying SMOTE to balance the training set...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE: {pd.Series(y_train_bal).value_counts().to_dict()}")

    results = []

    # --- Model 1: Logistic Regression (baseline) ---
    print("\nTraining Logistic Regression (baseline)...")
    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_bal, y_train_bal)
    results.append(evaluate_model("Logistic Regression", log_reg, X_test_scaled, y_test))

    # --- Model 2: Random Forest with light tuning ---
    print("\nTuning Random Forest (RandomizedSearchCV)...")
    rf_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
    }
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        rf_params, n_iter=6, cv=3, scoring="f1",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_search.fit(X_train_bal, y_train_bal)
    print(f"Best RF params: {rf_search.best_params_}")
    rf_best = rf_search.best_estimator_
    results.append(evaluate_model("Random Forest", rf_best, X_test_scaled, y_test))

    # --- Model 3: XGBoost with light tuning ---
    print("\nTuning XGBoost (RandomizedSearchCV)...")
    xgb_params = {
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.7, 0.8, 1.0],
        "n_estimators": [100, 200, 300],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE
        ),
        xgb_params, n_iter=6, cv=3, scoring="f1",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_search.fit(X_train_bal, y_train_bal)
    print(f"Best XGBoost params: {xgb_search.best_params_}")
    xgb_best = xgb_search.best_estimator_
    results.append(evaluate_model("XGBoost", xgb_best, X_test_scaled, y_test))

    # --- Model comparison table ---
    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    comparison = pd.DataFrame([
        {"Model": r["model"], "Precision": round(r["precision"], 3),
         "Recall": round(r["recall"], 3), "F1": round(r["f1"], 3),
         "ROC-AUC": round(r["roc_auc"], 3)}
        for r in results
    ])
    print(comparison.to_string(index=False))
    comparison.to_csv("data/model_comparison.csv", index=False)

    # --- Pick the winner by F1 ---
    best = max(results, key=lambda r: r["f1"])
    print(f"\nBest model by F1: {best['model']}")

    joblib.dump(best["fitted_model"], "models/model.pkl")
    joblib.dump(best["model"], "models/best_model_name.pkl")
    print("Saved models/model.pkl")

    # --- Feature importance (only meaningful for tree models) ---
    if best["model"] in ("Random Forest", "XGBoost"):
        importances = best["fitted_model"].feature_importances_
        feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
        top20 = feat_imp.head(20)

        print("\nTop 20 important sensors:")
        print(top20)

        plt.figure(figsize=(10, 8))
        sns.barplot(x=top20.values, y=top20.index, color="seagreen")
        plt.title(f"Top 20 Feature Importances ({best['model']})")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig("data/feature_importance.png", dpi=120)
        print("Saved data/feature_importance.png")
    else:
        print("\nBest model is Logistic Regression - feature_importances_ "
              "doesn't apply the same way, skipping the importance plot. "
              "(coef_ could be used instead if you want a similar view.)")


if __name__ == "__main__":
    main()
