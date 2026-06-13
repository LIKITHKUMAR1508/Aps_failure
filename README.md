# APS Failure Prediction (Scania Trucks)

Predicts whether a heavy truck's failure is related to the Air Pressure
System (APS) or some other component, based on ~50 anonymized sensor
readings. Built as a full pipeline: data cleaning -> feature engineering
-> imbalance handling (SMOTE) -> model comparison -> Streamlit app.

## Project structure

```
aps_failure/
├── data/
│   ├── generate_sample_data.py     # creates a synthetic sample dataset
│   ├── aps_failure_training_set.csv
│   ├── cleaned_data.csv            # output of cleaning.py
│   ├── engineered_data.csv         # output of feature_engineering.py
│   ├── model_comparison.csv        # precision/recall/f1/auc table
│   └── *.png                       # EDA + feature importance plots
├── models/
│   ├── model.pkl                   # best model (by F1)
│   ├── scaler.pkl
│   ├── imputer.pkl                 # median values per feature
│   ├── feature_columns.pkl
│   └── final_feature_columns.pkl
├── eda.py
├── cleaning.py
├── feature_engineering.py
├── train_model.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## About the dataset

The real **APS Failure at Scania Trucks** dataset (60,000 rows, 170+
sensor columns, `class` = `pos`/`neg`) wasn't available in this
environment, so `data/generate_sample_data.py` creates a smaller
synthetic version (6,000 rows, 50 sensor columns) with the same
quirks: missing values stored as the string `"na"`, heavy class
imbalance (~2% positive), and a few columns with lots of missing data.

**If you have the real dataset**, save it as
`data/aps_failure_training_set.csv` with a `class` column (`pos`/`neg`)
and the sensor columns - everything downstream works the same way,
just expect the numbers in `model_comparison.csv` to look a lot more
convincing with real data and 60k rows.

## Run the pipeline

```bash
# 1. Generate sample data (skip if using the real dataset)
python data/generate_sample_data.py

# 2. EDA - saves plots to data/
python eda.py

# 3. Clean: na -> NaN, convert to float, drop >70% missing, median impute
python cleaning.py

# 4. Feature engineering: drop low-variance / highly correlated features
python feature_engineering.py

# 5. Train + tune + compare Logistic Regression, Random Forest, XGBoost
python train_model.py

# 6. Quick sanity check on predictions
python predict.py

# 7. Launch the app
streamlit run app.py
```

## How model selection works

`train_model.py` trains all three models on a SMOTE-balanced training
set, evaluates them on the untouched (imbalanced) test set, and picks
the winner by **F1 score** - not accuracy. For a problem where ~98% of
trucks are "neg", a model that always predicts "neg" would score great
on accuracy and be useless in practice. F1 forces the model to actually
be decent at both catching failures (recall) and not crying wolf too
often (precision).

The comparison table is saved to `data/model_comparison.csv` and also
printed to the console.

## Streamlit app

Upload a CSV with the same sensor columns as training (extra/missing
columns and `na` strings are handled automatically). The app applies
the same median-imputation and scaling used during training, then shows
a prediction + confidence per row, with a CSV download of the results.

## Deployment

Standard Streamlit app - deploys the same way to:

- **Streamlit Community Cloud** - push to GitHub, connect the repo,
  set `app.py` as the entry point.
- **Render / Railway** - new web service, start command:
  ```bash
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0
  ```

Make sure the `models/*.pkl` files are committed (or regenerated via
`train_model.py` as a build step) so the app has something to load.

## Honest limitations

- The sample dataset is synthetic and small (6k rows vs the real 60k),
  so don't read too much into the actual precision/recall numbers -
  they're there to prove the pipeline works end-to-end, not to
  represent real-world performance.
- `feature_engineering.py` didn't drop anything on this sample data
  (the synthetic features happen to all have decent variance and low
  correlation) - on the real dataset, expect it to actually trim some
  features.
- PCA is wired up but off by default (`USE_PCA = False` in
  `feature_engineering.py`) since 47 features isn't really enough to
  justify it. Turn it on if you're working with the full 170-feature
  real dataset.
