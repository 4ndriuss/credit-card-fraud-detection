# Credit Card Fraud Detection (Task 1 — Machine Learning)

A machine learning project for detecting fraudulent credit card transactions on highly imbalanced tabular data, built as part of the **AI Engineer Intern Technical Assessment**.

## Overview

Payment fraud is rare, meaning standard accuracy can easily mislead model evaluation. This project builds and compares two classification models—**Logistic Regression** (baseline) and **XGBoost**—on the public Kaggle Credit Card Fraud dataset, with proper data cleaning, domain-motivated feature engineering, leakage-safe preprocessing, and imbalance-aware evaluation.

## Project Structure

```text
credit-card-fraud-detection/
├── dataset/
│   └── raw/
│       └── creditcard.csv    # Kaggle dataset (not tracked in Git; see Setup)
├── fraud_detection.ipynb     # Main notebook: EDA, cleaning, features, models & evaluation
├── requirements.txt          # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Raw size:** 284,807 transactions across 31 columns (`Time`, PCA-anonymized `V1`–`V28`, `Amount`, and binary target `Class`).
- **Cleaning & Class Balance:**
  - Missing values: `0`
  - Duplicate rows removed: `1,081` (dropped prior to splitting to avoid train/test leakage)
  - Remaining unique rows: `283,726` (`283,253` Normal / `0` and `473` Fraud / `1`)
  - Fraud ratio: **0.1667%** (`0.1727%` before deduplication)

## Engineered Features

Original `Time` and `Amount` columns are replaced with five engineered features before modeling:

| Feature | Definition | Rationale |
| :--- | :--- | :--- |
| `Hour` | `(Time // 3600) % 24` | Captures time-of-day transaction patterns across the 2-day window. |
| `is_night` | `1` if `Hour` is between `1` and `5`, else `0` | Flags low-traffic late-night hours where empirical fraud rates spike (up to 1.45% at hour 2 and 1.04% at hour 4). |
| `Amount_log` | `log1p(Amount)` | Compresses heavy right-skew and reduces outlier sensitivity for linear models. |
| `is_small_amount` | `1` if `Amount <= 1`, else `0` | Captures card-testing patterns (36.15% of fraud transactions vs. 10.65% of normal transactions). |
| `V_magnitude` | L2 norm of `V1`–`V28` | Measures overall deviation from the PCA center (median `16.92` for fraud vs. `4.25` for normal). |

## Setup & How to Run

### Prerequisites

- Python 3.10+
- `pip`

### 1. Clone the repository

```bash
git clone https://github.com/4ndriuss/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and place the dataset

The raw CSV (~150 MB) is excluded from Git via `.gitignore`.

1. Download `creditcard.csv` from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Place the file at:

```text
dataset/raw/creditcard.csv
```

### 5. Run the notebook

```bash
jupyter notebook fraud_detection.ipynb
```

Alternatively, open `fraud_detection.ipynb` in VS Code or JupyterLab, select the `.venv` Python kernel, and run all cells from top to bottom.

## Models & Evaluation Results

Data is split using an **80/20 stratified train/test split** (`random_state=42`):
- **Train set:** 226,980 transactions (fraud rate: `0.1665%`)
- **Test set:** 56,746 transactions — 56,651 Normal, 95 Fraud (fraud rate: `0.1674%`)

### Model Configuration

- **Logistic Regression (Baseline):** `Pipeline` with `RobustScaler()` (fit strictly on training data) + `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`.
- **XGBoost:** `XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss")`.

### Test Set Comparison

| Model | Precision | Recall | F1-Score | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.0514 | 0.8632 | 0.0970 | 82 | 1,514 | 13 | 55,137 |
| **XGBoost** | 0.9571 | 0.7053 | 0.8121 | 67 | 3 | 28 | 56,648 |

- **Why accuracy is misleading:** A naive model predicting "Normal" for every transaction still achieves **99.83% accuracy** on the test set while catching **0% of fraud** (`Recall = 0`).
- **Metric priority:** Fraud detection prioritizes **Recall** (minimizing costly missed frauds / FN) balanced with **Precision** and **F1-Score** so human analysts are not overwhelmed by false alarms. While balanced Logistic Regression reaches higher Recall (`0.8632`), it triggers `1,514` false positives; XGBoost provides a much stronger balance (`F1 = 0.8121`, only `3` false positives), and its classification threshold (`0.5`) can be lowered to increase Recall based on analyst review capacity.

The notebook also includes side-by-side **confusion matrix heatmaps** and **five example test predictions** (3 fraud, 2 normal) with predicted fraud probabilities.

## Limitations

1. **Short historical window:** The dataset covers only two days of European transactions from September 2013 and does not reflect long-term seasonality or evolving fraud patterns (concept drift).
2. **Low feature interpretability:** Features `V1`–`V28` are anonymized PCA components, limiting explainability of individual alerts for fraud analysts.
3. **Random stratified split instead of time-based split:** Chronological splitting better simulates real-world deployment where models predict future transactions from past data.
4. **No entity identifiers:** Without cardholder or merchant IDs, behavioral velocity features (e.g., transaction frequency per card in the last 10 minutes) cannot be engineered.
5. **Default threshold & untuned hyperparameters:** Both models are evaluated at the default `0.5` probability threshold without validation-based threshold tuning or systematic hyperparameter search (e.g., `scale_pos_weight` for XGBoost).

## Privacy & Good Practices

- **No real customer PII:** Uses only a public, PCA-anonymized Kaggle dataset.
- **No exposed secrets or raw data in Git:** No API keys or credentials are required; raw CSV files and virtual environments are excluded via `.gitignore`.
