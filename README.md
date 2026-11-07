# 💳 Predicting-Credit-Card_Fraud

[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pamudu-Siriwardhana/Predicting-Credit-Card_Fraud/blob/main/notebooks/02_baseline.ipynb)

Credit card fraud detection for Kaggle Playground S6E11, using gradient boosting models (LightGBM, XGBoost, CatBoost) and ensembling, scored by ROC AUC.

## 📌 Overview

| | |
|---|---|
| **Competition** | [Playground Series – Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) |
| **Task** | Binary classification: predict the probability that a transaction is fraudulent (`is_fraud`) |
| **Metric** | Area under the ROC curve (ROC AUC) |
| **Data** | Synthetic tabular data generated from the *Credit Card Fraud Detection 2026* dataset (53 columns) |
| **Timeline** | November 1 – November 30, 2026 |
| **Environment** | Google Colab |

## 📂 Repository structure

```
Predicting-Credit-Card_Fraud/
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_baseline.ipynb     # LightGBM baseline with 5-fold CV
│   ├── 03_features.ipynb     # Feature engineering experiments
│   ├── 04_models.ipynb       # XGBoost / CatBoost / tuning
│   └── 05_ensemble.ipynb     # Blending and stacking
├── experiments.md            # Log of every experiment and its score
├── requirements.txt
├── .gitignore
└── README.md
```

> The data is **not** stored in this repo. See *How to run* below.

## ⚙️ How to run (Google Colab)

1. Open a notebook from this repo in Colab.
2. Download your Kaggle API token (Kaggle → Settings → **Create New Token**) to get `kaggle.json`.
3. Run this cell to download the data:

```python
from google.colab import files
files.upload()  # upload kaggle.json

!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c playground-series-s6e11 -p data/
!unzip -q data/playground-series-s6e11.zip -d data/
```

> You must join the competition on Kaggle and accept its rules before the download works.

## 🧪 Approach

1. **EDA**: class imbalance, feature types, and train/test distribution checks
2. **Validation**: 5-fold `StratifiedKFold`, with cross-validation (CV) AUC as the main decision metric
3. **Baseline**: LightGBM with early stopping
4. **Feature engineering**: frequency encoding, target encoding computed inside each fold, ratio and aggregate features
5. **Original data**: adding the original dataset to the training data
6. **Models**: LightGBM, XGBoost, CatBoost, tuned with Optuna and trained with several random seeds
7. **Ensemble**: rank-averaged blend of the best models

## 📊 Results

| # | Experiment | CV AUC | Public LB | Notes |
|---|---|---|---|---|
| 1 | LightGBM baseline | – | – | |
| 2 | + Feature engineering | – | – | |
| 3 | + Original data | – | – | |
| 4 | CatBoost / XGBoost | – | – | |
| 5 | Final ensemble | – | – | |

**Final private leaderboard:** _to be added after the competition ends_

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · Google Colab

## 👤 Author

**Pamudu Siriwardhana** · [GitHub](https://github.com/Pamudu-Siriwardhana)

## 📜 Acknowledgements

Yao Yan, Walter Reade, Elizabeth Park. *Predicting Credit Card Fraud.* https://www.kaggle.com/competitions/playground-series-s6e11, 2026. Kaggle.
