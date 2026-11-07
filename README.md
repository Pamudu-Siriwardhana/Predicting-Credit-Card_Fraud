# 💳 Predicting-Credit-Card_Fraud

[![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Pamudu-Siriwardhana/Predicting-Credit-Card_Fraud/blob/main/notebooks/01_eda.ipynb)

Credit card fraud detection for Kaggle Playground S6E11, using gradient boosting models (LightGBM, XGBoost, CatBoost) and ensembling, scored by ROC AUC.

## 📌 Overview

| | |
|---|---|
| **Competition** | [Playground Series – Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) |
| **Task** | Binary classification: predict the probability that a transaction is fraudulent (`is_fraud`) |
| **Metric** | Area under the ROC curve (ROC AUC) |
| **Data** | 699,960 train rows / test set, 24 features, synthetic data generated from *Credit Card Fraud Detection 2026* |
| **Timeline** | November 1 – November 30, 2026 |
| **Environment** | Google Colab (T4 GPU), data stored in Google Drive |

## 🏆 Results

| # | Model | CV AUC | Public LB | Notes |
|---|---|---|---|---|
| 1 | LightGBM baseline | 0.94581 | 0.94640 | 24 raw features, lr 0.03, 63 leaves |
| 2 | Regularized LightGBM (`exp_a`) | 0.94677 | 0.94744 | lr 0.03, 31 leaves, min_child_samples 200 |
| 3 | Optuna-tuned LightGBM | **0.94777** | – | Best single model, 25 Optuna trials |
| 4 | XGBoost (GPU) | 0.94696 | – | Depth 5, native categoricals |
| 5 | CatBoost (GPU) | 0.94480 | – | 5 categorical columns |
| 6 | CatBoost + integer columns as categories | 0.94451 | – | 12 categorical columns |
| 7 | Logistic regression stack (6 models) | 0.94775 | pending | Trained on the logits of each model's predictions |
| 8 | **Weighted rank blend (6 models)** | **0.94788** | pending | Weights optimized with Nelder-Mead on out-of-fold predictions |

**Final private leaderboard:** _to be added after the competition ends_

## 🔍 Key findings

### Data (EDA)
- **The classes are heavily imbalanced:** 1.67% fraud (11,689 of 699,960). That's why the metric is ROC AUC rather than accuracy.
- **No missing values** in any column.
- **Train and test come from the same distribution:** adversarial validation AUC is 0.498.
- **Strongest single features:** `merchant_risk_score` (AUC about 0.75), `velocity_score` (about 0.71), `cvv_retry_count` (about 0.70).
- **Fraud is more common among older customers** (ages 40–80).

### Feature experiments (Notebook 3)
| Experiment | CV AUC | Change | Verdict |
|---|---|---|---|
| Baseline | 0.94581 | | |
| A: more regularized LightGBM | **0.94677** | +0.00096 | ✅ Kept |
| B: + count and domain features | 0.94650 | −0.00027 | ❌ Dropped |
| C: + original dataset | 0.94622 | −0.00028 | ❌ Dropped |
| D: + target encoding | 0.94630 | +0.00008 | ❌ Too small to matter |

**Takeaways:**
- The 24 raw features already hold the signal; the engineered features added noise.
- The original dataset hurt, so its distribution differs from the competition data.
- CV and public LB agree within about 0.0006, so the CV setup is reliable.
- Model tuning (+0.002) and ensembling (+0.0001) gave the remaining gains. Because all the models are tree-based, they are highly correlated, which limits what the blend can add.

## 📂 Repository structure

```
Predicting-Credit-Card_Fraud/
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis and adversarial validation
│   ├── 02_baseline.ipynb     # LightGBM baseline with 5-fold CV
│   ├── 03_features.ipynb     # Feature engineering experiments
│   ├── 04_models.ipynb       # Optuna-tuned LightGBM, XGBoost, CatBoost
│   └── 05_ensemble.ipynb     # Rank blending and stacking, final submission
└── README.md
```

> The data and the model predictions are **not** stored in this repo. They live in Google Drive (`MyDrive/kaggle-s6e11/`).

## ⚙️ How to run (Google Colab)

1. **Join the competition** on Kaggle and accept the rules.
2. **Create a Kaggle API token:** Kaggle → Settings → API Tokens → Generate New Token.
3. **In Colab, open 🔑 Secrets** and add `KAGGLE_API_TOKEN` with your token as the value. Turn **Notebook access** on.
4. **Set the runtime:** Runtime → Change runtime type → **T4 GPU** (needed for Notebook 4).
5. **Run the notebooks in order:** `01` → `02` → `03` → `04` → `05`.

Each notebook starts with this setup cell:
```python
from google.colab import drive, userdata
drive.mount('/content/drive')

import os
!pip install -q -U kaggle catboost optuna
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')

BASE = '/content/drive/MyDrive/kaggle-s6e11'
DATA, OOF, SUB = f'{BASE}/data', f'{BASE}/oof', f'{BASE}/submissions'
```

Notebook 1 downloads the data to Drive once:
```python
!kaggle competitions download -c playground-series-s6e11 -p {DATA}
!unzip -q -o {DATA}/playground-series-s6e11.zip -d {DATA}
```

## 🧪 Approach

1. **EDA:** class balance, feature types, single-feature AUC, fraud vs. non-fraud distributions, adversarial validation
2. **Validation:** 5-fold `StratifiedKFold` (seed 42), with the same folds used for every model so the scores and blends are comparable
3. **Baseline:** LightGBM with native categorical features and early stopping
4. **Feature engineering:** count encoding, risk interactions, amount ratios, "impossible travel" speed, time flags, category combinations, target encoding (tested, then not used)
5. **Models:** LightGBM tuned with Optuna, XGBoost and CatBoost on GPU
6. **Ensemble:** rank-averaged blend with optimized weights, plus a logistic regression stack

## 📋 Features

| Type | Columns |
|---|---|
| Yes/no flags (6) | `is_new_merchant`, `is_ai_generated_scam_attempt`, `billing_shipping_mismatch`, `ip_country_mismatch`, `used_vpn`, `is_foreign_transaction` |
| Categories (5) | `auth_method`, `card_type`, `channel`, `device_type`, `merchant_category` |
| Whole numbers (7) | `cvv_retry_count`, `prior_disputes`, `day_of_week`, `txn_count_last_24h`, `time_of_day_hour`, `card_age_months`, `customer_age` |
| Continuous (6) | `velocity_score`, `merchant_risk_score`, `hours_since_last_txn`, `distance_from_home_km`, `amount_usd`, `account_balance_usd` |

## 🚀 Next steps

- [ ] Read the competition's Discussion tab and top public notebooks for dataset-specific insights
- [ ] Add a different kind of model (a neural network or a linear model) to make the blend more diverse
- [ ] Retrain the best models with 3 seeds
- [ ] Select 2 final submissions before November 30

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · SciPy · Matplotlib · Seaborn · Google Colab

## 👤 Author

**Pamudu Siriwardhana** · [GitHub](https://github.com/Pamudu-Siriwardhana)

## 📜 Acknowledgements

Yao Yan, Walter Reade, Elizabeth Park. *Predicting Credit Card Fraud.* https://www.kaggle.com/competitions/playground-series-s6e11, 2026. Kaggle.
