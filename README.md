# Melbourne Housing Price Prediction

> A full ML pipeline — data engineering, unsupervised feature discovery, model tournament (Linear Regression, Random Forest, XGBoost, MLP), and ethical analysis — predicting Melbourne property prices with R² = 0.83.

---

## Overview

End-to-end machine learning pipeline for property price prediction on the Melbourne Housing Market dataset. The project covers robust preprocessing, PCA-based dimensionality reduction, K-Means market segmentation, and a model tournament comparing three paradigms across two feature scenarios (baseline vs. Phase 2 enhanced). XGBoost on baseline features achieves the best performance (R² = 0.8316, MAE ~$154K).

---

---

## Pipeline

**Phase 1 — Data Engineering**
- Drop rows with missing target and critical identifiers
- Median imputation for low-missingness columns (`Bedroom2`, `Bathroom`, `Car`)
- KNN imputation (k=5) for high-missingness columns (`Landsize`, `BuildingArea`, `YearBuilt`)
- Manual price cap at $4M (domain-justified); IQR winsorization for all other numerical variables
- Temporal feature extraction (`Sale_Year`, `Sale_Month`) from `Date`
- One-hot encoding for low-cardinality categoricals (`Type`, `Method`); label encoding for high-cardinality (`CouncilArea`, `Regionname`)

**Phase 2 — Unsupervised Feature Discovery**
- StandardScaler normalization
- PCA: 9 components retained (Kaiser criterion, eigenvalue > 1), capturing 70.47% of variance
- K-Means clustering (k=3, selected via elbow + silhouette analysis): Premium (~$1.4M), Mid-range (~$977K), Entry-level (~$818K) segments

**Phase 3 — Model Tournament**
- Two scenarios: baseline features only vs. baseline + Phase 2 features (PCA components + cluster labels)
- Linear Regression (OLS baseline)
- Random Forest (200 trees, 10-fold CV grid search)
- XGBoost (sequential boosting, 10-fold CV grid search)
- MLP: lightweight 64→32→1 architecture, ReLU + He initialization, mini-batch training (batch=256), early stopping

**Phase 4 — Critical Analysis**
- Comparative model audit across both scenarios
- Ethical review: proxy bias via `Distance`, risks in mortgage/insurance/tax deployment, recommended safeguards

---

## Results

| Model | Scenario | R² | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression | Baseline | 0.611 | $259,072 | $357,833 |
| Linear Regression | Phase 2 | 0.614 | $258,913 | $356,522 |
| Random Forest | Baseline | 0.821 | $153,966 | $242,887 |
| Random Forest | Phase 2 | 0.816 | $156,151 | $246,422 |
| **XGBoost** | **Baseline** | **0.832** | **$154,023** | **$235,578** |
| XGBoost | Phase 2 | 0.831 | $153,820 | $236,018 |
| MLP | Baseline | ~0.80–0.83 | — | — |

**Key finding:** Phase 2 feature engineering adds negligible predictive value for tree-based models. XGBoost on baseline features is the recommended production model.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
tensorflow
openpyxl
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow openpyxl
```

---

## Dataset

Melbourne Housing Market dataset — available via [Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market) or `kagglehub`.

---

## Author

Kelly Hillah 
