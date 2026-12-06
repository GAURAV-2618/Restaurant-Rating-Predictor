# Model Card — Restaurant Rating Predictor

## Model Overview

Restaurant Rating Predictor is a supervised machine learning regression system that estimates aggregate restaurant ratings using historical restaurant characteristics, pricing, cuisines, location, and customer votes.

- **Project Version:** v1.0.0
- **Artifact Version:** 8
- **Target Variable:** Aggregate Rating
- **Prediction Range:** 0–5

## Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor (optional)

## Dataset

The project uses `Dataset.csv`.

| Attribute | Value |
|---|---:|
| Total Records | 9,551 |
| Countries | 15 |
| Rated Restaurants | 7,403 |
| Training Records | 4,441 |
| Calibration Records | 1,481 |
| Testing Records | 1,481 |

Unrated restaurants are excluded from training.

## Model Evaluation

Models are evaluated using five-fold cross-validation, MAE, RMSE, and R². Model selection is based on the lowest mean cross-validation MAE.

Recorded prediction interval performance at 90% target coverage:

| Model | Empirical Coverage | Mean Width |
|---|---:|---:|
| Linear Regression | 89.13% | 1.149 |
| Decision Tree | 91.22% | 1.331 |
| Random Forest | 90.07% | 1.115 |
| XGBoost | 90.14% | 1.094 |

These are previously recorded evaluation results, not newly computed metrics. Current results can be generated using `restaurant_predict.ipynb`.

## Explainability and Uncertainty

- SHAP-based feature contribution analysis.
- Split conformal prediction intervals at 80%, 90%, and 95% target coverage.
- Independent calibration and testing datasets.
- Marginal coverage under exchangeability assumptions.

## Model Artifact

- **Path:** `model_artifacts/restaurant_model.joblib`
- **Validation:** SHA-256 fingerprint checks.
- **Generation:** `restaurant_predict.ipynb`
- **Testing:** 94 automated regression tests.

The artifact is generated locally and must be regenerated when the dataset, fingerprinted source code, or model compatibility changes. Only load trusted artifacts.

## Limitations

- Historical and geographically imbalanced dataset.
- Predictions depend on available restaurant attributes.
- Prediction intervals do not guarantee individual or country-specific coverage.
- SHAP explanations do not establish causality.
- External validation remains pending.

## Intended Use

The model is intended for educational and analytical purposes, not live restaurant rating verification or guaranteed assessments of restaurant quality.