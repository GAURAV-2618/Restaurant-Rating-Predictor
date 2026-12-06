# Restaurant Rating Predictor

A Streamlit machine-learning application estimating historical-style aggregate restaurant ratings from restaurant characteristics. It supports exploratory analysis, model comparison, explainability in Jupyter and calibrated prediction intervals. It is an educational project, not a live review service or a guarantee of restaurant quality.

## Features
- Four application sections: Prediction, Model Comparison, Dataset Overview and Exploratory Analysis.
- Country-specific cost defaults, relative-cost normalization, representative city coordinates, multi-label cuisines and logarithmic features.
- Linear Regression, Decision Tree, Random Forest and XGBoost (when installed).
- Five-fold cross-validation, independent holdout evaluation and 80%, 90%, 95% split conformal intervals.
- Input validation, error logging, artifact fingerprint checks and persistent last successful prediction.
- SHAP explanations in the notebook and 94 automated regression tests.

## Quick start
Use the existing verified project environment. See [INSTALL.md](INSTALL.md) for setup. Restart the notebook kernel and Run All if the version 8 artifact is absent or stale. Then run:

```powershell
python -m pytest
python -m streamlit run app.py
```
Open http://localhost:8501. Select a country, city, cuisines, cost, votes and other restaurant attributes, then Predict Rating. Change interval coverage without recomputing the point estimate. Clear Prediction removes the saved result.

## Results
The supplied dataset contains 9,551 rows, 21 columns, 15 countries and 7,403 rated records. The training/calibration/test counts are 4,441/1,481/1,481. The prior Error 17 evaluation CSV reports XGBoost 90% target coverage of 90.14% with mean interval width 1.094 rating points. See [MODEL_CARD.md](MODEL_CARD.md) for all models and limitations. Final Error 18 regression run: 94 passed in 13.67 seconds; this is not a measure of predictive accuracy.

## Repository guide
| Path | Purpose |
|---|---|
| app.py | Streamlit UI and session state |
| model_utils.py | Shared preprocessing, models, calibration and artifact handling |
| restaurant_predict.ipynb | Training, EDA and SHAP |
| Dataset.csv | Local input data; redistribution permission not verified |
| model_artifacts/restaurant_model.joblib | Locally generated version 8 artifact |
| tests/ | Automated regression suite |
| coverage-results.csv / country-coverage-results.csv | Prior evaluation reports |
| requirements.txt / requirements-dev.txt | Runtime / development dependencies |
| pytest.ini | Test configuration |

Read [ARCHITECTURE.md](ARCHITECTURE.md), [DATASET.md](DATASET.md), [TESTING.md](TESTING.md) and [CHANGELOG.md](CHANGELOG.md) for technical details.

## Limitations and future work
The dataset is geographically imbalanced, historical and excludes unrated restaurants from training. Predictions depend on vote counts and available attributes; they are not causal estimates. Intervals target marginal coverage, not individual or country-specific guarantees. Future work: external validation, drift monitoring, live data with permission, and browser-level tests.

## Screenshots and publication
Capture actual Prediction, Model Comparison, Dataset Overview and Exploratory Analysis screens locally and add them under screenshots/. No fabricated screenshots are included. Verify dataset and dependency licenses before public distribution; no project license is assumed.
