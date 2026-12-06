# Model card — Restaurant Rating Predictor (artifact v8)

## Intended use
Educational regression on historical aggregate ratings, not restaurant certification, causal analysis or prediction of an individual review. Inputs include cost, price range, votes, city, country, cuisines and booking/delivery availability. Output is clipped to 0–5.

## Models and protocol
Linear Regression; Decision Tree (minimum leaf 5); Random Forest (300 trees, minimum leaf 2); XGBoost (400 trees, depth 6, learning rate 0.05). XGBoost is optional in code. Seed 42, 4,441 training, 1,481 calibration, 1,481 test records. Selection by five-fold training CV MAE. No final all-data refit. MAE, RMSE and R² are computed by the notebook; the supplied archive has no saved numerical point-metric report or executed notebook outputs. Do not reuse version 7 point metrics. Generate them locally. The earlier conversation reported XGBoost as selected; the supplied coverage CSV alone does not establish the CV winner.

## Verified report values
The following values were read from the actual Error 17 coverage-results.csv, not independently retrained in Error 18. Each row has 1,481 calibration and test observations.

| Model | Target | Empirical | Mean width |
|---|---:|---:|---:|
| Linear Regression | 80% | 79.07% | 0.826 |
| Linear Regression | 90% | 89.13% | 1.149 |
| Linear Regression | 95% | 94.53% | 1.477 |
| Decision Tree | 80% | 83.25% | 0.997 |
| Decision Tree | 90% | 91.22% | 1.331 |
| Decision Tree | 95% | 96.69% | 1.697 |
| Random Forest | 80% | 80.42% | 0.815 |
| Random Forest | 90% | 90.07% | 1.115 |
| Random Forest | 95% | 95.81% | 1.464 |
| XGBoost | 80% | 80.15% | 0.810 |
| XGBoost | 90% | 90.14% | 1.094 |
| XGBoost | 95% | 95.14% | 1.394 |

## Calibration
For absolute residuals r on independent calibration data, use order statistic ceil((n+1)*coverage). If rank exceeds n, use margin 5 (full bounded domain). Clip interval endpoints to [0,5]. Empirical coverage is the fraction of independent test targets inside the interval; mean width is average upper minus lower. Coverage assumes exchangeability and is marginal, not a probability guarantee for a specific restaurant. Country-level results are in country-coverage-results.csv; small groups yield unstable estimates. No country-specific calibration guarantee.

## Risks and maintenance
India dominates the data. Historical patterns may drift; votes may be unavailable for new restaurants. Country-relative cost is not purchasing-power or FX normalization. City medians lose precise location. SHAP explains model associations, not causality. Re-evaluate on representative new data and recalibrate whenever training changes. Only load trusted artifacts.
