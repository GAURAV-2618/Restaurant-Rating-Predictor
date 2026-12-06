# Automated testing

From the project root in the activated environment:
```powershell
python -m pip install pytest pytest-cov
python -m pytest
python -m pytest --cov=model_utils --cov-report=term-missing --cov-report=html
```
Open htmlcov/index.html for current coverage. No new coverage percentage was measured in Error 18.

| Module | Tests | Scope |
|---|---:|---|
| test_preprocessing.py | 7 | Schema and cleaning |
| test_feature_engineering.py | 6 | Transformations and feature names |
| test_models.py | 9 | Model training, metrics and experiments |
| test_validation.py | 24 | Valid, invalid and unusual inputs |
| test_artifacts.py | 8 | Persistence and freshness |
| test_shap.py | 4 | Model explanations |
| test_session_state.py | 16 | Saved predictions and invalidation |
| test_uncertainty.py | 20 | Calibration and intervals |

Final actual run: **94 passed in 13.67s**, Linux, Python 3.13.5, pytest 9.0.2, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, SHAP 0.50.0. See [final-test-results.txt](final-test-results.txt). Tests use 350 sampled rated rows and five trees in reduced model fixtures; artifacts are temporary. App and notebook functions are extracted using AST to avoid UI and training side effects. Streamlit is not installed in the test environment; this is not browser integration testing or verification of the exact Windows environment.

Use `python -m pytest -x` to stop at first failure, `python -m pytest --lf` to rerun failures, or `python -m pytest -m shap` for explanations. Verify no skipped tests when claiming all four models are covered.

## Manual acceptance
Launch the app, predict with valid inputs, reject empty cuisines, verify unusual-input warnings, change coverage, edit cost, navigate away and back, clear the result, and inspect model comparison and exploratory pages. Verify artifact freshness and notebook execution locally. Capture actual screenshots if publishing.
