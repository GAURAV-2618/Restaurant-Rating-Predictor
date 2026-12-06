# Installation and operation

## Existing Windows project (recommended)
1. Back up the project, including the current model artifact and README. Extract this documentation ZIP into the project root, not into tests/. On Windows replace the existing Readme.md with README.md rather than keeping duplicate case variants.
2. Open the project in VS Code. Activate the existing environment: ` .\.venv\Scripts\Activate.ps1 ` (omit surrounding spaces). Keep your verified requirements.txt and Dataset.csv.
3. Run `python -m pip check` and `python -m pytest`. The expected suite has 94 tests.
4. If the version 8 artifact is already valid, no retraining is needed. Run `python -m streamlit run app.py`.

## Fresh environment
Use a Python version compatible with your pinned dependencies. In PowerShell from the project root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip check
```
The Error 17 archive does not contain requirements.txt; obtain the corrected runtime file from your working project. Do not substitute the older uploaded requirements file, which contains duplicate XGBoost declarations. Ensure Streamlit, NumPy, pandas, scikit-learn, SciPy, joblib, XGBoost, matplotlib, seaborn, Jupyter, ipykernel and SHAP are available. Exact Windows pins were not independently verified in Error 18.

Place the authorized dataset at Dataset.csv. Open restaurant_predict.ipynb, select the .venv kernel, restart and Run All. This generates model_artifacts/restaurant_model.joblib with version 8 and source/dataset fingerprints. Do not load untrusted joblib files (deserialization can execute code).

## Troubleshooting
- Missing/stale/incompatible artifact: restart kernel and rerun notebook training/export; source or dataset changes require regeneration.
- Import errors: verify `python -m pip --version` points to .venv, then check installed packages.
- Dataset errors: check filename, encoding and required columns.
- Prediction failures: inspect app.log or terminal; do not publish sensitive logs.
- Stop Streamlit with Ctrl+C. Session state may reset on browser refresh or server restart.

Documentation-only updates do not require artifact regeneration.
