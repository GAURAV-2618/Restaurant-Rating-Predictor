# Restaurant Rating Predictor

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow)
![Tests](https://img.shields.io/badge/Tests-94%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-v1.0.0-blue)

## Overview

Restaurant Rating Predictor is an end-to-end machine learning application designed to estimate aggregate restaurant ratings based on geographical information, cuisines, pricing, customer engagement, and restaurant characteristics.

The project combines advanced feature engineering, regression algorithms, interactive data visualization, explainable artificial intelligence, and calibrated prediction intervals through a Streamlit dashboard.

## Key Features

- Interactive restaurant rating prediction.
- Country-specific pricing and cost normalization.
- Multi-label cuisine encoding.
- Geographical feature engineering.
- Logarithmic feature transformation.
- Multiple machine learning models.
- Five-fold cross-validation.
- Independent holdout evaluation.
- Split conformal prediction intervals at 80%, 90%, and 95% target coverage levels.
- SHAP-based model explainability.
- SHA-256 artifact freshness validation.
- Persistent prediction state.
- Input validation and exception logging.
- 94 automated regression tests.

## Application Modules

| Module | Description |
|---|---|
| Prediction | Predict restaurant ratings with uncertainty intervals |
| Model Comparison | Compare machine learning model performance |
| Dataset Overview | Explore dataset characteristics and distributions |
| Exploratory Analysis | Visualize restaurant trends and relationships |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend Framework | Streamlit |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Explainable AI | SHAP |
| Statistical Computing | SciPy |
| Model Serialization | Joblib |
| Automated Testing | Pytest |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Machine Learning Models

The project implements and evaluates the following regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor (when installed)

## Dataset Overview

The historical restaurant dataset contains information about restaurant locations, cuisines, pricing, votes, aggregate ratings, and other relevant attributes.

| Attribute | Value |
|---|---:|
| Total Records | 9,551 |
| Total Columns | 21 |
| Countries | 15 |
| Rated Records | 7,403 |
| Training Records | 4,441 |
| Calibration Records | 1,481 |
| Testing Records | 1,481 |

Unrated restaurants are excluded from model training.

The dataset is available in the repository as `Dataset.csv`.

Refer to [DATASET.md](DATASET.md) for detailed dataset information.

## System Workflow

```mermaid
flowchart TD
    A[Restaurant Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Train, Calibration and Test Split]
    D --> E[Machine Learning Training]
    E --> F[Model Evaluation]
    F --> G[Conformal Calibration]
    G --> H[Model Artifact Generation]
    H --> I[SHA-256 Artifact Validation]
    I --> J[Streamlit Application]
    J --> K[Restaurant Rating Prediction]
    J --> L[Model Comparison]
    J --> M[Dataset Overview]
    J --> N[Exploratory Analysis]
```

## Model Evaluation

The machine learning models are evaluated using cross-validation, independent holdout testing, and split conformal prediction intervals.

The recorded XGBoost evaluation achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Target Interval Coverage | 90% |
| Observed Interval Coverage | 90.14% |
| Mean Interval Width | 1.094 rating points |

Refer to [MODEL_CARD.md](MODEL_CARD.md) for detailed model evaluation, performance metrics, and limitations.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/GAURAV-2618/Restaurant-Rating-Predictor.git
cd Restaurant-Rating-Predictor
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### 5. Verify Dependencies

```bash
python -m pip check
```

### 6. Train the Machine Learning Models

Open `restaurant_predict.ipynb` in Jupyter Notebook or VS Code.

- Select the project virtual environment as the notebook kernel.
- Restart the kernel.
- Run all notebook cells.
- Generate the version 8 model artifact.

The trained artifact will be generated at:

```text
model_artifacts/restaurant_model.joblib
```

Generated model artifacts are excluded from Git tracking and must be created locally.

The application validates the dataset and source fingerprints before accepting a trained artifact. Regenerate the artifact whenever relevant source code or dataset contents change.

### 7. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

For detailed setup instructions, refer to [INSTALL.md](INSTALL.md).

## How to Use

1. Launch the Streamlit application.
2. Open the Prediction section.
3. Select the country and city.
4. Select restaurant cuisines.
5. Enter restaurant cost, votes, and other attributes.
6. Select the available machine learning model.
7. Click Predict Rating.
8. View the predicted rating and prediction interval.
9. Adjust the interval coverage if required.
10. Explore model performance and dataset visualizations using the other application sections.

## Project Structure

```text
Restaurant-Rating-Predictor/
│
├── tests/
│   ├── conftest.py
│   ├── test_artifacts.py
│   ├── test_feature_engineering.py
│   ├── test_models.py
│   ├── test_preprocessing.py
│   ├── test_session_state.py
│   ├── test_shap.py
│   ├── test_uncertainty.py
│   └── test_validation.py
│
├── app.py
├── model_utils.py
├── restaurant_predict.ipynb
├── Dataset.csv
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .gitignore
├── .gitattributes
│
├── README.md
├── ARCHITECTURE.md
├── DATASET.md
├── INSTALL.md
├── MODEL_CARD.md
└── TESTING.md
```

The virtual environment, generated model artifacts, temporary files, and backup files are maintained locally and excluded from Git tracking.

## Testing and Validation

The project includes 94 automated regression tests covering the following areas:

| Testing Category | Test Cases |
|---|---:|
| Artifact Validation | 8 |
| Feature Engineering | 6 |
| Machine Learning Models | 9 |
| Data Preprocessing | 7 |
| Session State | 16 |
| SHAP Explainability | 4 |
| Prediction Uncertainty | 20 |
| Input Validation | 24 |
| **Total** | **94** |

Run the complete regression test suite:

```bash
python -m pytest
```

Recorded test result:

```text
94 passed
```

Automated regression tests validate software functionality against defined test cases. They do not represent the predictive accuracy of the machine learning models.

Refer to [TESTING.md](TESTING.md) for additional information.

## Model Explainability

SHAP is used within the Jupyter Notebook to analyze feature contributions to model predictions.

The explainability analysis helps identify relationships between restaurant characteristics and predicted ratings, including geographical features, pricing, cuisines, and customer engagement.

These explanations describe model behavior and should not be interpreted as causal relationships.

## Prediction Uncertainty

The application implements split conformal prediction to generate calibrated prediction intervals at the following target coverage levels:

- 80% prediction interval
- 90% prediction interval
- 95% prediction interval

Prediction intervals communicate uncertainty associated with model predictions rather than presenting a point estimate as a guaranteed outcome.

## Reliability and Validation

The project incorporates:

- SHA-256 dataset and source fingerprint validation.
- Model artifact version verification.
- Stale artifact detection.
- Input validation.
- Exception handling and error logging.
- Dependency compatibility checks.
- Automated regression testing.
- Persistent prediction state.

## Documentation

| Document | Description |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Application architecture and system design |
| [DATASET.md](DATASET.md) | Dataset characteristics and data information |
| [INSTALL.md](INSTALL.md) | Installation and configuration guide |
| [MODEL_CARD.md](MODEL_CARD.md) | Model evaluation and limitations |
| [TESTING.md](TESTING.md) | Testing methodology and validation |

## Limitations

- The dataset contains historical restaurant information.
- Geographical representation is imbalanced.
- Unrated restaurants are excluded from model training.
- Predictions depend on available restaurant characteristics and vote counts.
- Prediction intervals target marginal coverage rather than individual or country-specific guarantees.
- Predictions do not establish causal relationships.
- The application is intended for educational and analytical purposes, not as a live restaurant review service or a guarantee of restaurant quality.

## Future Enhancements

- Streamlit Community Cloud deployment.
- External dataset validation.
- Automated model retraining.
- Model drift monitoring.
- Live restaurant data integration with appropriate permissions.
- Advanced model optimization.
- Browser-level application testing.

## Data Usage

The historical restaurant dataset is used for educational, analytical, and machine learning purposes. Users should comply with the original dataset's applicable license and usage terms.

## Version

| Component | Version |
|---|---|
| Project Release | v1.0.0 |
| Model Artifact | Version 8 |
| Python | 3.13 |
| Automated Regression Tests | 94 |

## Author

**Gaurav Chaudhari**

GitHub: [GAURAV-2618](https://github.com/GAURAV-2618)