# Installation Guide

## Prerequisites

- Python 3.13 (previously tested project environment)
- Git
- VS Code or Jupyter Notebook
- Python virtual environment
- Internet connection for dependency installation

## Step 1: Clone the Repository

```bash
git clone https://github.com/GAURAV-2618/Restaurant-Rating-Predictor.git
cd Restaurant-Rating-Predictor
```

## Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

## Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

## Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Step 5: Verify Dependencies

```bash
python -m pip check
```

## Step 6: Verify the Dataset

The dataset is included in the repository as Dataset.csv.

Confirm that the file is available in the project root. A separate dataset download is not required.

## Step 7: Generate the Model Artifact

Open restaurant_predict.ipynb using Jupyter Notebook or VS Code.

Select the project virtual environment as the notebook kernel, restart the kernel, and execute all notebook cells.

The compatible version 8 model artifact is generated at:

```text
model_artifacts/restaurant_model.joblib
```

Generated artifacts are excluded from Git tracking.

Regenerate the artifact whenever dataset or relevant source fingerprints change.

## Step 8: Run Automated Tests

```bash
python -m pytest
```

The recorded regression suite contains 94 automated tests.

## Step 9: Launch the Application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Troubleshooting

| Problem | Solution |
|---|---|
| Missing dependencies | Install requirements using the activated environment |
| Dataset not found | Verify Dataset.csv exists in the project root |
| Model artifact missing | Execute the training notebook |
| Stale model artifact | Restart the notebook kernel and run all cells |
| Dependency incompatibility | Use the verified project dependency versions |
| Application startup failure | Review terminal logs and run the regression suite |

## Deployment

Local execution requires the dataset and a compatible trained model artifact.

Cloud deployment requires a separate deployment configuration that makes the trained artifact available to the hosted application.