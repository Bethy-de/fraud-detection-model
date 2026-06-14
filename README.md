# Fraud Detection Model

Adey Innovations Inc. fraud detection project.

## Project overview

This repository contains a structured fraud detection workflow for two transaction streams:
- E-commerce fraud data with device, user, and geolocation context
- Credit card fraud data with anonymized PCA features

The repository is organized for reproducibility, EDA, feature engineering, model development, and explainability.

## Repository structure

- `.vscode/` — VS Code workspace settings
- `.github/workflows/` — CI workflow for tests
- `data/raw/` — raw source datasets (ignored in Git)
- `data/processed/` — cleaned and feature-engineered datasets
- `notebooks/` — notebook deliverables and analysis artifacts
- `src/` — reusable source modules
- `scripts/` — utility scripts and ETL helpers
- `models/` — saved model artifacts
- `tests/` — unit and regression tests
- `requirements.txt` — Python dependencies

## Notebooks

- `notebooks/eda-fraud-data.ipynb` — e-commerce fraud EDA, cleaning, geolocation integration, and preprocessing
- `notebooks/eda-creditcard.ipynb` — credit card fraud dataset exploration and imbalance analysis
- `notebooks/feature-engineering.ipynb` — feature engineering experiments and transformation pipelines
- `notebooks/modeling.ipynb` — model training and evaluation for imbalanced fraud detection
- `notebooks/shap-explainability.ipynb` — SHAP explainability and business insights

## Setup

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Add raw datasets to `data/raw/`:

- `data/raw/Fraud_Data.csv`
- `data/raw/IpAddress_to_Country.csv`
- `data/raw/creditcard.csv`

3. Run notebooks from the `notebooks/` folder or use supporting scripts from `scripts/`.
5. Run the preprocessing pipeline to generate cleaned datasets:

```bash
python scripts/prepare_data.py
```

6. Run unit tests:

```bash
pytest
```
## Goals

- Clean and preprocess raw fraud datasets
- Analyze feature distributions and fraud signal relationships
- Integrate IP geolocation via range-based lookup
- Engineer temporal and behavioral fraud features
- Handle severe class imbalance with resampling strategies
- Document the workflow, results, and modeling rationale
