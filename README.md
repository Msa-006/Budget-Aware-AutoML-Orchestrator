# Budget-Aware AutoML Orchestrator

## Project Introduction

Automated machine-learning searches can improve predictive performance, but
they also consume computational time and energy. This Capstone project compares
a FLAML-only Baseline with a proposed FLAML + Optuna approach to study model
performance and resource trade-offs, including estimated carbon emissions.

## Project Objectives

- Compare the Baseline and Proposed workflows under configured datasets, seeds
  and time budgets.
- Support both classification and regression tasks.
- Evaluate model performance alongside computational time, energy consumption
  and estimated carbon emissions.
- Preserve experiment results for review and reproducibility.

## Key Features

- Upload CSV datasets, select a target column and preprocess features.
- Run a FLAML-only Baseline or a Proposed FLAML + Optuna workflow.
- Use multi-fidelity optimization to evaluate Proposed-mode candidates.
- Apply Pareto-based selection using validation quality and candidate-stage
  carbon when a valid emissions factor and comparable measurements are available.
- Refit selected models and evaluate them on held-out test data.
- Review experiment results, history, resource measurements and study reports.

## Technologies Used

- **Frontend:** React, Vite and Material UI.
- **Backend:** Python, FastAPI and Uvicorn.
- **Machine learning:** pandas, scikit-learn, FLAML, Optuna, LightGBM, XGBoost
  and CatBoost.
