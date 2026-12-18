# City Hotel Booking Demand

**CSE382 – Machine Learning | Team 61**  
Faculty of Engineering, Ain Shams University

## Project Overview

An end-to-end machine learning project focused on analyzing city hotel booking data, predicting booking outcomes, and identifying customer segments.

The project addresses three machine learning tasks:

| Task | Objective | Baseline Model |
|---|---|---|
| Regression | Predict Average Daily Rate (ADR) | Linear Regression |
| Classification | Predict booking cancellations | Logistic Regression |
| Clustering | Identify booking and customer segments | MiniBatch K-Means |

## Dataset

The project uses the H2 City Hotel dataset from the Hotel Booking Demand dataset.

- 79,330 booking records.
- 31 original variables.
- Numerical and categorical features.
- Booking information, guest details, reservation characteristics, and historical data.

Dataset location: `data/H2.csv`

Reference: [Hotel Booking Demand Datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

## Methodology

The machine learning workflow consists of:

1. Dataset inspection and exploratory data analysis.
2. Data cleaning and missing-value analysis.
3. Feature selection and data leakage prevention.
4. Duplicate-aware training, validation, and test splitting.
5. Numerical scaling and categorical encoding.
6. Baseline model development.
7. Feature optimization and sensitivity analysis.
8. Model evaluation and comparison.

Preprocessing is fitted exclusively on training data to prevent information leakage.

## Dataset Splitting

| Partition | Original Records |
|---|---:|
| Training | 56,664 |
| Validation | 11,333 |
| Testing | 11,333 |
| **Total** | **79,330** |

Identical booking records are grouped to prevent duplicate records from crossing partition boundaries.

After applying the modeling eligibility criteria, the supervised development datasets contain 56,354 training records and 11,284 validation records.

The final test partition is reserved for final model evaluation.

## Milestone 1 – Baseline Models and Optimization

The initial baseline models were developed using task-specific feature sets and reusable preprocessing pipelines.

Additional experiments investigated:

- Agent and company features.
- Combined feature configurations.
- Duplicate sensitivity.
- Class balancing.
- Logarithmic ADR target transformation.
- Grouped cross-validation.
- Final configuration confirmation.

### Regression Results

| Metric | Original | Optimized |
|---|---:|---:|
| MAE | 16.8773 | **14.3543** |
| RMSE | 22.9616 | **21.0119** |
| R² | 0.6276 | **0.6882** |

The optimized regression pipeline incorporates agent information and a logarithmic target transformation, reducing validation MAE by approximately 14.95%.

### Classification Results

| Metric | Original | Optimized |
|---|---:|---:|
| Accuracy | 75.27% | **77.30%** |
| Precision | **74.66%** | 72.03% |
| Recall | 61.98% | **74.83%** |
| F1-Score | 67.73% | **73.40%** |
| ROC-AUC | 0.8276 | **0.8546** |

The optimized classification pipeline incorporates agent information, company presence, and balanced class weights.

The increase in recall improves cancellation detection at the cost of lower precision.

### Clustering Results

| Metric | Result |
|---|---:|
| Algorithm | MiniBatch K-Means |
| Number of clusters | 3 |
| Silhouette Score | 0.1554 |
| Davies–Bouldin Index | 1.9462 |

Clustering metrics were calculated using a sample of 2,000 training records. The original clustering configuration was retained after the optimization experiments. The modest silhouette score indicates limited cluster separation.

All supervised results above are validation results, not final test results.

## Repository Structure

The repository follows a modular architecture, separating data analysis, preprocessing, model development, experiments, and evaluation outputs.

| Directory | Description |
|---|---|
| `data/` | Original dataset |
| `src/data/` | Exploratory analysis and feature audits |
| `src/preprocessing/` | Cleaning, splitting and reusable preprocessing pipelines |
| `src/regression/` | ADR prediction models |
| `src/classification/` | Booking cancellation models |
| `src/clustering/` | Customer segmentation models |
| `src/experiments/` | Feature and model optimization experiments |
| `outputs/` | Evaluation metrics, predictions, tables and figures |
| `docs/` | Technical documentation and contribution records |

## Installation

Clone the repository:

    git clone https://github.com/saifbaher2020/CSE382-City-Hotel-ML-Team61.git

    cd CSE382-City-Hotel-ML-Team61

Create a Python virtual environment:

    python -m venv .venv

Install the required dependencies:

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

## Execution

The following commands apply after all Milestone 1 modules have been merged.

Run the original baseline models:

    .\.venv\Scripts\python.exe src/preprocessing/train_final_baselines.py --original

Run the optimized baseline models:

    .\.venv\Scripts\python.exe src/preprocessing/train_final_baselines.py

The supplied dataset split should be preserved. Running these commands regenerates outputs and local fitted models. Back up existing experimental results before rerunning.

Additional reproduction instructions are provided in `docs/INTEGRATION.md`.

## Results and Visualization

The generated results are organized into:

- `outputs/eda/`
- `outputs/audit/`
- `outputs/splits/`
- `outputs/baselines_final/`
- `outputs/baselines_optimized/`
- `outputs/experiments/`

Saved models and fitted preprocessing objects are generated locally and are not tracked in the repository.

## Team Responsibilities

| Workstream | Assigned Member |
|---|---|
| Data analysis and EDA | Person 1 |
| Data cleaning and preprocessing | Person 2 |
| Regression | Person 3 |
| Classification | Person 4 |
| Clustering | Person 5 |

The repository incorporates existing Team 61 implementations and archived experimental results from the original project. Original development history is preserved in the [previous repository](https://github.com/saifbaher2020/city-hotel-booking-ml). Individual imports and subsequent technical contributions are documented separately.

## Limitations

- Agent and company information must be available at the intended prediction time. This assumption has not been independently verified.
- The reported supervised metrics were used during development and model selection.
- Integrated backend and GUI verification passed using restored local model artifacts.

## Milestone 2

Milestone 2 development includes:

- Additional regression, classification, and clustering algorithms.
- Hyperparameter optimization.
- PCA and LDA comparisons.
- Final model selection and independent test evaluation.
- Integrated prediction application.

## Project Status

Milestones 1 and 2 are integrated locally, including the unified prediction application.


## Milestone 2 - Historical Regression Implementation

The individual regression implementation includes:

- Linear Regression with Grid Search.
- Random Forest with Optuna and median aggregation.
- XGBoost with Optuna and Pseudo-Huber loss.
- Cross-validation and robustness investigations.
- Leakage and temporal generalization analysis.
- Computational efficiency comparisons.
- Model regeneration and inference verification.

| Algorithm | Validation MAE | CV MAE |
|---|---:|---:|
| Linear Regression | 14.3542 | 14.5765 |
| Random Forest | 6.5462 | 7.6046 |
| XGBoost | 7.3440 | 8.2101 |

Historical regression inference verification: 49/49 checks passed.

Full instructions: [Regression workflow](src/regression/README.md)

Experimental evidence: outputs/milestone2/regression/

The revised test assessment is not an independent confirmation
because robustness improvements followed the original test assessment.

## Milestone 2 - Dimensionality Reduction (PCA and LDA)

The dimensionality reduction implementation compares Logistic Regression with
original features, PCA and LDA, and Decision Tree with original features and PCA
for City Hotel booking cancellation prediction. The existing training/validation
split and five grouped cross-validation folds are preserved.

PCA retains 99% explained variance in 87 components, selected using the
one-standard-error rule. Binary-class LDA retains one component, compared with
416 preprocessed features in the original representation.

| Configuration | Validation F1 | Mean CV F1 |
|---|---:|---:|
| Logistic Regression | 0.7282 | 0.7151 |
| Logistic Regression + PCA | 0.7226 | 0.7132 |
| Logistic Regression + LDA | 0.7272 | 0.7132 |
| Decision Tree | 0.7489 | 0.7471 |
| Decision Tree + PCA | 0.7085 | 0.6846 |

Full instructions: [PCA and LDA workflow](src/dimensionality_reduction/README.md)

Experimental evidence: [Dimensionality reduction outputs](outputs/milestone2/dimensionality_reduction/)

Fitted pipelines are generated locally in
`outputs/milestone2/dimensionality_reduction/gui_artifacts/` and excluded from Git.
Saved-model validation and prediction application integration passed. Full retraining reproducibility has not been verified. These are development results;
the final test set is not evaluated by this workflow.

## Sasha Grand GUI

A unified Streamlit application for hotel booking prediction
and experimental analysis.

### Features

- Three regression models for ADR prediction.
- Nine classification models for cancellation prediction.
- MiniBatch K-Means and GMM for booking segmentation.
- Agglomerative clustering analysis.
- PCA and LDA comparisons.
- Dataset analysis and model evaluation.

### Installation

Use Python 3.12 from the repository root.

    python -m venv .venv
    .venv/Scripts/Activate.ps1
    python -m pip install -r requirements.txt

### Model artifacts

Restore the fitted model pipelines to their expected
repository-relative locations before launching.

Trained model binaries are intentionally excluded from Git.

Artifact references:

- gui/classification/model_inventory.json
- gui/clustering/model_inventory.json
- src/inference/regression_predictor.py
- src/inference/unified_predictor.py

### Launch

    python -m streamlit run gui/streamlit_app.py

### Selected models

| Task | Selected model |
|---|---|
| Regression | XGBoost Pseudo-Huber 20 |
| Classification | Tuned Random Forest |
| Clustering | MiniBatch K-Means, K=7 |
| Hierarchical analysis | Ward, K=4 |

The current regression selection uses grouped cross-validation
and post-test robustness development. It does not represent
a new independent test result.

Agglomerative clustering is available for analysis only.

### Verification

    python tests/test_regression_inference.py
    python tests/test_dimensionality_reduction.py
    python tests/test_unified_predictor.py

Integration verification completed successfully:

- 51 regression inference checks.
- 100 unified backend checks.
- 3 dimensionality reduction validation checks.
- 12 artifact integrity checks.
- 14 live model options verified.

No additional training was performed during integration.

### Current Regression Comparison

| Model | Validation MAE | Validation RMSE | R2 | Grouped CV MAE |
|---|---:|---:|---:|---:|
| Linear Regression | 14.3542 | 21.0118 | 0.6882 | 14.5765 |
| Random Forest | 7.6093 | 13.5554 | 0.8702 | 8.4546 |
| XGBoost | 7.3440 | 13.2781 | 0.8755 | 8.2101 |

The current Random Forest uses the raw ADR target,
excludes the training ADR outlier of 5400, and uses
standard mean aggregation.

XGBoost Pseudo-Huber 20 is selected using grouped CV MAE.

These are development results, not new independent
test results. Historical results remain available
for experimental traceability.

## Current Submission and Model Regeneration

See [Model Regeneration Guide](docs/MODEL_REGENERATION.md)
for the saved configurations and regeneration commands.

Current deployed models:

- Regression: XGBoost Pseudo-Huber 20 is the selected model.
- Random Forest regression: raw ADR, training ADR 5400 excluded,
  standard mean aggregation.
- Classification: tuned Random Forest.
- Clustering: MiniBatch K-Means K=7 and GMM K=4.
- Agglomerative Ward K=4: analysis only.
- PCA/LDA: three additional classification pipelines.

Original fitted models are stored locally and excluded from Git.
Fresh-training reproducibility has not yet been verified.
