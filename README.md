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

### Regression
