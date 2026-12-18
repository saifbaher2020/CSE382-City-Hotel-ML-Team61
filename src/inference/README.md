# Regression Inference

RegressionPredictor loads saved artifacts without retraining.

Supported deployment models:

- random_forest
- xgboost

Random Forest uses median tree aggregation.

XGBoost uses Pseudo-Huber loss with slope 20.

Input: 17 selected booking features, including Agent.

Single and batch predictions are supported.

Required fields, guest counts, night counts and Agent IDs
are validated.

Verification:

    python tests/test_regression_inference.py

All 49 inference checks passed.

Linear Regression is verified separately using its saved pipeline.
