# Milestone 2 - Regression

## Objective

Predict the recorded Average Daily Rate (ADR) of city hotel bookings.

## Dataset

- Training records: 56,354
- Validation records: 11,284
- Eligible test records: 11,261
- Regression features: 17
- Frozen duplicate-aware dataset partitions
- Preprocessing fitted exclusively on training data

## Final algorithms

| Algorithm | Tuning | Final configuration |
|---|---|---|
| Linear Regression | Grid Search | Log target and nonnegative clipping |
| Random Forest | Optuna | Median tree aggregation |
| XGBoost | Optuna | Pseudo-Huber loss and nonnegative clipping |

## Validation performance

| Algorithm | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 14.3542 | 21.0118 | 0.6882 |
| Random Forest | 6.5462 | 13.9527 | 0.8625 |
| XGBoost | 7.3440 | 13.2781 | 0.8755 |

## Cross-validation performance

| Algorithm | Mean MAE | Mean RMSE | Mean R2 |
|---|---:|---:|---:|
| Linear Regression | 14.5765 | 28.3374 | 0.5999 |
| Random Forest | 7.6046 | 23.2099 | 0.7271 |
| XGBoost | 8.2101 | 22.3888 | 0.7448 |

## Revised test assessment

| Algorithm | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 14.2313 | 20.6955 | 0.7124 |
| Random Forest | 7.0419 | 15.3436 | 0.8419 |
| XGBoost | 7.4591 | 13.7603 | 0.8728 |

The revised test assessment followed robustness improvements
motivated by the original test results. It is not an independent
final evaluation of the revised models.

## Model selection

- Primary model: Median Random Forest.
- Efficiency alternative: XGBoost.
- Lightweight reference: Linear Regression.

## Repository organization

- src/regression/baselines/: baseline implementations.
- src/regression/robustness/: robustness experiments.
- src/tuning/regression/: three hyperparameter tuning scripts.
- src/evaluation/regression/: performance evaluation.
- src/inference/: regression prediction.
- src/reproduction/: model regeneration.
- tests/: inference verification.
- outputs/milestone2/regression/: experimental evidence.

## Installation

Run all commands from the repository root.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Verified development environment: Python 3.12.10.

## Verify regeneration configuration

    .\.venv\Scripts\python.exe src/reproduction/regenerate_regression_models.py --plan

This checks the regeneration configuration without model training.

## Regenerate final models

GPU configuration:

    .\.venv\Scripts\python.exe src/reproduction/regenerate_regression_models.py --model all --device cuda

CPU configuration:

    .\.venv\Scripts\python.exe src/reproduction/regenerate_regression_models.py --model all --device cpu

The regeneration script uses selected configurations instead of
repeating hyperparameter optimization.

CPU reproduction should be verified on the intended hardware.
Small numerical differences may occur between configurations.

Back up existing regeneration outputs before rerunning.

## Inference verification

Restore the original final model files from the local backup
to their documented locations before running:

    .\.venv\Scripts\python.exe tests/test_regression_inference.py

The integrated repository passed all 49 inference checks
with the original final model files supplied locally.

Regenerated models are stored separately and do not
automatically replace the original model files.

## Final comparison

    .\.venv\Scripts\python.exe src/evaluation/regression/regression_final_comparison.py

    .\.venv\Scripts\python.exe src/evaluation/regression/regression_final_efficiency.py

These commands regenerate comparison tables and figures
using existing experimental evidence.

Back up existing outputs before rerunning.

## Additional investigations

- Extreme ADR and outlier influence.
- Robust Random Forest aggregation.
- Robust XGBoost loss comparison.
- Strict predictor-group cross-validation.
- Feature availability and leakage investigation.
- Temporal generalization and distribution drift.
- Temporal robustness.
- Computational efficiency benchmarking.

## Historical experiments

Historical scripts preserve earlier experimental stages,
including Ridge Regression investigations.

Some require archived models and intermediate artifacts
not included in the repository.

Training scripts may require local artifacts or fresh output
directories before rerunning. Historical checkpoint manifests
are preserved as evidence, not fresh-run configurations.

## Limitations

- Exact feature availability at booking time is uncertain.
- Future-period generalization performance is weaker.
- Revised test results require fresh independent confirmation.
- Not all historical scripts were rerun after reorganization.

## Local artifacts

See [Local artifact instructions](../../artifacts/regression/README.md).

Trained model binaries are excluded from Git.


## Current GUI Regression Configuration

The existing regenerate_regression_models.py script
reproduces the historical regression configurations.

Its Random Forest retains ADR 5400 and uses median
tree aggregation. It does not reproduce the current
GUI Random Forest.

The current GUI Random Forest:

- Uses the original ADR target.
- Excludes ADR 5400 from training only.
- Uses standard mean aggregation.
- Uses 56,353 training bookings.
- Achieves validation MAE of 7.609267.

The selected configuration is recorded in:

outputs/milestone2/regression/robustness/target_treatment/exclude_5400/config.json

The original experiment is implemented in:

src/experiments/regression_robustness/shared/target_treatment_experiment.py

The GUI loads the original verified fitted pipeline
from the exclude_5400 directory.

Exact fresh-training reproducibility of this current
configuration has not been independently verified.

Current regression inference verification: 51/51 passed.
