# Model Regeneration Guide

Run all commands from the repository root using Python 3.12
and the dependencies in requirements.txt.

## Configuration checks (no training)

    python src/reproduction/regenerate_regression_models.py --model all --device cpu --plan
    python src/reproduction/regenerate_current_rf.py --plan
    python src/reproduction/regenerate_classification_clustering.py --plan

## Regression regeneration

    python src/reproduction/regenerate_regression_models.py --model linear --device cpu
    python src/reproduction/regenerate_regression_models.py --model xgboost --device cpu
    python src/reproduction/regenerate_current_rf.py

The historical Random Forest regeneration procedure is not
the current GUI configuration.

The current Random Forest excludes ADR 5400 from training
only and uses standard mean aggregation.

## Classification and clustering regeneration

    python src/reproduction/regenerate_classification_clustering.py

This uses the saved estimator parameters without repeating
hyperparameter optimization.

## PCA and LDA regeneration

    python src/dimensionality_reduction/pca.py
    python src/dimensionality_reduction/select_components.py
    python src/dimensionality_reduction/compare_models.py
    python src/dimensionality_reduction/visualize.py

Run these commands in a disposable repository copy because
they may overwrite existing experimental outputs.

## Verification

    python tests/test_dimensionality_reduction.py
    python tests/test_regression_inference.py
    python tests/test_unified_predictor.py

Inference tests require the original verified local artifacts.

## Limitations

Configuration-only checks and original saved-model validation
passed during submission preparation.

Fresh training using the new regeneration scripts has not
been independently verified.

Regenerated artifacts are stored separately and may differ
from the original fitted artifacts.

The GUI uses documented artifact paths and integrity checks.
Regenerated models are not automatically installed into the GUI.

No new independent test evaluation was performed.

Trained model binaries are excluded from the submission.
