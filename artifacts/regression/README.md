# Local Regression Artifacts

Trained models are intentionally excluded from Git.

Verified original model paths:

- outputs/milestone2/regression/tuning/linear_regression/linear_optuna_free_pipeline.joblib
- outputs/milestone2/regression/tuning/random_forest/rf_optuna_pipeline.joblib
- outputs/milestone2/regression/robustness/robust_xgb_training/XGB_Huber_20/pipeline.joblib

Regenerated models are stored separately under:

outputs/milestone2/regression/regenerated_models/

This directory documents local artifact management.
It is not the current model-loading directory.

Restore original models from the verified local backup
when reproducing original inference verification.

Do not commit trained model binaries.
