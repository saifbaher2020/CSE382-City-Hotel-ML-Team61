# Dimensionality Reduction — PCA and LDA

## Overview

The aim of this part is to study how reducing the number of features affects hotel booking cancellation prediction. PCA and LDA were applied to the classification task, and their results were compared with the original models without dimensionality reduction.

Classification was chosen because both PCA and LDA can be applied to it and compared with the existing classifiers. This addresses the PCA/LDA comparison objective in the root README. The official university assignment and grading rubric were not available in the repository, so full assignment compliance cannot be confirmed.

## Dataset and Preprocessing

The City Hotel (H2) dataset and the existing classification preprocessing pipeline were reused to keep the experiments consistent with the rest of the project.

- Target: `IsCanceled`
- Training samples: 56,354
- Validation samples: 11,284
- Original input features: 18
- Features after preprocessing: 416
- Cross-validation: 5 grouped folds

The existing preprocessing handles missing values, numerical scaling and categorical encoding.

## Model Selection

Logistic Regression and Decision Tree were selected because they have different learning approaches and relatively low training costs. This allows us to study how dimensionality reduction affects both linear and tree-based models.

| Model | Original | PCA | LDA |
|---|---|---|---|
| Logistic Regression | Yes | Yes | Yes |
| Decision Tree | Yes | Yes | No |

The previously tuned model parameters from the classification work were reused to keep the comparison consistent.

### Model Parameters

Logistic Regression:

- `C = 0.1`
- `class_weight = "balanced"`
- `max_iter = 2000`
- `random_state = 42`

Decision Tree:

- `max_depth = 10`
- `min_samples_leaf = 1`
- `class_weight = "balanced"`
- `random_state = 42`

The tuned parameters were taken from the existing classification results. Fixed model settings, including `max_iter`, were taken from the original classification implementation.

The same settings were used before and after dimensionality reduction to study the effect of changing the feature representation.

## PCA Implementation

PCA was applied after preprocessing to reduce the 416 encoded features into a smaller number of principal components.

Several explained variance thresholds were tested using Logistic Regression and five-fold grouped cross-validation.

| Explained Variance | Components | Mean CV F1 |
|---:|---:|---:|
| 80% | 13 | 0.641170 |
| 90% | 24 | 0.685985 |
| 95% | 36 | 0.701938 |
| 99% | 87 | 0.713248 |
| 99.9% | 211 | 0.714501 |

The one-standard-error rule was used to select the smallest representation with acceptable performance.

- Best mean CV F1: 0.714501
- Standard error of the best configuration: 0.007113
- Selection threshold: 0.707387245856 (computed from the unrounded saved mean and standard error).

The 99% explained variance configuration was the smallest configuration that exceeded this threshold.

Based on this rule, 99% explained variance was selected. This resulted in 87 components on the full training set, reducing the number of features by 79.09%.

The number of retained components may vary slightly between cross-validation folds because PCA is fitted separately within each fold.

Keeping more than 87 components provided only a small improvement in Logistic Regression cross-validation performance while requiring considerably more features.

## LDA Implementation

LDA was applied to Logistic Regression because it uses class labels to find a direction that improves the separation between canceled and non-canceled bookings.

Since the classification target contains two classes, the maximum number of LDA components is one.

LDA reduced the 416 features to a single component, achieving a dimensionality reduction of 99.76%.

LDA assumes Gaussian class distributions with shared covariance. These assumptions may not fully hold for our one-hot encoded categorical features. Therefore, we evaluated its effectiveness using cross-validation and validation results rather than assuming it would improve classification performance.

## Results

The following results were obtained using the validation dataset.

| Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 416 | 0.7684 | 0.7159 | 0.7409 | 0.7282 | 0.8545 |
| Logistic Regression + PCA | 87 | 0.7630 | 0.7086 | 0.7371 | 0.7226 | 0.8477 |
| Logistic Regression + LDA | 1 | 0.7677 | 0.7153 | 0.7394 | 0.7272 | 0.8533 |
| Decision Tree | 416 | 0.7759 | 0.7052 | 0.7985 | 0.7489 | 0.8740 |
| Decision Tree + PCA | 87 | 0.7483 | 0.6876 | 0.7307 | 0.7085 | 0.8291 |

### Cross-Validation Results

| Model | Mean CV F1 | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.7151 | 0.0163 |
| Logistic Regression + PCA | 0.7132 | 0.0173 |
| Logistic Regression + LDA | 0.7132 | 0.0173 |
| Decision Tree | 0.7471 | 0.0119 |
| Decision Tree + PCA | 0.6846 | 0.0232 |

### Dimensionality Reduction

| Method | Original Features | Remaining Components | Reduction |
|---|---:|---:|---:|
| PCA | 416 | 87 | 79.09% |
| LDA | 416 | 1 | 99.76% |

## Results Interpretation

### Logistic Regression with PCA

PCA reduced the number of features from 416 to 87, with a small decrease in classification performance.

The validation F1-score decreased from 0.7282 to 0.7226, while the mean cross-validation F1-score decreased from 0.7151 to 0.7132.

One possible explanation is that PCA preserves variance without considering the target labels. Some low-variance features may still contain useful information for predicting cancellations.

### Logistic Regression with LDA

LDA achieved nearly the same performance as the original Logistic Regression model while using only one component.

The validation F1-score decreased from 0.7282 to 0.7272, despite reducing the feature space by 99.76%.

Unlike PCA, LDA uses class labels to find a direction that improves class separation. The results suggest that LDA is an effective dimensionality reduction method for this particular classification task.

However, the LDA projection graph still shows some overlap between the two classes, meaning that the classes are not perfectly separated.

### Decision Tree with PCA

The Decision Tree experienced a larger decrease in performance after applying PCA.

The validation F1-score decreased from 0.7489 to 0.7085, while the mean cross-validation F1-score decreased from 0.7471 to 0.6846.

One possible reason is that Decision Trees make decisions by splitting individual features. PCA combines these features into new components, which may make useful decision rules harder to learn.

This suggests that PCA may be less suitable for the Decision Tree under the tested configuration.

### Overall Comparison

LDA provided the best balance between dimensionality reduction and preserved performance in these experiments. The original Decision Tree achieved the highest F1-score among the five tested configurations.

Dimensionality reduction did not reduce the overall training time in the final experiments, as fitting PCA and LDA introduced additional computational work.

These comparisons are intended to evaluate the effect of dimensionality reduction. The final deployed classification model is selected separately as part of the main classification work.

## Data Leakage Prevention

Preprocessing, PCA and LDA were included inside the modeling pipeline and fitted using training data only.

The pipeline follows this structure:

```text
Input Features → Preprocessing → PCA/LDA → Classification Model
```

For the original models, the dimensionality reduction step is omitted.

The same grouped cross-validation folds were used throughout the experiments. Preprocessing, dimensionality reduction and model training were performed separately inside each training fold.

PCA component selection was performed using cross-validation, while the validation dataset was used for evaluation.

The existing classification feature policy and dataset splits were reused to maintain consistency with the rest of the project.

The shared loader reads the full dataset and partition metadata, but returns only training and validation records. No test records are passed to fitting, component selection or evaluation in this workflow.

## Limitations

- Model hyperparameters were previously tuned using the original features and were not independently retuned after dimensionality reduction.
- The PCA threshold selected using Logistic Regression was also used for Decision Tree.
- PCA was applied to standardized numerical features and unscaled one-hot encoded categorical features.
- LDA's Gaussian and shared covariance assumptions may not fully hold for the encoded dataset.
- Cross-validation performance was measured using F1-score.
- Final comparisons were evaluated using one validation split.
- Training times were measured from individual runs and should be treated as approximate comparisons.
- Similar performance scores do not necessarily prove statistical equivalence.
- The reported CV scores reuse folds involved in hyperparameter/component selection; they are development estimates, not nested-CV estimates of the full selection procedure.
- Agent and Company information must be available at prediction time; this timing assumption has not been independently verified.
- The final test set was not evaluated for these experimental configurations because they were not selected as deployed models.

## Implementation Files

| File | Purpose |
|---|---|
| `pca.py` | PCA and explained variance analysis |
| `select_components.py` | PCA component selection using cross-validation |
| `lda.py` | LDA configuration |
| `compare_models.py` | Model training, evaluation and comparison |
| `visualize.py` | Results visualization |
| `tests/test_dimensionality_reduction.py` | Saved pipeline validation |

## Running the Experiments

Use Python 3.12 or newer for the current pinned requirements; the installed NumPy and SciPy package metadata both require Python >=3.12. Validation was executed with Python 3.13.14. The existing Python 3.11 environment cannot install these pins and should not be replaced to run this contribution.

For a fresh setup, create a separate compatible environment and install the existing repository requirements from the project root:

```powershell
py -3.13 -m venv "$env:LOCALAPPDATA\CSE382-Team61-venv313"
$envPath = "$env:LOCALAPPDATA\CSE382-Team61-venv313"
& "$envPath\Scripts\python.exe" -m pip install -r requirements.txt
```

If this environment already exists, reuse it and skip creation. Check it before running validation:

```powershell
$envPath = "$env:LOCALAPPDATA\CSE382-Team61-venv313"
& "$envPath\Scripts\python.exe" --version
& "$envPath\Scripts\python.exe" -m pip check
& "$envPath\Scripts\python.exe" -B tests/test_dimensionality_reduction.py
```

The saved-model validation command does not retrain or regenerate outputs. To regenerate experiments on a fresh clone, run the following commands from the project root in order:

```powershell
& "$envPath\Scripts\python.exe" src/dimensionality_reduction/pca.py
& "$envPath\Scripts\python.exe" src/dimensionality_reduction/select_components.py
& "$envPath\Scripts\python.exe" src/dimensionality_reduction/compare_models.py
& "$envPath\Scripts\python.exe" src/dimensionality_reduction/visualize.py
& "$envPath\Scripts\python.exe" -B tests/test_dimensionality_reduction.py
```

These regeneration commands overwrite existing analysis, metrics, predictions, figures and fitted pipelines. Preserve existing experimental evidence and models before deliberately regenerating them. They were not run during the integration review; identical retraining results across environments have not been established.

Required inputs already present in the repository are:

- `data/H2.csv`.
- `outputs/splits/split_assignments.csv` and `outputs/audit/modeling_eligibility.csv`.
- `outputs/audit/final_feature_policy/classification_features.txt`.
- Shared preprocessing modules in `src/preprocessing/`, including `optimized_pipeline.py`, `modeling_pipeline.py`, `preprocessor.py`, `handle_missing_values.py`, `encode_categories.py` and `scale_features.py`.
- `outputs/milestone2/classification/baselines/20261208_181902_422603/cv_assignments.csv`, used to verify the grouped folds during component selection. The script selects the latest baseline assignment file when multiple runs exist.

Tuned LR and Decision Tree settings are recorded in `outputs/milestone2/classification/comparison/20261208_203547_871143/best_parameters.json` and copied explicitly into the experiment scripts. Classification fitted models are not required to regenerate these experiments. The PCA analysis and selection commands generate the intermediate CSV and JSON inputs used by the comparison.

## Outputs

The generated results include:

- Explained variance analysis.
- PCA component search results.
- Selected PCA configuration.
- Model comparison metrics.
- Cross-validation results.
- Validation predictions and confusion matrices.
- Performance comparison visualization.
- Dimensionality reduction comparison visualization.
- PCA component selection visualization.
- LDA class separation visualization.

Results are stored in:

```text
outputs/milestone2/dimensionality_reduction/
```

Fitted pipelines are stored locally in:

```text
outputs/milestone2/dimensionality_reduction/gui_artifacts/
```

The saved pipelines include:

- `LR_PCA.joblib`
- `DT_PCA.joblib`
- `LR_LDA.joblib`

The fitted pipelines are generated locally by `compare_models.py` and are ignored by Git (`*.joblib`). They must be available in this directory to run `visualize.py` and `tests/test_dimensionality_reduction.py`.

On a fresh clone, run the experiment commands above in order to regenerate them. Keep fitted pipelines and virtual environments out of Git according to the repository policy. Official ZIP submission requirements could not be verified from the available documents.

## Validation

The validation script checks all three locally saved dimensionality reduction pipelines for feature dimensions, prediction consistency and F1-score reproducibility.

The integration review executed this test successfully using Python 3.13.14 and the pinned requirements:

```text
PASS: LR_PCA, 87 features, F1=0.7226
PASS: DT_PCA, 87 features, F1=0.7085
PASS: LR_LDA, 1 features, F1=0.7272
All validation checks passed.
```

This confirms that the existing local pipelines reproduce saved validation probabilities, labels and F1-scores in this environment. It does not establish identical results from retraining. Cross-validation means and standard deviations are saved in `comparison/pca_lda_comparison.csv`; the PCA search stores its summary statistics in `pca/pca_component_search.csv`. Individual PCA/LDA fold scores were not saved, so those summaries cannot be independently recomputed without rerunning training.

The validation test checks the selected PCA component count automatically rather than relying on a fixed number of components.

## Prediction Application Compatibility

The three filenames and local directory above are consistent across training, visualization and validation. Each saved object is a complete preprocessing/reducer/classifier pipeline. It accepts the 18 prepared input columns, not 416 encoded columns or already reduced components.

For raw booking records, use `optimized_pipeline.prepare_features("classification", raw_bookings)` before `pipeline.predict_proba`. Raw inputs must contain the 16 base classification features plus `Agent` and `Company`; preparation derives `AgentCategory` and `HasCompany` and preserves the fitted column order. Preprocessing, PCA/LDA and prediction then run inside the loaded pipeline. Class 1 means canceled, using probability >=0.5.

No GUI entry point or PCA/LDA model inventory was found. The existing `src/classification/classification_paths.py` also resolves `ROOT` with `parents[3]`, one directory above this repository. Importing the prediction helper fails with `ModuleNotFoundError: optimized_pipeline`; its computed selection-manifest path is also absent. The proposed correction is `parents[2]`, to be coordinated with the classification owner. This unrelated implementation file was not modified. The existing `src/classification/predict_classification.py` loads the separately selected Random Forest and verifies its SHA256 against `outputs/milestone2/classification/selection/model_selection.json`. Its optional model path still requires that exact selected model; it cannot load these PCA/LDA alternatives without a deliberate extension. This helper and the selection manifest were left unchanged. Direct loading and raw-feature preparation were checked for all three pipelines, but GUI discovery and end-to-end application use remain unverified.

## Conclusion

The experiments showed that dimensionality reduction can significantly decrease the number of features without necessarily causing a large decrease in classification performance.

PCA reduced the feature space by 79.09% while maintaining reasonable Logistic Regression performance.

LDA achieved a greater reduction of 99.76%, with almost no decrease in Logistic Regression performance.

However, the Decision Tree performed better using the original features.

These results show that the effectiveness of dimensionality reduction depends on both the reduction technique and the classification model being used. Reducing the number of features does not automatically improve accuracy or training speed.