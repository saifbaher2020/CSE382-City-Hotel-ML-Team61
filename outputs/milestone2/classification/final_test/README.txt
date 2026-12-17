Final classification evaluation - Team 61

Selected model: Tuned Random Forest, 200 trees, depth 20,
minimum leaf size 1, balanced weights, random seed 42, threshold 0.5.

Script on laptop: classification_final_test.py in the Classification folder.
CMD command from that folder:
.venv\Scripts\python.exe classification_final_test.py
After a completed evaluation this command displays the saved summary and does
not evaluate again. An interrupted report can resume from saved predictions.

Files
selected_pipeline.joblib: exact fitted pipeline used for this evaluation.
model_selection.json: original selection decision, recorded before testing.
evaluation_complete.json: completion record, timestamps and fingerprints.
evaluation_manifest.json: input fingerprints and the fixed threshold.
test_predictions.csv: original row IDs, true labels, predictions, probabilities.
test_metrics.csv and classification_report.csv: final classification scores.
confusion_matrix.csv and final_test_plots.png: error counts and evaluation plots.
validation_vs_test.csv: validation and final-test scores side by side.
source_snapshot: evaluation script and shared preprocessing source used.
environment-lock.txt: installed dependency versions.

The original H2.csv, eligibility file and frozen splits remain in:
..\..\Milestone1\CSE382-City-Hotel-ML-Team61\data
..\..\Milestone1\CSE382-City-Hotel-ML-Team61\outputs\audit
..\..\Milestone1\CSE382-City-Hotel-ML-Team61\outputs\splits
No dataset or frozen split file was modified.

No retraining took place. Test results are now known; later changes cannot use
this same test partition as a fresh independent test.

Source snapshots preserve provenance; run the main script from the original
Classification folder so its relative shared-project paths resolve correctly.
Keep fitted models available locally for the demonstration, and exclude them
from the official submission ZIP as required by the project description.
