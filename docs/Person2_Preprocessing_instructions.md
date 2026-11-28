# Staged team-code import — Team 61

These files are reused from the corrected November 28 Milestone 1 snapshot, not newly authored by the recipient. Original history: https://github.com/saifbaher2020/city-hotel-booking-ml (also preserved in original_history.bundle). Recorded Git authorship is not proof of individual authorship. Keep this attribution. Record actual new contributions separately.

Clone the new repository after the prerequisite stage has been merged, then copy the contents of this ZIP into the repository root (preserve paths). Do not create a nested repository. Use the existing requirements.txt and virtual environment setup. Run commands from the repository root using its Python environment. Do not evaluate final test performance or commit fitted models. Commit the reused import separately from your own changes.

New repository: https://github.com/saifbaher2020/CSE382-City-Hotel-ML-Team61

## Prerequisite
Person 1 EDA

## Run
```powershell
python src/data/feature_audit.py
python src/preprocessing/clean_data.py
python src/preprocessing/finalize_feature_policy.py
python src/preprocessing/visualize_splits.py
```

## Individual work
Verify no duplicate group crosses partitions; add an independent train-only preprocessing test for unseen categories and missing values. Document actual results. The frozen split is included; split_data.py is available for reproducibility, not required to overwrite it. Optional feature_sensitivity.py is historical; modeling_pipeline.py also contains model/reducer smoke checks, not necessary for this stage.

Source files were copied from the corrected snapshot; syntax checked, full execution not verified.
