"""Imputer factories. Fitting occurs inside the training pipeline."""
from sklearn.impute import SimpleImputer  # SimpleImputer tool men sklearn le ta3weed el missing values; hena bnegahaz el tool bas mesh bnfit.

# Numerical imputation: el mode byet3alem men training data; Children count lazem yeb2a valid integer.
def numerical_imputer():
    return SimpleImputer(strategy='most_frequent')

# Categorical imputation: missing Country yeb2a Unknown badal ma ne5tar country 8alat.
def categorical_imputer():
    return SimpleImputer(strategy='constant', fill_value='Unknown', keep_empty_features=True)  # keep_empty_features by7afez 3ala el column 7ata law kolo missing waqt el fit.
