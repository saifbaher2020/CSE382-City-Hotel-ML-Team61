"""Shared numerical and categorical preprocessing; no fitting or file I/O at import."""
import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from handle_missing_values import numerical_imputer, categorical_imputer
from sklearn.pipeline import Pipeline
from encode_categories import categorical_encoder
from scale_features import numerical_scaler

# Function betbny el preprocessing pipeline bas; el fitting by7sal ba3den 3ala training data.
def create_preprocessor(numerical_columns, categorical_columns):
    # Numerical columns: awel imputation ba3den scaling; haneshra7 scaling fel step beta3ha.
    numerical = Pipeline([
        ('imputer', numerical_imputer()),
        ('scaler', numerical_scaler()),
    ])
    # Categorical columns: awel Unknown imputation ba3den encoding; haneshra7 encoding ba3den.
    categorical = Pipeline([
        ('imputer', categorical_imputer()),
        ('encoder', categorical_encoder()),
    ])
    # ColumnTransformer byetaba2 kol pipeline 3ala el columns el monaseba w byegama3 el outputs.
    return ColumnTransformer([
        ('numerical', numerical, numerical_columns),
        ('categorical', categorical, categorical_columns),
    ], sparse_threshold=1.0)  # sparse_threshold=1.0 byefadal sparse output law el combined matrix density a2al men 1.


# Check en el prepared matrix mafehash NaN aw infinity; sparse matrix bncheck el stored values bas.
def finite(matrix):
    return np.isfinite(matrix.data if sparse.issparse(matrix) else matrix).all()

