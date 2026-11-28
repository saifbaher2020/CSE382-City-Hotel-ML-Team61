"""Categorical encoding factory."""
from sklearn.preprocessing import OneHotEncoder

def categorical_encoder():
    return OneHotEncoder(handle_unknown='ignore', sparse_output=True)
