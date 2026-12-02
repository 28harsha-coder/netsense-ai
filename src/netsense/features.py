"""Preprocessing pipeline shared by every model.

Network features are heavily skewed (bytes range from 40 to 10^9), so we:
1. apply log1p to numeric columns to compress the range,
2. standardise them (mean 0, std 1),
3. one-hot encode the protocol.
Wrapping this in a scikit-learn ColumnTransformer means the exact same steps
run at training time and at inference time in the API (no training/serving skew).
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
