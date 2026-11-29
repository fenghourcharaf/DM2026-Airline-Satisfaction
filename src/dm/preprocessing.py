"""Imputation, encoding and scaling, always fitted on training data only."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler,
                                   StandardScaler)

SCALERS = {"Standard (z-score)": StandardScaler, "Min-Max": MinMaxScaler,
           "Robust (IQR)": RobustScaler, "None": None}
ENCODERS = ["One-hot", "Ordinal (label)", "Binary"]


class BinaryEncoder(TransformerMixin, BaseEstimator):
    """Each category index written in base 2, one column per bit. Unknown category = all zeros."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.categories_ = [sorted(X[c].dropna().astype(str).unique()) for c in X]
        self.bits_ = [max(1, int(len(c)).bit_length()) for c in self.categories_]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        blocks = []
        for col, cats, bits in zip(X, self.categories_, self.bits_):
            lookup = {v: i + 1 for i, v in enumerate(cats)}
            codes = X[col].astype(str).map(lookup).fillna(0).astype(int).to_numpy()
            blocks.append((codes[:, None] >> np.arange(bits)) & 1)
        return np.hstack(blocks).astype(float)


class Discretizer(TransformerMixin, BaseEstimator):
    """Turn every column into category codes for Categorical Naive Bayes.

    Columns with few values stay as they are; other numeric columns are cut into quantile bins.
    Code 0 stands for missing or unknown.
    """

    def __init__(self, bins=5, max_levels=10):
        self.bins = bins
        self.max_levels = max_levels

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.rules_ = {}
        for c in X:
            if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > self.max_levels:
                edges = np.unique(X[c].quantile(np.linspace(0, 1, self.bins + 1)[1:-1]))
                self.rules_[c] = ("bins", edges)
            else:
                values = sorted(X[c].dropna().unique())
                self.rules_[c] = ("levels", {v: i + 1 for i, v in enumerate(values)})
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = []
        for c, (kind, rule) in self.rules_.items():
            if kind == "bins":
                codes = np.where(X[c].isna(), 0, np.searchsorted(rule, X[c].to_numpy(), side="left") + 1)
            else:
                codes = X[c].map(rule).fillna(0).to_numpy()
            out.append(codes.astype(int))
        return np.column_stack(out)


def split_columns(X: pd.DataFrame):
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    return numeric, [c for c in X.columns if c not in numeric]


def build_preprocessor(X, num_impute="median", scaler="Standard (z-score)", encoder="One-hot"):
    numeric, categorical = split_columns(X)
    num_steps = [("impute", SimpleImputer(strategy=num_impute))]
    if SCALERS[scaler]:
        num_steps.append(("scale", SCALERS[scaler]()))
    enc = {"One-hot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
           "Ordinal (label)": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
           "Binary": BinaryEncoder()}[encoder]
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)]
    parts = []
    if numeric:
        parts.append(("num", Pipeline(num_steps), numeric))
    if categorical:
        parts.append(("cat", Pipeline(cat_steps), categorical))
    return ColumnTransformer(parts)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Make text columns uniform: object dtype, strings, real NaN for missing values."""
    out = df.copy()
    for c in split_columns(out)[1]:
        out[c] = out[c].astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))
    for c in out.select_dtypes("bool"):
        out[c] = out[c].astype(int)
    return out
