"""Shared preprocessing and CV helpers for nonlinear UQ models (Random Forest, GAM Spline)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def create_onehot(dense: bool = False) -> OneHotEncoder:
    """Create a version-safe sklearn OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=not dense)


def safe_cv_folds(n_samples: int, requested_folds: int) -> int:
    """Determine a valid number of CV folds given sample size."""
    if n_samples < 6:
        return 0
    return max(3, min(int(requested_folds), n_samples // 2))


def prepare_unit_xy(
    df_unit: pd.DataFrame,
    target_col: str,
    factors: Sequence[str],
    min_samples: int,
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]] | Tuple[None, None, List[str], List[str]]:
    """Extract clean feature matrix X and response y for one temporal unit.

    Includes ``year`` as a numeric predictor only when present with >1 unique value
    (i.e. monthly/seasonal multi-year slices; excluded for single-year and DOY slices).
    """
    categorical_cols = [f for f in factors if f in df_unit.columns]
    numeric_cols: List[str] = []
    if "year" in df_unit.columns and df_unit["year"].nunique(dropna=True) > 1:
        numeric_cols.append("year")

    predictor_cols = categorical_cols + numeric_cols
    if not predictor_cols or target_col not in df_unit.columns:
        return None, None, [], []

    work = df_unit[predictor_cols + [target_col]].dropna()
    if len(work) < min_samples:
        return None, None, [], []

    y = work[target_col].to_numpy(dtype=float)
    if np.var(y) == 0.0:
        return None, None, [], []

    return work[predictor_cols].copy(), y, categorical_cols, numeric_cols


def group_feature_name(
    feature_name: str,
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
) -> str:
    """Map an encoded sklearn feature name back to its parent factor/column name."""
    if feature_name.startswith("cat__"):
        token = feature_name.split("cat__", 1)[1]
        for col in categorical_cols:
            if token.startswith(f"{col}_"):
                return col
        return "categorical_other"

    if feature_name.startswith("num__"):
        token = feature_name.split("num__", 1)[1]
        for col in numeric_cols:
            if token == col or token.startswith(f"{col}_"):
                return col
        return "numeric_other"

    return "other"
