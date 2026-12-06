"""GAM Spline Ridge uncertainty quantification: CV R^2 and grouped permutation decomposition."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from hydro_uq.config import UQConfig
from hydro_uq.uq.nonlinear_common import (
    create_onehot,
    prepare_unit_xy,
    safe_cv_folds,
)


MODEL_KEY = "gam_spline"


def build_gam_spline_pipeline(
    categorical_cols: Sequence[str],
    numeric_cols: Sequence[str],
    config: UQConfig,
) -> Pipeline:
    """Build additive spline + Ridge regression pipeline."""
    transformers = []
    if categorical_cols:
        transformers.append(("cat", create_onehot(dense=True), list(categorical_cols)))
    if numeric_cols:
        gam_num_transform = Pipeline(
            steps=[
                (
                    "spline",
                    SplineTransformer(
                        degree=int(config.gam_spline_degree),
                        n_knots=int(config.gam_n_knots),
                        include_bias=False,
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("num", gam_num_transform, list(numeric_cols)))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=float(config.gam_ridge_alpha))),
        ]
    )


def _permutation_r2(
    pipeline: Pipeline,
    x: pd.DataFrame,
    y: np.ndarray,
    cols: Sequence[str],
    rng: np.random.Generator,
) -> float:
    x_perm = x.copy()
    n_rows = len(x_perm)
    if n_rows == 0:
        return float("nan")
    for col in cols:
        if col in x_perm.columns:
            idx = rng.permutation(n_rows)
            x_perm[col] = x_perm[col].to_numpy()[idx]
    try:
        return float(r2_score(y, pipeline.predict(x_perm)))
    except Exception:
        return float("nan")


def extract_permutation_decomposition(
    pipeline: Pipeline,
    x: pd.DataFrame,
    y: np.ndarray,
    factors: Sequence[str],
    repeats: int = 3,
    random_state: int = 42,
) -> Tuple[Dict[str, float], List[Dict]]:
    """Compute model-agnostic main-effect and 2/3/4-way interaction importances via grouped permutation."""
    factor_cols = [f for f in factors if f in x.columns]
    if not factor_cols:
        return {}, []

    try:
        baseline_r2 = float(r2_score(y, pipeline.predict(x)))
    except Exception:
        return {}, []

    rng = np.random.default_rng(random_state)
    coalition_drop: Dict[Tuple[str, ...], float] = {(): 0.0}
    n_repeats = max(1, int(repeats))

    for order in (1, 2, 3, 4):
        if len(factor_cols) < order:
            continue
        for combo in combinations(sorted(factor_cols), order):
            drops = []
            for _ in range(n_repeats):
                perm_r2 = _permutation_r2(pipeline, x, y, combo, rng)
                if not np.isnan(perm_r2):
                    drops.append(max(0.0, baseline_r2 - perm_r2))
            coalition_drop[combo] = float(np.mean(drops)) if drops else 0.0

    raw_main = {f: coalition_drop.get((f,), 0.0) for f in factor_cols}
    main_total = sum(raw_main.values())
    main_norm = (
        {k: float(v / main_total) for k, v in raw_main.items()}
        if main_total > 0.0
        else {k: 0.0 for k in raw_main}
    )

    pair_raw: Dict[Tuple[str, ...], float] = {}
    if len(factor_cols) >= 2:
        for combo in combinations(sorted(factor_cols), 2):
            resid = coalition_drop.get(combo, 0.0) - sum(raw_main[c] for c in combo)
            pair_raw[combo] = max(0.0, float(resid))

    triple_raw: Dict[Tuple[str, ...], float] = {}
    if len(factor_cols) >= 3:
        for combo in combinations(sorted(factor_cols), 3):
            pair_sum = sum(pair_raw.get(tuple(sorted(p)), 0.0) for p in combinations(combo, 2))
            resid = coalition_drop.get(combo, 0.0) - sum(raw_main[c] for c in combo) - pair_sum
            triple_raw[combo] = max(0.0, float(resid))

    quad_raw: Dict[Tuple[str, ...], float] = {}
    if len(factor_cols) >= 4:
        for combo in combinations(sorted(factor_cols), 4):
            pair_sum = sum(pair_raw.get(tuple(sorted(p)), 0.0) for p in combinations(combo, 2))
            triple_sum = sum(triple_raw.get(tuple(sorted(t)), 0.0) for t in combinations(combo, 3))
            resid = (
                coalition_drop.get(combo, 0.0)
                - sum(raw_main[c] for c in combo)
                - pair_sum
                - triple_sum
            )
            quad_raw[combo] = max(0.0, float(resid))

    interaction_rows: List[Dict] = []
    for order, raw_scores in ((2, pair_raw), (3, triple_raw), (4, quad_raw)):
        total = sum(raw_scores.values())
        if total <= 0.0:
            continue
        for combo, score in sorted(raw_scores.items(), key=lambda item: item[1], reverse=True):
            interaction_rows.append(
                {
                    "interaction": ":".join(combo),
                    "order": order,
                    "interaction_importance": float(score / total),
                }
            )

    return main_norm, interaction_rows


def evaluate_gam_spline_unit(
    df_unit: pd.DataFrame,
    target_col: str,
    factors: Sequence[str],
    config: UQConfig,
    n_jobs: int = 1,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Evaluate GAM Spline Ridge on a single temporal unit.

    Returns (metric_rows, importance_rows, interaction_rows).
    """
    x, y, cat_cols, num_cols = prepare_unit_xy(df_unit, target_col, factors, config.min_samples)
    if x is None or y is None:
        return [], [], []

    n_splits = safe_cv_folds(len(x), config.cv_folds)
    if n_splits == 0:
        return [], [], []

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=config.random_state)
    pipeline = build_gam_spline_pipeline(cat_cols, num_cols, config)

    try:
        cv_scores = cross_val_score(pipeline, x, y, cv=cv, scoring="r2", n_jobs=n_jobs)
    except Exception:
        return [], [], []

    pipeline.fit(x, y)
    train_r2 = float(r2_score(y, pipeline.predict(x)))

    metric_rows = [
        {
            "model": MODEL_KEY,
            "n_samples": len(x),
            "cv_folds": n_splits,
            "cv_r2_mean": float(np.mean(cv_scores)),
            "cv_r2_std": float(np.std(cv_scores)),
            "train_r2": train_r2,
        }
    ]

    gam_imp, gam_inter = extract_permutation_decomposition(
        pipeline,
        x,
        y,
        factors,
        repeats=config.gam_permutation_repeats,
        random_state=config.random_state,
    )
    importance_rows = [
        {"model": MODEL_KEY, "factor": factor, "importance": float(score)}
        for factor, score in gam_imp.items()
    ]
    interaction_rows = [{"model": MODEL_KEY, **item} for item in gam_inter]

    return metric_rows, importance_rows, interaction_rows
