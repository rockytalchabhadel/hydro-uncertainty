"""GAM Spline Ridge uncertainty quantification: CV R^2 and grouped permutation decomposition."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from hydro_uq.config import UQConfig
from hydro_uq.uq.nonlinear_common import (
    build_cv_splits,
    create_onehot,
    decompose_oof_predictions,
    prepare_unit_xy,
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
    x, y, cat_cols, num_cols = prepare_unit_xy(
        df_unit,
        target_col,
        factors,
        config.min_samples,
        include_year=config.include_year_feature,
    )
    if x is None or y is None:
        return [], [], []

    df_aligned = df_unit.loc[x.index]
    cv_splits, effective_cv, n_groups = build_cv_splits(
        df_aligned,
        cat_cols=cat_cols,
        cv_strategy=config.cv_strategy,
        requested_folds=config.cv_folds,
        random_state=config.random_state,
    )
    if not cv_splits:
        return [], [], []

    n_splits = len(cv_splits)
    y_oof = np.full(len(y), np.nan, dtype=float)
    cv_scores: List[float] = []
    train_scores: List[float] = []

    try:
        for train_idx, test_idx in cv_splits:
            fold_pipe = build_gam_spline_pipeline(cat_cols, num_cols, config)
            x_tr, y_tr = x.iloc[train_idx], y[train_idx]
            x_te, y_te = x.iloc[test_idx], y[test_idx]
            fold_pipe.fit(x_tr, y_tr)
            pred_te = fold_pipe.predict(x_te)
            y_oof[test_idx] = pred_te
            cv_scores.append(float(r2_score(y_te, pred_te)))
            train_scores.append(float(r2_score(y_tr, fold_pipe.predict(x_tr))))
    except Exception:
        return [], [], []

    metric_rows = [
        {
            "model": MODEL_KEY,
            "n_samples": len(x),
            "n_groups": n_groups,
            "cv_strategy": effective_cv,
            "cv_folds": n_splits,
            "cv_r2_mean": float(np.mean(cv_scores)),
            "cv_r2_std": float(np.std(cv_scores)),
            "train_r2": float(np.mean(train_scores)),
        }
    ]

    oof_main, oof_inter = decompose_oof_predictions(df_aligned, y_oof, cat_cols)
    importance_rows = [
        {"model": MODEL_KEY, "factor": factor, "importance": float(score)}
        for factor, score in oof_main.items()
    ]
    interaction_rows = [{"model": MODEL_KEY, **item} for item in oof_inter]

    return metric_rows, importance_rows, interaction_rows
