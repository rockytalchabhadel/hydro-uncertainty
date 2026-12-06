"""Hierarchical (Functional ANOVA / HDMR) variance-based uncertainty decomposition."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from hydro_uq.config import MONTH_LABELS
from hydro_uq.data import scale_unit_spec


def _weighted_var(values: np.ndarray, weights: np.ndarray) -> float:
    """Population weighted variance."""
    vals = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return 0.0
    mean = float(np.sum(w * vals) / wsum)
    return float(np.sum(w * (vals - mean) ** 2) / wsum)


def hierarchical_variance_decomposition(
    df: pd.DataFrame,
    q_col: str,
    factors: Sequence[str],
    max_interaction_order: int = 4,
) -> Dict[str, float]:
    """Compute weighted variance-based uncertainty contributions (Sobol/HDMR style).

    Decomposes total variance into main effects and up to ``max_interaction_order``-way
    interactions via inclusion-exclusion on conditional expectation variances:
        V_A   = Var(E[Y | A])
        V_A:B = Var(E[Y | A, B]) - V_A - V_B
        V_u   = Var(E[Y | u]) - sum_{v proper subset of u} V_v

    All terms are normalized by total variance Var(Y); ``Residual`` captures any
    unexplained within-cell variance (e.g., interannual variability).
    """
    present_factors = [f for f in factors if f in df.columns]
    zero = {f: 0.0 for f in present_factors}
    zero["Residual"] = 0.0
    if df.empty or q_col not in df.columns or not present_factors:
        return zero

    work = df[[q_col] + present_factors].dropna(subset=[q_col])
    if work.empty:
        return zero

    total_var = float(np.var(work[q_col].to_numpy(dtype=float), ddof=0))
    if total_var <= 0.0:
        return zero

    max_order = min(len(present_factors), max_interaction_order)
    subset_var: Dict[Tuple[str, ...], float] = {}
    for r in range(1, max_order + 1):
        for combo in combinations(present_factors, r):
            grouped = work.groupby(list(combo), dropna=False, observed=True)[q_col].agg(["mean", "count"])
            subset_var[combo] = _weighted_var(grouped["mean"].to_numpy(), grouped["count"].to_numpy())

    effect_var: Dict[Tuple[str, ...], float] = {}
    for r in range(1, max_order + 1):
        for combo in combinations(present_factors, r):
            val = subset_var[combo]
            for sub_r in range(1, r):
                for sub in combinations(combo, sub_r):
                    val -= effect_var[sub]
            effect_var[combo] = max(0.0, val)

    fracs = {":".join(combo): max(0.0, v / total_var) for combo, v in effect_var.items()}
    fracs["Residual"] = max(0.0, 1.0 - sum(fracs.values()))
    return fracs


def _temporal_label(scale_name: str, unit_value) -> str:
    if scale_name in ("monthly_mean", "monthly_max"):
        idx = int(unit_value) - 1
        return MONTH_LABELS[idx] if 0 <= idx < 12 else str(unit_value)
    if scale_name == "doy":
        return f"Day {int(unit_value)}"
    return str(unit_value)


def _compute_unit_rows(task) -> List[Dict]:
    scale_name, temporal_unit, temporal_label, q_var, df_unit, factors = task
    uncert = hierarchical_variance_decomposition(df_unit, q_var, factors)
    explained_total = sum(v for k, v in uncert.items() if k != "Residual")

    rows: List[Dict] = []
    for effect, frac in uncert.items():
        rows.append(
            {
                "scale": scale_name,
                "temporal_unit": temporal_unit,
                "temporal_label": temporal_label,
                "Q": q_var,
                "effect": effect,
                "sum_sq": np.nan,
                "frac_of_total": frac,
                "frac_of_explained": (
                    frac / explained_total if (effect != "Residual" and explained_total > 0) else np.nan
                ),
            }
        )
    return rows


def run_hierarchical_uq(
    aggregations: Dict[str, pd.DataFrame],
    factors: Sequence[str],
    q_vars: Sequence[str],
    n_jobs: int = 1,
    max_units_per_scale: Optional[int] = None,
) -> pd.DataFrame:
    """Run hierarchical variance decomposition across all provided temporal scales."""
    tasks = []
    factors_list = list(factors)

    for scale_name, df_scale in aggregations.items():
        unit_col, unit_values = scale_unit_spec(scale_name, df_scale)
        if max_units_per_scale is not None:
            unit_values = unit_values[: max(0, max_units_per_scale)]

        grouped_units = {u: grp for u, grp in df_scale.groupby(unit_col, sort=False)}
        for q_var in q_vars:
            if q_var not in df_scale.columns:
                continue
            keep_cols = [q_var] + [f for f in factors_list if f in df_scale.columns]
            for unit_val in unit_values:
                df_unit = grouped_units.get(unit_val)
                if df_unit is None or df_unit.empty:
                    continue
                label = _temporal_label(scale_name, unit_val)
                tasks.append((scale_name, unit_val, label, q_var, df_unit[keep_cols], factors_list))

    if not tasks:
        return pd.DataFrame(
            columns=[
                "scale", "temporal_unit", "temporal_label", "Q",
                "effect", "sum_sq", "frac_of_total", "frac_of_explained",
            ]
        )

    all_rows: List[Dict] = []
    if n_jobs <= 1 or len(tasks) < 4:
        for task in tasks:
            all_rows.extend(_compute_unit_rows(task))
    else:
        chunksize = max(1, len(tasks) // (n_jobs * 4))
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for rows in executor.map(_compute_unit_rows, tasks, chunksize=chunksize):
                all_rows.extend(rows)

    return pd.DataFrame(all_rows)
