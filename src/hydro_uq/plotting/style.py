"""Shared plotting helpers, file discovery, and effect palette utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns

from hydro_uq.config import (
    CANONICAL_Q_COL,
    EFFECT_COLORS,
    EFFECT_DISPLAY_LABELS,
    FACTOR_DISPLAY_ORDER,
)


def configure_theme(font_size: Optional[int] = None) -> None:
    """Apply consistent publication styling."""
    sns.set_theme()
    sns.set_style("ticks")
    if font_size is not None:
        plt.rcParams.update({"font.size": font_size})


def canonicalize_effect_label(effect: str) -> str:
    """Sort interaction factor names consistently by FACTOR_DISPLAY_ORDER."""
    if not isinstance(effect, str) or ":" not in effect:
        return effect
    parts = [part.strip() for part in effect.split(":") if part.strip()]
    order_map = {name: idx for idx, name in enumerate(FACTOR_DISPLAY_ORDER)}
    parts = sorted(parts, key=lambda name: (order_map.get(name, 999), name))
    return ":".join(parts)


def build_effect_colors(effects: Iterable[str]) -> Dict[str, str]:
    """Return a color mapping covering all main effects and interaction buckets."""
    colors = dict(EFFECT_COLORS)
    for effect in effects:
        if effect in colors:
            continue
        if ":" in effect:
            parts = [p.strip() for p in effect.split(":")]
            part_colors = [colors[p] for p in parts if p in colors]
            if part_colors:
                rgb = np.array([mcolors.to_rgb(c) for c in part_colors], dtype=float)
                colors[effect] = mcolors.to_hex(np.mean(rgb, axis=0))
                continue
        colors[effect] = "#777777"
    return colors


def effect_display_label(effect: str) -> str:
    return EFFECT_DISPLAY_LABELS.get(effect, effect)


def resolve_first_existing(directory: Path, candidates: List[str]) -> Optional[Path]:
    """Return the first existing file among candidate names inside directory."""
    for name in candidates:
        p = directory / name
        if p.exists():
            return p
    return None


def load_csv_safe(path: Optional[Path]) -> pd.DataFrame:
    """Read a CSV if it exists and is non-empty, otherwise return an empty DataFrame."""
    if path is None or not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def normalize_model_key(series: pd.Series) -> pd.Series:
    """Map legacy 'gam_spline_ridge' to canonical 'gam_spline' for seamless compatibility."""
    return series.astype(str).replace({"gam_spline_ridge": "gam_spline"})


def normalize_uq_q_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a single subbasin Q* identifier (e.g. 'Q11') in UQ tables to canonical 'Q'."""
    if df.empty or "Q" not in df.columns:
        return df
    unique_q = df["Q"].dropna().astype(str).unique()
    if len(unique_q) == 1 and unique_q[0].startswith("Q") and unique_q[0] != CANONICAL_Q_COL:
        out = df.copy()
        out["Q"] = CANONICAL_Q_COL
        return out
    return df


def build_effect_order(dataframes: List[pd.DataFrame]) -> Tuple[List[str], List[str], List[str]]:
    """Build ordered (effects, display_labels, colors) across one or more UQ tables."""
    present_effects: set[str] = set()
    for df in dataframes:
        if not df.empty and "effect" in df.columns:
            present_effects.update(df["effect"].dropna().astype(str).unique())

    bc_effect = "BC" if "BC" in present_effects else ("scenario" if "scenario" in present_effects else None)
    effect_order = [
        e for e in ["HM", "CM", bc_effect, "SSP"]
        if e is not None and e in present_effects
    ]

    # Collect interaction orders from either raw colon-separated names or pre-bucketed names
    orders: set[int] = set()
    for e in present_effects:
        if ":" in e:
            orders.add(e.count(":") + 1)
        elif e.startswith("Combination (") and "-way)" in e:
            try:
                orders.add(int(e.split("(")[1].split("-way")[0]))
            except ValueError:
                pass

    for order in sorted(orders):
        effect_order.append(f"Combination ({order}-way)")

    color_map = build_effect_colors(effect_order)
    labels = [effect_display_label(e) for e in effect_order]
    colors = [color_map[e] for e in effect_order]
    return effect_order, labels, colors
