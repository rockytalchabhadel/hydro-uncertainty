"""End-to-end hydrologic projection Uncertainty Quantification & Plotting pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from hydro_uq.config import PlotConfig, UQConfig
from hydro_uq.data import load_ensemble_data
from hydro_uq.plotting.runner import run_plotting_pipeline
from hydro_uq.uq.runner import run_uq_pipeline


def run_full_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    uq_config: Optional[UQConfig] = None,
    plot_config: Optional[PlotConfig] = None,
    skip_uq: bool = False,
    skip_plots: bool = False,
) -> Dict[str, object]:
    """Run the full connected pipeline from a combined ensemble Parquet/CSV file.

    Loads the combined ensemble file once in memory and feeds it to:
      1. Uncertainty Quantification (Hierarchical, Random Forest, GAM Spline) -> <output_dir>/uq/
      2. Plotting (UQ summary + temporal comparisons + hydrologic projections) -> <output_dir>/figures/
    """
    uq_cfg = uq_config or UQConfig()
    plot_cfg = plot_config or PlotConfig()

    out_root = Path(output_dir)
    uq_dir = out_root / "uq"
    fig_dir = out_root / "figures"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Hydrologic Projections: Uncertainty Quantification & Plotting Pipeline")
    print("=" * 72)
    print(f"Input file : {input_path}")
    print(f"Output dir : {out_root.resolve()}")

    print("\n[Step 0] Loading combined ensemble dataset once...")
    df = load_ensemble_data(input_path, q_vars=uq_cfg.q_vars)
    q_source_map = df.attrs.get("q_source_map", {})
    q_desc = ", ".join(
        f"{orig} -> {canon}" if orig != canon else canon
        for canon, orig in q_source_map.items()
    )
    print(f"  Loaded {len(df):,} rows | Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    if q_desc:
        print(f"  Flow column(s): {q_desc}")

    uq_outputs: Dict[str, Path] = {}
    plot_outputs: Dict[str, List[Path]] = {}

    if not skip_uq:
        print("\n" + "-" * 72)
        print("[Step 1/2] Uncertainty Quantification")
        print("-" * 72)
        uq_outputs = run_uq_pipeline(df=df, output_dir=uq_dir, config=uq_cfg)
    else:
        print("\n[Step 1/2] Skipping Uncertainty Quantification (--skip-uq).")

    if not skip_plots:
        print("\n" + "-" * 72)
        print("[Step 2/2] Plotting (UQ Comparisons & Hydrologic Projections)")
        print("-" * 72)
        plot_outputs = run_plotting_pipeline(
            output_dir=fig_dir,
            config=plot_cfg,
            df=df,
            uq_dir=uq_dir if uq_dir.exists() else None,
            q_vars=uq_cfg.q_vars,
        )
    else:
        print("\n[Step 2/2] Skipping Plotting (--skip-plots).")

    print("\n" + "=" * 72)
    print(f"Pipeline complete! Results written to: {out_root.resolve()}")
    print("=" * 72)

    return {"uq": uq_outputs, "figures": plot_outputs}
