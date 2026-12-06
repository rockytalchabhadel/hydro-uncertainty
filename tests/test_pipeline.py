"""End-to-end tests for hydro_uq uncertainty quantification and plotting pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hydro_uq.cli import _parse_station_names
from hydro_uq.config import PlotConfig, UQConfig
from hydro_uq.data import (
    aggregate_temporal_scales,
    detect_factor_columns,
    detect_q_columns,
    load_ensemble_data,
    resolve_station_label,
)
from hydro_uq.pipeline import run_full_pipeline
from hydro_uq.plotting.distributions import plot_multi_area_distributions
from hydro_uq.uq.hierarchical import hierarchical_variance_decomposition
from hydro_uq.uq.nonlinear_common import build_cv_splits, prepare_unit_xy


def _build_synthetic_parquet(path: Path, q_col: str = "Q1", seed: int = 42) -> Path:
    """Create a realistic synthetic multi-model ensemble Parquet file covering 1985-2090."""
    rng = np.random.default_rng(seed)
    # Sample 4 representative days per month across historical + future periods for fast tests
    years = [1986, 1995, 2005, 2014, 2020, 2035, 2045, 2055, 2065, 2075, 2085]
    dates = []
    for yr in years:
        for m in range(1, 13):
            for d in (5, 15, 25):
                dates.append(pd.Timestamp(year=yr, month=m, day=d))

    ssps = ["ssp245", "ssp585"]
    cms = ["CM1", "CM2", "CM3"]
    bcs = ["NEX-GDDP-CMIP6", "LS_monthly", "LS_pentad", "QM"]
    hms = ["HM0", "HM1"]

    ssp_eff = {"ssp245": 0.0, "ssp585": 12.0}
    cm_eff = {"CM1": -8.0, "CM2": 0.0, "CM3": 10.0}
    bc_eff = {"NEX-GDDP-CMIP6": 0.0, "LS_monthly": 4.0, "LS_pentad": -3.0, "QM": 7.0}
    hm_eff = {"HM0": -2.0, "HM1": 2.0}

    rows = []
    for ssp in ssps:
        for cm in cms:
            for bc in bcs:
                for hm in hms:
                    dt_index = pd.DatetimeIndex(dates)
                    seasonal = 20.0 * np.sin(2.0 * np.pi * dt_index.month / 12.0) + 50.0
                    trend = np.where(dt_index.year > 2014, (dt_index.year - 2014) * (0.25 if ssp == "ssp585" else 0.1), 0.0)
                    interaction = 0.25 * ssp_eff[ssp] * (cm_eff[cm] / 10.0)
                    noise = rng.normal(0.0, 5.0, size=len(dates))
                    q_vals = np.maximum(
                        1.0,
                        seasonal + trend + ssp_eff[ssp] + cm_eff[cm] + bc_eff[bc] + hm_eff[hm] + interaction + noise,
                    )
                    rows.append(
                        pd.DataFrame(
                            {
                                "date": dt_index,
                                "SSP": ssp,
                                "CM": cm,
                                "BC": bc,
                                "HM": hm,
                                q_col: q_vals,
                            }
                        )
                    )

    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(path, index=False)
    return path


class TestHydroUQPipeline(unittest.TestCase):
    def test_hierarchical_decomposition_properties(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = _build_synthetic_parquet(Path(tmp) / "mega_data.parquet")
            df = load_ensemble_data(pq_path)
            factors = detect_factor_columns(df)
            self.assertEqual(factors, ["SSP", "CM", "BC", "HM"])
            self.assertEqual(detect_q_columns(df), ["Q"])
            self.assertEqual(detect_q_columns(df, requested=["Q1"]), ["Q"])
            self.assertEqual(df.attrs.get("q_source_map"), {"Q": "Q1"})

            aggs = aggregate_temporal_scales(df, factors, ["Q"], scales=["monthly_mean", "monthly_max"])
            m_mean = aggs["monthly_mean"]
            m_max = aggs["monthly_max"]

            # Mean and max aggregations must be genuinely distinct
            self.assertFalse(np.allclose(m_mean["Q"].to_numpy(), m_max["Q"].to_numpy()))

            jan_df = m_mean[m_mean["month"] == 1]
            fracs = hierarchical_variance_decomposition(jan_df, "Q", factors)
            self.assertAlmostEqual(sum(fracs.values()), 1.0, places=6)
            for val in fracs.values():
                self.assertGreaterEqual(val, 0.0)
            self.assertIn("Residual", fracs)
            self.assertIn("SSP:CM", fracs)

    def test_csv_and_multi_q_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Single subbasin Q column in CSV (e.g., Q42) should normalize to 'Q'
            csv_path = tmp_path / "basin.csv"
            pd.DataFrame(
                {
                    "date": ["2020-01-01", "2020-01-02"],
                    "SSP": ["ssp245", "ssp585"],
                    "CM": ["CM1", "CM1"],
                    "BC": ["QM", "QM"],
                    "HM": ["HM0", "HM0"],
                    "Q42": [10.0, 20.0],
                }
            ).to_csv(csv_path, index=False)

            df_csv = load_ensemble_data(csv_path)
            self.assertIn("Q", df_csv.columns)
            self.assertNotIn("Q42", df_csv.columns)
            self.assertEqual(df_csv.attrs.get("q_source_map"), {"Q": "Q42"})
            self.assertEqual(detect_q_columns(df_csv, requested=["Q42"]), ["Q"])
            self.assertEqual(
                resolve_station_label("Q", _parse_station_names(["My River"]), df_csv.attrs.get("q_source_map")),
                "My River",
            )
            self.assertEqual(
                resolve_station_label("Q", _parse_station_names(["Q42=Subbasin 42"]), df_csv.attrs.get("q_source_map")),
                "Subbasin 42",
            )

            # Multi-Q file keeps distinct names unless a single Q column is requested
            multi_path = tmp_path / "multi.csv"
            pd.DataFrame(
                {
                    "date": ["2020-01-01", "2020-01-02"],
                    "SSP": ["ssp245", "ssp585"],
                    "Q1": [5.0, 6.0],
                    "Q11": [15.0, 16.0],
                }
            ).to_csv(multi_path, index=False)

            df_all = load_ensemble_data(multi_path)
            self.assertEqual(detect_q_columns(df_all), ["Q1", "Q11"])

            df_one = load_ensemble_data(multi_path, q_vars=["Q11"])
            self.assertEqual(detect_q_columns(df_one), ["Q"])
            self.assertEqual(df_one.attrs.get("q_source_map"), {"Q": "Q11"})

    def test_grouped_cv_prevents_trajectory_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = _build_synthetic_parquet(Path(tmp) / "mega_data.parquet", q_col="Q11")
            df = load_ensemble_data(pq_path)
            factors = detect_factor_columns(df)
            aggs = aggregate_temporal_scales(
                df, factors, ["Q"], scales=["monthly_mean", "annual_mean"], start_year=2015
            )

            jan_df = aggs["monthly_mean"][aggs["monthly_mean"]["month"] == 1].reset_index(drop=True)

            # Default prepare_unit_xy excludes 'year' to match Hierarchical ANOVA factor space
            x_default, y_default, cat_cols, num_cols = prepare_unit_xy(jan_df, "Q", factors, 12)
            self.assertEqual(cat_cols, factors)
            self.assertEqual(num_cols, [])
            self.assertNotIn("year", x_default.columns)

            # Opt-in include_year=True restores 'year' as a numeric feature on multi-year scales
            x_yr, _, _, num_cols_yr = prepare_unit_xy(jan_df, "Q", factors, 12, include_year=True)
            self.assertEqual(num_cols_yr, ["year"])
            self.assertIn("year", x_yr.columns)

            df_aligned = jan_df.loc[x_default.index]

            # 1. Trajectory-grouped CV: zero (SSP, CM, BC, HM) overlap across train/test
            splits, eff, n_groups = build_cv_splits(df_aligned, factors, "trajectory", requested_folds=5, random_state=42)
            self.assertEqual(eff, "trajectory")
            self.assertEqual(n_groups, 48)
            self.assertEqual(len(splits), 5)
            traj_keys = df_aligned[factors].astype(str).agg("|".join, axis=1).to_numpy()
            for tr, te in splits:
                self.assertTrue(set(traj_keys[tr]).isdisjoint(set(traj_keys[te])))

            # 2. Forcing-grouped CV: zero (SSP, CM, BC) overlap across train/test
            f_splits, f_eff, f_groups = build_cv_splits(df_aligned, factors, "forcing", requested_folds=5, random_state=42)
            self.assertEqual(f_eff, "forcing")
            self.assertEqual(f_groups, 24)
            forcing_keys = df_aligned[["SSP", "CM", "BC"]].astype(str).agg("|".join, axis=1).to_numpy()
            for tr, te in f_splits:
                self.assertTrue(set(forcing_keys[tr]).isdisjoint(set(forcing_keys[te])))

            # 3. Climate-grouped CV: zero (SSP, CM) overlap across train/test
            c_splits, c_eff, c_groups = build_cv_splits(df_aligned, factors, "climate", requested_folds=3, random_state=42)
            self.assertEqual(c_eff, "climate")
            self.assertEqual(c_groups, 6)
            clim_keys = df_aligned[["SSP", "CM"]].astype(str).agg("|".join, axis=1).to_numpy()
            for tr, te in c_splits:
                self.assertTrue(set(clim_keys[tr]).isdisjoint(set(clim_keys[te])))

            # 4. Year-block CV: zero year overlap on monthly scale; falls back to trajectory on single-year scale
            y_splits, y_eff, _ = build_cv_splits(df_aligned, factors, "year_block", requested_folds=3, random_state=42)
            self.assertEqual(y_eff, "year_block")
            years = df_aligned["year"].to_numpy()
            for tr, te in y_splits:
                self.assertTrue(set(years[tr]).isdisjoint(set(years[te])))

            ann_df = aggs["annual_mean"][aggs["annual_mean"]["year"] == 2035].reset_index(drop=True)
            _, ann_eff, _ = build_cv_splits(ann_df, factors, "year_block", requested_folds=3, random_state=42)
            self.assertEqual(ann_eff, "trajectory")

    def test_full_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pq_path = _build_synthetic_parquet(tmp_path / "mega_data.parquet", q_col="Q11")
            out_dir = tmp_path / "results"

            uq_cfg = UQConfig(
                methods=["hierarchical", "random_forest", "gam_spline"],
                scales=["monthly_mean", "monthly_max", "seasonal_mean", "annual_mean", "doy"],
                min_samples=12,
                cv_folds=3,
                max_units_per_scale=4,
                n_jobs=1,
                rf_n_estimators=25,
                compute_shap=True,
                shap_sample_size=30,
                gam_permutation_repeats=2,
            )
            plot_cfg = PlotConfig(
                plot_groups=["uq", "projections", "monthly", "distributions", "fdc"],
                station_names={"Q11": "Synthetic Basin"},
                dpi=100,
                uq_dpi=100,
            )

            outputs = run_full_pipeline(
                input_path=pq_path,
                output_dir=out_dir,
                uq_config=uq_cfg,
                plot_config=plot_cfg,
            )

            # Verify all UQ CSV outputs exist and are non-empty
            uq_dir = out_dir / "uq"
            for fname in [
                "hierarchical_uncertainty_all_scales.csv",
                "nonlinear_model_cv_by_unit.csv",
                "nonlinear_model_cv_summary.csv",
                "nonlinear_importance_by_unit.csv",
                "nonlinear_interactions_by_unit.csv",
            ]:
                fpath = uq_dir / fname
                self.assertTrue(fpath.exists(), f"Missing {fname}")
                df_csv = pd.read_csv(fpath)
                self.assertGreater(len(df_csv), 0, f"Empty {fname}")
                self.assertEqual(set(df_csv["Q"].unique()), {"Q"}, f"Expected canonical 'Q' in {fname}")

            # Verify both RF and GAM Spline appear in CV summary and record trajectory CV
            cv_unit = pd.read_csv(uq_dir / "nonlinear_model_cv_by_unit.csv")
            self.assertEqual(set(cv_unit["cv_strategy"].unique()), {"trajectory"})
            cv_sum = pd.read_csv(uq_dir / "nonlinear_model_cv_summary.csv")
            self.assertEqual(set(cv_sum["model"].unique()), {"random_forest", "gam_spline"})

            # Verify UQ plots generated
            uq_fig_dir = out_dir / "figures" / "uq"
            self.assertTrue((uq_fig_dir / "summary_comparison.png").exists())
            self.assertTrue((uq_fig_dir / "comparison_Monthly_mean.png").exists())
            self.assertTrue((uq_fig_dir / "comparison_Seasonal_mean.png").exists())
            self.assertTrue((uq_fig_dir / "comparison_Annual_mean.png").exists())
            self.assertTrue((uq_fig_dir / "comparison_DOY_mean.png").exists())

            # Verify hydrologic projection plots use canonical 'Q' in filenames (not 'Q11')
            proj_fig_dir = out_dir / "figures" / "projections"
            for expected in [
                "Q_q99_ssp_comparison.png",
                "Q_q99_bc_breakdown.png",
                "Q_max_ssp_comparison.png",
                "Monthly_median_Q.png",
                "Monthly_max_Q.png",
                "Percentiles_CDF_comparison.png",
                "Flow_duration_curve_Q.png",
            ]:
                self.assertTrue((proj_fig_dir / expected).exists(), f"Missing plot {expected}")
            for png in (out_dir / "figures").rglob("*.png"):
                self.assertNotIn("Q11", png.name, f"Unexpected subbasin ID in filename: {png.name}")

            self.assertIn("uq", outputs["figures"])
            self.assertIn("projections", outputs["figures"])

    def test_multi_area_distributions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            a1 = _build_synthetic_parquet(tmp_path / "a1.parquet", q_col="Q1", seed=1)
            a2 = _build_synthetic_parquet(tmp_path / "a2.parquet", q_col="Q8", seed=2)
            out_dir = tmp_path / "multi"
            saved = plot_multi_area_distributions(
                {"Basin A": a1, "Basin B": a2}, output_dir=out_dir, dpi=100
            )
            self.assertEqual(len(saved), 2)
            for p in saved:
                self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
