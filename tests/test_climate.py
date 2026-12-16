"""Unit tests for hydro_uq.climate (CMIP6 downloader and unified SWAT bias correction)."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hydro_uq.cli import build_parser, main as cli_main
from hydro_uq.data import detect_factor_columns, detect_q_columns, load_ensemble_data
from hydro_uq.swat_binder import SWATBinderConfig, bind_swat_outputs, parse_rch_file
from hydro_uq.climate.bias_correction import (
    BiasCorrectionConfig,
    load_config_file,
    parse_pcp_file,
    parse_sites_from_header,
    parse_tmp_file,
    run_bias_correction,
    write_config_template,
)
from hydro_uq.climate.cmip6_download import (
    CMIP6DownloadConfig,
    build_year_maps,
    download_cmip6_swat,
    format_pcp_value,
    format_tmax,
    format_tmin,
    get_features_with_retry,
    iter_year_dates,
    load_metadata_from_pcp,
    load_metadata_from_template,
    read_header,
)


def _write_swat_pcp(
    path: Path,
    start_year: int,
    end_year: int,
    values_fn,
    n_sites: int = 2,
    header_name: str = "pcp1.pcp",
) -> None:
    lati = "Lati  " + " ".join(f"{30.5 + i * 0.25:.2f}" for i in range(n_sites))
    lon = "Long  " + " ".join(f"{-96.2 - i * 0.25:.2f}" for i in range(n_sites))
    elev = "Elev  " + " ".join(f"{100 + i * 10}" for i in range(n_sites))
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"Station  {header_name}\n")
        handle.write(lati + "\n")
        handle.write(lon + "\n")
        handle.write(elev + "\n")
        for year in range(start_year, end_year + 1):
            dt = datetime(year, 1, 1)
            end = datetime(year, 12, 31)
            while dt <= end:
                doy = dt.timetuple().tm_yday
                vals = values_fn(dt, n_sites)
                line = f"{year:04d}{doy:03d}" + "".join(f"{v:05.1f}" for v in vals)
                handle.write(line + "\n")
                dt += timedelta(days=1)


def _write_swat_tmp(
    path: Path,
    start_year: int,
    end_year: int,
    values_fn,
    n_sites: int = 2,
    header_name: str = "tmp1.tmp",
) -> None:
    lati = "Lati  " + " ".join(f"{30.5 + i * 0.25:.2f}" for i in range(n_sites))
    lon = "Long  " + " ".join(f"{-96.2 - i * 0.25:.2f}" for i in range(n_sites))
    elev = "Elev  " + " ".join(f"{100 + i * 10}" for i in range(n_sites))
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"Station  {header_name}\n")
        handle.write(lati + "\n")
        handle.write(lon + "\n")
        handle.write(elev + "\n")
        for year in range(start_year, end_year + 1):
            dt = datetime(year, 1, 1)
            end = datetime(year, 12, 31)
            while dt <= end:
                doy = dt.timetuple().tm_yday
                pairs = values_fn(dt, n_sites)
                line = f"{year:04d}{doy:03d}" + "".join(
                    f"{tmax:05.1f}{tmin:05.1f}" for tmax, tmin in pairs
                )
                handle.write(line + "\n")
                dt += timedelta(days=1)


class _FakeEEFilter:
    @staticmethod
    def eq(key: str, val: str):
        return (key, val)


class _FakeEEGeometry:
    @staticmethod
    def Point(coords):
        return tuple(coords)


class _FakeEEFeature:
    def __init__(self, geom, props):
        self.geom = geom
        self.props = dict(props)

    def set(self, key: str, val):
        updated = dict(self.props)
        updated[key] = val
        return _FakeEEFeature(self.geom, updated)


class _FakeEEFeatureCollection:
    def __init__(self, features):
        self.features = list(features)

    def map(self, fn):
        return _FakeEEFeatureCollection([fn(f) for f in self.features])

    def flatten(self):
        flat = []
        for item in self.features:
            if isinstance(item, _FakeEEFeatureCollection):
                flat.extend(item.features)
            else:
                flat.append(item)
        return _FakeEEFeatureCollection(flat)

    def getInfo(self):
        return {"features": [{"properties": f.props} for f in self.features]}


class _FakeEEImage:
    def __init__(self, date_str: str, bands_data: dict[str, float]):
        self.date_str = date_str
        self.bands_data = dict(bands_data)

    def get(self, key: str):
        if key == "system:time_start":
            return self.date_str
        return None

    def sampleRegions(self, collection, properties, scale, geometries):
        out = []
        for feat in collection.features:
            site = feat.props["site"]
            props = {"site": site}
            for band, base_val in self.bands_data.items():
                props[band] = base_val + (site - 1) * (0.0001 if band == "pr" else 1.0)
            out.append(_FakeEEFeature(None, props))
        return _FakeEEFeatureCollection(out)


class _FakeEEImageCollection:
    def __init__(self, name: str, filters=None, bands=None, date_range=None):
        self.name = name
        self.filters = dict(filters or {})
        self.bands = list(bands) if bands is not None else ["pr", "tasmax", "tasmin"]
        self.date_range = date_range

    def filter(self, filt):
        k, v = filt
        new_filters = dict(self.filters)
        new_filters[k] = v
        return _FakeEEImageCollection(self.name, new_filters, self.bands, self.date_range)

    def filterDate(self, start, end):
        return _FakeEEImageCollection(self.name, self.filters, self.bands, (start.date_str, end.date_str))

    def select(self, bands):
        return _FakeEEImageCollection(self.name, self.filters, list(bands), self.date_range)

    def map(self, fn):
        start_str, end_str = self.date_range
        start_year = int(start_str[:4])
        start_month = int(start_str[5:7])
        # Verify half-open monthly interval ends at YYYY+1-01-01 for December
        if start_month == 12:
            assert end_str == f"{start_year + 1}-01-01", f"Expected Dec end {start_year + 1}-01-01, got {end_str}"
        else:
            assert end_str == f"{start_year}-{start_month + 1:02d}-01", f"Unexpected month end: {end_str}"

        scenario = self.filters.get("scenario", "historical")
        scenario_offset = 0.0 if scenario == "historical" else 2.0
        mapped = []
        if start_month == 1:
            days = (1, 2, 3)
        elif start_month == 12:
            days = (31,)
        else:
            days = ()
        for day in days:
            date_str = f"{start_year:04d}-{start_month:02d}-{day:02d}"
            all_vals = {
                "pr": (5.0 + (day if day <= 3 else 4)) / 86400.0,
                "tasmax": 273.15 + 15.0 + scenario_offset + (day if day <= 3 else 1),
                "tasmin": 273.15 - 2.5 + scenario_offset,
            }
            selected = {b: all_vals[b] for b in self.bands}
            mapped.append(fn(_FakeEEImage(date_str, selected)))
        return _FakeEEFeatureCollection(mapped)


class _FakeEEDate:
    def __init__(self, date_str: str):
        self.date_str = date_str

    def format(self, _fmt: str) -> str:
        return self.date_str


class _FakeEEModule:
    Filter = _FakeEEFilter
    Geometry = _FakeEEGeometry
    Feature = _FakeEEFeature
    FeatureCollection = _FakeEEFeatureCollection
    ImageCollection = _FakeEEImageCollection
    Date = _FakeEEDate

    @staticmethod
    def Initialize(project=None):
        return None

    @staticmethod
    def Authenticate():
        return None


class TestCMIP6Download(unittest.TestCase):
    def test_helpers_and_formatting(self) -> None:
        self.assertEqual(len(iter_year_dates(2020)), 366)
        self.assertEqual(len(iter_year_dates(2021)), 365)
        self.assertEqual(format_pcp_value(16.3), "016.3")
        self.assertEqual(format_tmax(17.2), "017.2")
        self.assertEqual(format_tmin(-2.5), "-02.5")
        self.assertEqual(format_tmin(2.5), "002.5")

        features = [
            {"properties": {"date": "2014-01-01", "site": 1, "pr": 0.0001}},
            {"properties": {"date": "2014-01-01", "site": "2", "pr": 0.0002}},
            {"properties": {"date": None, "site": 1, "pr": 0.0003}},
        ]
        ymap = build_year_maps(features, ["pr"])
        self.assertAlmostEqual(ymap["2014-01-01"][1]["pr"], 0.0001)
        self.assertAlmostEqual(ymap["2014-01-01"][2]["pr"], 0.0002)

    def test_mocked_cmip6_download_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tpl_pcp = tmp_path / "pcp1.pcp"
            tpl_tmp = tmp_path / "tmp1.tmp"
            out_dir = tmp_path / "GDDP_CMIP6_PCP_TMP"

            _write_swat_pcp(tpl_pcp, 2014, 2014, lambda _dt, n: [1.0] * n, n_sites=2)
            _write_swat_tmp(tpl_tmp, 2014, 2014, lambda _dt, n: [(20.0, 5.0)] * n, n_sites=2)

            meta = load_metadata_from_pcp(tpl_pcp)
            self.assertEqual(list(meta["site"]), [1, 2])
            hdr = read_header(tpl_pcp, "ACCESS-CM2_ssp245_pcp1.pcp")
            self.assertIn("ACCESS-CM2_ssp245_pcp1.pcp", hdr[0])

            cfg = CMIP6DownloadConfig(
                template_pcp=tpl_pcp,
                template_tmp=tpl_tmp,
                output_dir=out_dir,
                models=["ACCESS-CM2"],
                scenarios=["ssp245"],
                hist_start=2014,
                hist_end=2014,
                fut_start=2015,
                fut_end=2015,
                max_workers=1,
            )
            summary = download_cmip6_swat(cfg, ee_mod=_FakeEEModule())
            self.assertEqual(summary["succeeded_models"], 1)
            self.assertEqual(summary["failed_models"], [])

            pcp_out = out_dir / "ACCESS-CM2_ssp245_pcp1.pcp"
            tmp_out = out_dir / "ACCESS-CM2_ssp245_tmp1.tmp"
            self.assertTrue(pcp_out.exists())
            self.assertTrue(tmp_out.exists())

            pcp_df, pcp_hdr, _ = parse_pcp_file(pcp_out, num_sites=2)
            self.assertIn("ACCESS-CM2_ssp245_pcp1.pcp", pcp_hdr[0])
            self.assertEqual(len(pcp_df), 730)  # 2014 (365) + 2015 (365)
            # 2014-01-01 site 1: (5 + 1) mm/day = 6.0
            self.assertAlmostEqual(pcp_df.iloc[0]["pcp_1"], 6.0, places=1)
            # 2014-12-31 site 1: verify Dec 31 is captured (end = 2015-01-01) -> (5 + 4) = 9.0 mm/day
            dec31_pcp = pcp_df[(pcp_df["Year"] == 2014) & (pcp_df["Jday"] == 365)].iloc[0]
            self.assertAlmostEqual(dec31_pcp["pcp_1"], 9.0, places=1)

            tmp_df, tmp_hdr, _ = parse_tmp_file(tmp_out, num_sites=2)
            self.assertIn("ACCESS-CM2_ssp245_tmp1.tmp", tmp_hdr[0])
            self.assertEqual(len(tmp_df), 730)
            # 2014-01-01 site 1: tmax=16.0, tmin=-2.5
            self.assertAlmostEqual(tmp_df.iloc[0]["tmax_1"], 16.0, places=1)
            self.assertAlmostEqual(tmp_df.iloc[0]["tmin_1"], -2.5, places=1)
            # 2014-12-31 site 1: verify Dec 31 temperature is captured
            dec31_tmp = tmp_df[(tmp_df["Year"] == 2014) & (tmp_df["Jday"] == 365)].iloc[0]
            self.assertAlmostEqual(dec31_tmp["tmax_1"], 16.0, places=1)
            self.assertAlmostEqual(dec31_tmp["tmin_1"], -2.5, places=1)
            # 2015-01-01 (future scenario +2.0 C): tmax=18.0, tmin=-0.5
            row_2015 = tmp_df[(tmp_df["Year"] == 2015) & (tmp_df["Jday"] == 1)].iloc[0]
            self.assertAlmostEqual(row_2015["tmax_1"], 18.0, places=1)
            self.assertAlmostEqual(row_2015["tmin_1"], -0.5, places=1)

    def test_packed_header_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Packed Elev values (no spaces between 3-digit elevations) + 1-station header
            packed_pcp = tmp_path / "packed.pcp"
            packed_pcp.write_text(
                "Station pcp1.pcp\n"
                "Lati   30.50 30.75 31.00\n"
                "Long  -96.20-96.45-96.70\n"
                "Elev   010001100120\n",
                encoding="ascii",
            )
            meta = load_metadata_from_template(packed_pcp)
            self.assertEqual(list(meta["site"]), [1, 2, 3])
            self.assertEqual(list(meta["longitude"]), [-96.2, -96.45, -96.7])
            self.assertEqual(list(meta["elevation"]), [100.0, 110.0, 120.0])

            one_site = tmp_path / "one.pcp"
            one_site.write_text(
                "Station pcp1.pcp\n"
                "Lati   30.50\n"
                "Long  -96.20\n"
                "Elev   100\n",
                encoding="ascii",
            )
            meta1 = load_metadata_from_template(one_site)
            self.assertEqual(len(meta1), 1)
            self.assertAlmostEqual(meta1.iloc[0]["latitude"], 30.5)

        class _FlakyFC:
            def __init__(self) -> None:
                self.calls = 0

            def getInfo(self):
                self.calls += 1
                if self.calls < 3:
                    raise RuntimeError("Too many concurrent aggregations (429)")
                return {"features": [{"properties": {"date": "2014-12-31", "site": 1, "pr": 0.0}}]}

        flaky = _FlakyFC()
        feats = get_features_with_retry(flaky, retry_attempts=4, retry_base_delay_s=0.0)
        self.assertEqual(flaky.calls, 3)
        self.assertEqual(len(feats), 1)


class TestUnifiedBiasCorrection(unittest.TestCase):
    def test_single_and_multi_site_bias_correction_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            obs_pcp = tmp_path / "pcp1.pcp"
            obs_tmp = tmp_path / "tmp1.tmp"
            in_dir = tmp_path / "GDDP_CMIP6_PCP_TMP"
            in_dir.mkdir()
            mod_pcp = in_dir / "MODEL1_ssp245_pcp1.pcp"
            mod_tmp = in_dir / "MODEL1_ssp245_tmp1.tmp"

            # Synthetic 2-station daily data for ref years 2000-2001 + future year 2020
            def obs_pcp_vals(dt: datetime, n: int):
                base = 10.0 if dt.day % 2 == 0 else 0.0
                return [base + 2.0 * i + 0.5 * dt.month for i in range(n)]

            def mod_pcp_vals(dt: datetime, n: int):
                # Model is systematically 0.5x observed on wet days
                base = 5.0 if dt.day % 2 == 0 else 0.0
                return [base + 1.0 * i + 0.25 * dt.month for i in range(n)]

            def obs_tmp_vals(dt: datetime, n: int):
                season = 12.0 * np.sin(2.0 * np.pi * dt.month / 12.0)
                return [(22.0 + season + i, 10.0 + season + i) for i in range(n)]

            def mod_tmp_vals(dt: datetime, n: int):
                # Model has a -3.0 C cold bias
                season = 12.0 * np.sin(2.0 * np.pi * dt.month / 12.0)
                return [(19.0 + season + i, 7.0 + season + i) for i in range(n)]

            _write_swat_pcp(obs_pcp, 2000, 2001, obs_pcp_vals, n_sites=2)
            _write_swat_pcp(mod_pcp, 2000, 2002, mod_pcp_vals, n_sites=2)
            _write_swat_tmp(obs_tmp, 2000, 2001, obs_tmp_vals, n_sites=2)
            _write_swat_tmp(mod_tmp, 2000, 2002, mod_tmp_vals, n_sites=2)

            self.assertEqual(parse_sites_from_header(obs_pcp), 2)
            self.assertEqual(parse_sites_from_header(obs_tmp), 2)

            cfg = BiasCorrectionConfig(
                variable="both",
                method="all",
                input_dir=in_dir,
                obs_pcp=obs_pcp,
                obs_tmp=obs_tmp,
                ref_start=2000,
                ref_end=2001,
                num_quantiles=50,
                zero_threshold=0.1,
                auto_detect_sites=True,
            )
            outputs = run_bias_correction(cfg)
            self.assertEqual(set(outputs.keys()), {"monthly_ls", "pentad_ls", "qm", "eqm_lin"})
            for method, paths in outputs.items():
                self.assertEqual(len(paths), 2, f"Expected pcp+tmp outputs for {method}")
                for p in paths:
                    self.assertTrue(p.exists())

            # Verify monthly_ls removes the 0.5x precip bias and -3C temp bias on ref period
            obs_pcp_df, _, _ = parse_pcp_file(obs_pcp, num_sites=2)
            ls_pcp_df, _, _ = parse_pcp_file(tmp_path / "GDDP_CMIP6_PCP_TMP_corrected" / mod_pcp.name, num_sites=2)
            ls_pcp_ref = ls_pcp_df[ls_pcp_df["Year"] <= 2001]
            self.assertAlmostEqual(ls_pcp_ref["pcp_1"].mean(), obs_pcp_df["pcp_1"].mean(), places=1)

            obs_tmp_df, _, _ = parse_tmp_file(obs_tmp, num_sites=2)
            ls_tmp_df, _, _ = parse_tmp_file(tmp_path / "GDDP_CMIP6_PCP_TMP_corrected" / mod_tmp.name, num_sites=2)
            ls_tmp_ref = ls_tmp_df[ls_tmp_df["Year"] <= 2001]
            self.assertAlmostEqual(ls_tmp_ref["tmax_1"].mean(), obs_tmp_df["tmax_1"].mean(), places=1)
            self.assertAlmostEqual(ls_tmp_ref["tmin_2"].mean(), obs_tmp_df["tmin_2"].mean(), places=1)

            # Verify pentad_ls removes bias at pentad resolution
            pen_tmp_df, _, _ = parse_tmp_file(
                tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_pentad" / mod_tmp.name, num_sites=2
            )
            pen_tmp_ref = pen_tmp_df[pen_tmp_df["Year"] <= 2001]
            self.assertAlmostEqual(pen_tmp_ref["tmax_1"].mean(), obs_tmp_df["tmax_1"].mean(), places=1)

            # Verify QM produces non-negative precipitation and removes temp bias
            qm_pcp_df, _, _ = parse_pcp_file(
                tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_QM" / mod_pcp.name, num_sites=2
            )
            self.assertTrue((qm_pcp_df["pcp_1"] >= 0.0).all())
            qm_tmp_df, _, _ = parse_tmp_file(
                tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_QM" / mod_tmp.name, num_sites=2
            )
            qm_tmp_ref = qm_tmp_df[qm_tmp_df["Year"] <= 2001]
            self.assertAlmostEqual(qm_tmp_ref["tmax_1"].mean(), obs_tmp_df["tmax_1"].mean(), places=1)

            # Verify EQM-LIN produces non-negative precipitation and removes temp bias
            eqm_pcp_df, _, _ = parse_pcp_file(
                tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_EQMLIN" / mod_pcp.name, num_sites=2
            )
            self.assertTrue((eqm_pcp_df["pcp_1"] >= 0.0).all())
            eqm_tmp_df, _, _ = parse_tmp_file(
                tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_EQMLIN" / mod_tmp.name, num_sites=2
            )
            eqm_tmp_ref = eqm_tmp_df[eqm_tmp_df["Year"] <= 2001]
            self.assertAlmostEqual(eqm_tmp_ref["tmax_1"].mean(), obs_tmp_df["tmax_1"].mean(), places=1)

    def test_qm_wet_day_frequency_adjustment_and_eqmlin_extremes(self) -> None:
        """Verify QM/EQM-LIN eliminate GCM drizzle inflation and preserve future extremes."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            obs_pcp = tmp_path / "pcp1.pcp"
            obs_tmp = tmp_path / "tmp1.tmp"
            in_dir = tmp_path / "GDDP_CMIP6_PCP_TMP"
            in_dir.mkdir()
            mod_pcp = in_dir / "GCM_ssp585_pcp1.pcp"
            mod_tmp = in_dir / "GCM_ssp585_tmp1.tmp"

            rng = np.random.default_rng(123)
            obs_pcp_map = {}
            mod_pcp_map = {}
            obs_tmp_map = {}
            mod_tmp_map = {}
            for year in range(2000, 2007):
                dt = datetime(year, 1, 1)
                end = datetime(year, 12, 31)
                while dt <= end:
                    # Obs wet ~25% of days (mean ~4 mm/day); model drizzles ~60% of days (mean ~3.5 mm/day)
                    obs_p = float(rng.exponential(16.0)) if rng.random() < 0.25 else 0.0
                    mod_p = float(rng.exponential(5.8)) if rng.random() < 0.60 else 0.0
                    if year == 2006 and dt.month == 7 and dt.day == 15:
                        mod_p = 120.0  # Future extreme exceeding historical max
                    obs_pcp_map[dt] = [min(obs_p, 250.0)]
                    mod_pcp_map[dt] = [min(mod_p, 250.0)]

                    season = 10.0 * np.sin(2.0 * np.pi * dt.month / 12.0)
                    warming = 5.0 if year == 2006 else 0.0
                    otx = 22.0 + season + float(rng.normal(0, 2.0))
                    otn = 10.0 + season + float(rng.normal(0, 2.0))
                    obs_tmp_map[dt] = [(otx, otn)]
                    # Model +2C warm bias in ref + +5C warming in future year 2006
                    mod_tmp_map[dt] = [(otx + 2.0 + warming, otn + 2.0 + warming)]
                    dt += timedelta(days=1)

            _write_swat_pcp(obs_pcp, 2000, 2004, lambda dt, _n: obs_pcp_map[dt], n_sites=1)
            _write_swat_pcp(mod_pcp, 2000, 2006, lambda dt, _n: mod_pcp_map[dt], n_sites=1)
            _write_swat_tmp(obs_tmp, 2000, 2004, lambda dt, _n: obs_tmp_map[dt], n_sites=1)
            _write_swat_tmp(mod_tmp, 2000, 2006, lambda dt, _n: mod_tmp_map[dt], n_sites=1)

            # Check leap-year Dec 31 pentad assignment (2000 is leap year -> Jday 366 -> pentad 73)
            obs_df, _, _ = parse_pcp_file(obs_pcp, num_sites=1)
            dec31_leap = obs_df[(obs_df["Year"] == 2000) & (obs_df["Jday"] == 366)].iloc[0]
            self.assertEqual(int(dec31_leap["pentad"]), 73)

            obs_mean_pcp = float(obs_df["pcp_1"].mean())
            obs_wet_freq = float((obs_df["pcp_1"] >= 0.1).mean())
            obs_tmp_df, _, _ = parse_tmp_file(obs_tmp, num_sites=1)
            obs_max_tmax = float(obs_tmp_df["tmax_1"].max())

            for scope in ("monthly", "overall"):
                out_root = tmp_path / f"out_{scope}"
                for method in ("qm", "eqm_lin"):
                    cfg = BiasCorrectionConfig(
                        variable="both",
                        method=method,
                        input_dir=in_dir,
                        output_dir=out_root,
                        obs_pcp=obs_pcp,
                        obs_tmp=obs_tmp,
                        ref_start=2000,
                        ref_end=2004,
                        qm_scope=scope,
                        wet_day_freq_adjust=True,
                        tail_extrapolation="linear",
                        auto_detect_sites=True,
                    )
                    res = run_bias_correction(cfg)
                    pcp_out = [p for p in res[method] if p.suffix == ".pcp"][0]
                    tmp_out = [p for p in res[method] if p.suffix == ".tmp"][0]

                    p_df, _, _ = parse_pcp_file(pcp_out, num_sites=1)
                    p_ref = p_df[p_df["Year"] <= 2004]
                    # Wet-day frequency must closely match obs (~0.25), NOT model (~0.60)
                    mod_wet_freq = float((p_ref["pcp_1"] >= 0.1).mean())
                    self.assertLess(abs(mod_wet_freq - obs_wet_freq), 0.03)
                    # Historical mean precipitation must NOT suffer +100% drizzle inflation
                    self.assertLess(abs(float(p_ref["pcp_1"].mean()) - obs_mean_pcp) / obs_mean_pcp, 0.15)

                    # Future extreme temperature (+5C warming in 2006) must NOT be clamped to historical max
                    t_df, _, _ = parse_tmp_file(tmp_out, num_sites=1)
                    fut_max_tmax = float(t_df[t_df["Year"] == 2006]["tmax_1"].max())
                    self.assertGreater(fut_max_tmax, obs_max_tmax + 2.0)

    def test_single_site_parsing_and_config_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            obs_pcp = tmp_path / "pcp1.pcp"
            in_dir = tmp_path / "raw"
            in_dir.mkdir()
            mod_pcp = in_dir / "GCM_ssp585_pcp1.pcp"

            _write_swat_pcp(obs_pcp, 2000, 2000, lambda dt, _n: [4.0 + (dt.day % 3)], n_sites=1)
            _write_swat_pcp(mod_pcp, 2000, 2000, lambda dt, _n: [2.0 + 0.5 * (dt.day % 3)], n_sites=1)

            self.assertEqual(parse_sites_from_header(obs_pcp), 1)
            df1, _, cols = parse_pcp_file(obs_pcp, num_sites=1)
            self.assertEqual(cols, ["pcp_1"])
            self.assertEqual(len(df1), 366)

            # Test --write-config-template and --config through hydro-uq CLI
            cfg_path = tmp_path / "bias_config.json"
            cli_main(["bias-correct", "--write-config-template", str(cfg_path)])
            self.assertTrue(cfg_path.exists())
            loaded = load_config_file(cfg_path)
            self.assertEqual(loaded["variable"], "both")

            # Write custom config and run via CLI with --output-dir
            loaded["variable"] = "pcp"
            loaded["method"] = "monthly_ls"
            loaded["input_dir"] = str(in_dir)
            loaded["obs_files"]["pcp"] = str(obs_pcp)
            loaded["reference_period"] = {"start": 2000, "end": 2000}
            cfg_path.write_text(json.dumps(loaded), encoding="utf-8")

            custom_out = tmp_path / "custom_out"
            cli_main(["bias-correct", "--config", str(cfg_path), "--output-dir", str(custom_out)])
            out_file = custom_out / "raw_corrected" / mod_pcp.name
            self.assertTrue(out_file.exists())

            # Verify CLI parser registers download-cmip6 cleanly
            parser = build_parser()
            args = parser.parse_args(
                [
                    "download-cmip6",
                    "--models",
                    "ACCESS-CM2",
                    "--scenarios",
                    "ssp245",
                    "--skip-existing",
                ]
            )
            self.assertEqual(args.command, "download-cmip6")
            self.assertEqual(args.models, ["ACCESS-CM2"])
            self.assertTrue(args.skip_existing)


class TestSWATOutputBinder(unittest.TestCase):
    @staticmethod
    def _write_mock_rch(path: Path, days: int, reach_flows: dict[int, list[float]]) -> None:
        """Write a minimal SWAT .rch file with FLOW_OUTcms at token index 8."""
        lines = [
            "SWAT Rev. 681",
            "   RCH      GIS   MON     AREAkm2  FLOW_INcms  SED_INtons  ORG_N  NO3  FLOW_OUTcms",
        ]
        for day_idx in range(days):
            for rch_id, flows in reach_flows.items():
                q_out = flows[day_idx]
                # Tokens: [0]=REACH, [1]=rch, [2]=gis, [3]=mon, [4]=area, [5..7]=other, [8]=FLOW_OUTcms
                lines.append(
                    f"REACH    {rch_id:2d}      0     {day_idx + 1:3d}   100.0   1.0   2.0   3.0   {q_out:.3f}   0.0"
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")

    def test_bind_swat_outputs_and_load_into_uq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Place one file under output/<BC>/ and another directly under <BC>/
            f1 = tmp_path / "output" / "GDDP_CMIP6_PCP_TMP" / "HM0_ACCESS-CM2_ssp245.rch"
            f2 = tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_QM" / "HM1_GFDL-ESM4_ssp585.rch"
            f3 = tmp_path / "GDDP_CMIP6_PCP_TMP_corrected" / "CanESM5_ssp245.rch"
            f4 = tmp_path / "GDDP_CMIP6_PCP_TMP_corrected_EQMLIN" / "HM1_ACCESS-CM2_ssp585.rch"

            self._write_mock_rch(f1, 3, {1: [1.0, 2.0, 3.0], 8: [10.5, 11.5, 12.5]})
            self._write_mock_rch(f2, 3, {1: [4.0, 5.0, 6.0], 8: [20.0, 21.0, 22.0]})
            self._write_mock_rch(f3, 3, {1: [7.0, 8.0, 9.0], 8: [30.0, 31.0, 32.0]})
            self._write_mock_rch(f4, 3, {1: [2.0, 3.0, 4.0], 8: [15.0, 16.0, 17.0]})

            out_dir = tmp_path / "swat_binded_results"
            cli_main(
                [
                    "bind-swat",
                    "--reaches",
                    "8",
                    "--input-dir",
                    str(tmp_path),
                    "--output-dir",
                    str(out_dir),
                    "--start-date",
                    "1985-01-01",
                    "--csv-chunk-size",
                    "4",
                    "--max-workers",
                    "2",
                ]
            )

            pq_path = out_dir / "mega_data.parquet"
            csv_path = out_dir / "mega_data.csv"
            self.assertTrue(pq_path.exists())
            self.assertTrue(csv_path.exists())

            df_pq = pd.read_parquet(pq_path)
            df_csv = pd.read_csv(csv_path)
            self.assertEqual(len(df_pq), 12)
            self.assertEqual(len(df_csv), 12)
            self.assertEqual(list(df_pq.columns), ["Q8", "date", "BC", "HM", "CM", "SSP"])
            self.assertEqual(set(df_pq["BC"]), {"NEX-GDDP-CMIP6", "LS_monthly", "QM", "EQM_LIN"})
            self.assertEqual(set(df_pq["CM"]), {"ACCESS-CM2", "GFDL-ESM4", "CanESM5"})
            self.assertEqual(set(df_pq["SSP"]), {"ssp245", "ssp585"})
            self.assertEqual(set(df_pq["HM"]), {"HM0", "HM1", ""})

            # Directly consumable by hydro_uq.data.load_ensemble_data (normalizes single Q8 -> Q)
            uq_df = load_ensemble_data(pq_path)
            self.assertEqual(detect_q_columns(uq_df), ["Q"])
            self.assertEqual(detect_factor_columns(uq_df), ["SSP", "CM", "BC", "HM"])

            # Verify multi-reach extraction and --no-csv option
            out_dir_multi = tmp_path / "multi_out"
            res = bind_swat_outputs(
                SWATBinderConfig(
                    reaches=[1, 8],
                    input_dir=tmp_path,
                    output_dir=out_dir_multi,
                    write_csv=False,
                    max_workers=1,
                )
            )
            self.assertIsNone(res["csv"])
            self.assertFalse((out_dir_multi / "mega_data.csv").exists())
            df_multi = pd.read_parquet(res["parquet"])
            self.assertIn("Q1", df_multi.columns)
            self.assertIn("Q8", df_multi.columns)
            self.assertEqual(len(df_multi), 12)


if __name__ == "__main__":
    unittest.main()
