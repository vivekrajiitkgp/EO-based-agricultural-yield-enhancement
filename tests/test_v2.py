"""Offline checks of the v2 estimation core. They test the arithmetic and
the statistical behaviour on synthetic data; they say nothing about the
empirical results."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("AGRI_INNER_THREADS", "1")


class InferenceTests(unittest.TestCase):
    def test_theta_and_cluster_se_match_sandwich(self):
        from dml.inference import plr_theta, clustered_se
        rng = np.random.default_rng(0)
        n, G = 600, 30
        g = rng.integers(0, G, n)
        v = rng.standard_normal(n) + rng.standard_normal(G)[g]
        u = 0.7 * v + rng.standard_normal(n) + rng.standard_normal(G)[g]
        th = plr_theta(u, v)
        self.assertAlmostEqual(th, float(np.sum(u * v) / np.sum(v * v)))
        se, GG = clustered_se(u, v, th, g)
        # explicit sandwich
        e = u - th * v
        meat = sum((v[g == k] * e[g == k]).sum() ** 2 for k in range(G))
        bread = np.sum(v * v)
        se_ref = np.sqrt(meat / bread ** 2 * G / (G - 1))
        self.assertEqual(GG, G)
        self.assertAlmostEqual(se, se_ref, places=10)

    def test_repeated_aggregation(self):
        from dml.inference import aggregate_repeats
        th, se = aggregate_repeats([1.0, 1.2, 0.8], [0.1, 0.1, 0.1])
        self.assertAlmostEqual(th, 1.0)
        self.assertAlmostEqual(se, np.sqrt(np.median([0.01, 0.05, 0.05])))

    def test_wild_bootstrap_null_rejection_rate(self):
        from dml.inference import wild_cluster_bootstrap_p
        rng = np.random.default_rng(1)
        rej = 0
        for r in range(60):
            g = np.repeat(np.arange(25), 20)
            v = rng.standard_normal(500) + rng.standard_normal(25)[g]
            u = rng.standard_normal(500) + rng.standard_normal(25)[g]
            p, _, _ = wild_cluster_bootstrap_p(u, v, g, B=299, seed=r)
            rej += p < 0.05
        self.assertLess(rej / 60, 0.17)

    def test_permutation_null_centred(self):
        from dml.inference import permutation_null
        rng = np.random.default_rng(2)
        t = rng.standard_normal(800)
        u = 0.5 * t + rng.standard_normal(800)
        null = permutation_null(u, t, groups=np.repeat([0, 1], 400), B=300)
        self.assertLess(abs(null.mean()), 0.05)
        self.assertGreater(np.mean(np.abs(null) >= 0.5), -1)  # runs
        self.assertLess(np.mean(np.abs(null) >= 0.4), 0.01)


class SensitivityTests(unittest.TestCase):
    def test_robustness_value_formula(self):
        from dml.sensitivity import robustness_values, bias_bound
        rng = np.random.default_rng(3)
        v = rng.standard_normal(5000)
        u = 0.2 * v + rng.standard_normal(5000)
        th = float(np.sum(u * v) / np.sum(v * v))
        rv = robustness_values(th, u, v, se=0.0, q=1.0)
        r = rv["rv_q"]
        # a confounder with R2 = r on both sides explains the estimate away
        b = bias_bound(rv["sd_eps"], rv["sd_v"], r, r)
        self.assertAlmostEqual(b, abs(th), places=6)
        self.assertLessEqual(rv["rv_q_alpha"], r)

    def test_evalue(self):
        from dml.sensitivity import evalue_row
        r = evalue_row(0.5, 0.3, 0.7, 1.0, 1.0)
        rr = np.exp(0.91 * 0.5)
        self.assertAlmostEqual(r["evalue"], rr + np.sqrt(rr * (rr - 1)))
        self.assertEqual(evalue_row(0.1, -0.1, 0.3, 1, 1)["evalue_ci"], 1.0)


class FoldTests(unittest.TestCase):
    def test_blocks_keep_cells_together_and_balance(self):
        from synthetic import make_panel
        from dml.folds import make_blocks, block_fold_assignments, splits_from_folds
        d = make_panel(ny=20, nx=25)
        bid, bi, bj = make_blocks(d.coords.longitude, d.coords.latitude, 0.5)
        folds = block_fold_assignments(bid, k=5, n_reps=3, seed=0)
        self.assertEqual(len(folds), 3)
        for f in folds:
            per_cell = pd.Series(f).groupby(d.cell_id.values).nunique()
            self.assertEqual(per_cell.max(), 1)          # seasons of a cell together
            sizes = np.bincount(f)
            self.assertLess(sizes.max() / sizes.min(), 1.6)
        # repetitions are different partitions, not relabelings of one
        ct = pd.crosstab(folds[0], folds[1])
        self.assertGreater(int((ct > 0).sum().sum()), 5)
        sp = splits_from_folds(folds[0], bi, bj, buffer_blocks=1)
        for tr, te in sp:
            self.assertEqual(len(np.intersect1d(tr, te)), 0)
            # no training block adjacent to a test block
            tb = set(zip(bi[te], bj[te]))
            for a, b in set(zip(bi[tr], bj[tr])):
                self.assertFalse(any(abs(a - x) <= 1 and abs(b - y) <= 1 for x, y in tb))

    def test_variogram_range_recovery(self):
        from dml.folds import empirical_variogram, fit_exponential_range
        rng = np.random.default_rng(4)
        n = 1500
        x, y = rng.uniform(0, 20, n), rng.uniform(0, 20, n)
        a = 1.5                                  # true practical range 4.5 km
        D = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
        C = np.exp(-D / a) + 1e-8 * np.eye(n)
        z = np.linalg.cholesky(C) @ rng.standard_normal(n)
        vg = empirical_variogram(x, y, z, max_km=10, n_bins=20, n_pairs=200_000)
        fit = fit_exponential_range(vg)
        self.assertGreater(fit["range_km"], 2.0)
        self.assertLess(fit["range_km"], 9.0)


class ProxyTests(unittest.TestCase):
    def test_ccci_removes_canopy_size(self):
        from dml.proxies import ccci
        rng = np.random.default_rng(5)
        n = 6000
        ndvi = rng.uniform(0.2, 0.9, n)
        chl = rng.uniform(0, 1, n)
        ndre = 0.02 + 0.6 * ndvi + 0.15 * chl + 0.005 * rng.standard_normal(n)
        c, p = ccci(ndvi, ndre)
        self.assertGreater(np.corrcoef(c, chl)[0, 1], 0.9)
        self.assertLess(abs(np.corrcoef(c, ndvi)[0, 1]), 0.1)
        self.assertGreater(np.corrcoef(ndre, ndvi)[0, 1], 0.9)

    def test_integral_and_greenup(self):
        from dml.proxies import ndvi_integral, greenup_rate, ProxySpec
        from bands import LATE_WINDOW_DAYS
        df = pd.DataFrame({"ndvi_m03": [0.5, 0.5, np.nan], "ndvi_m04": [0.5, np.nan, 0.6],
                           "ndvi_m05": [0.5, 0.5, np.nan], "ndvi_m06": [0.5, 0.5, np.nan],
                           "ndvi_gb": [0.3, 0.5, 0.4]})
        I = ndvi_integral(df, ProxySpec())
        self.assertAlmostEqual(I[0], 0.5 * LATE_WINDOW_DAYS)
        self.assertAlmostEqual(I[1], 0.5 * LATE_WINDOW_DAYS)
        self.assertTrue(np.isnan(I[2]))                   # one month only
        g = greenup_rate(df, ProxySpec())
        self.assertAlmostEqual(g[0], 0.2 / 15.5 * 30)     # peak in March (first max)
        self.assertEqual(g[1], 0.0)
        self.assertAlmostEqual(g[2], 0.2 / 46.0 * 30)

    def test_v2_table_builds_and_restricts(self):
        from synthetic import make_v2_table
        from dml.data import load_parcel_data
        d = load_parcel_data(None, df=make_v2_table(), verbose=False)
        self.assertEqual(list(d.T.columns), ["irrigation_proxy", "sowing_onset",
                                             "cover_crop_proxy", "fertilisation_proxy",
                                             "rotation_proxy"])
        self.assertFalse(d.X.isna().any().any())
        self.assertFalse(d.T.isna().any().any())
        self.assertTrue((d.df_raw["lc_water"] < 0.5).all())
        self.assertIn("ndvi_fert", d.X.columns)
        self.assertIn("fertilisation_proxy", d.extra_x)
        self.assertGreater(d.leads.notna().mean().min(), 0.5)
        legacy = load_parcel_data(None, df=make_v2_table(), spec="legacy", verbose=False)
        self.assertIn("sowing_doy", legacy.T.columns)
        self.assertTrue(all(c.startswith("fp_") or c in ("bdod", "cec", "clay", "sand",
                                                         "soc", "phh2o", "elevation",
                                                         "slope", "aspect")
                            or c.startswith("miss_") for c in legacy.X.columns))

    def test_outcome_subset_keeps_rows_of_other_outcomes(self):
        from synthetic import make_v2_table
        from dml.data import load_parcel_data
        df = make_v2_table()
        gap = (df["season_year"] == 2021).values & (np.arange(len(df)) % 2 == 0)
        df.loc[gap, "ndvi_gb"] = np.nan
        both = load_parcel_data(None, df=df, verbose=False,
                                outcomes=["peak_evi", "ndvi_integral"])
        green = load_parcel_data(None, df=df, verbose=False, outcomes=["greenup_rate"])
        full = load_parcel_data(None, df=df, verbose=False)
        self.assertEqual(list(both.Y.columns), ["peak_evi", "ndvi_integral"])
        self.assertEqual(list(green.Y.columns), ["greenup_rate"])
        self.assertGreater(len(both.Y), len(green.Y))
        self.assertEqual(len(green.Y), len(full.Y))


class EstimatorTests(unittest.TestCase):
    def test_recovers_theta_with_spatial_confounding(self):
        from synthetic import make_panel
        from dml.estimator import build_design, fit_main, effects_table
        d = make_panel(theta=0.5)
        design = build_design(d, block_km=1.0, k=5, n_reps=2, seed=0)
        cf = fit_main(d, design, learner="hgb", n_jobs=1, verbose=False)
        ate, _ = effects_table(d, cf, design, wcb_draws=199, verbose=False)
        r = ate.iloc[0]
        self.assertLess(r["ci_low"], 0.5)
        self.assertGreater(r["ci_high"], 0.5)
        self.assertLess(abs(r["theta"] - 0.5), 0.12)
        # block-clustered SE should exceed the record-level SE here
        self.assertGreater(r["se_block"], r["se_hc"])
        naive = np.polyfit(d.T["treat"], d.Y["out"], 1)[0]
        self.assertGreater(abs(naive - 0.5), abs(r["theta"] - 0.5))


if __name__ == "__main__":
    unittest.main()
