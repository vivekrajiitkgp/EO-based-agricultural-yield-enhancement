"""Offline checks of the robustness module on synthetic data with known truth."""

import os
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("AGRI_INNER_THREADS", "1")


def _panel(rng, G=60, cells=20, seasons=3, theta=(1.0, 1.0), sd_cell=0.0):
    """Residual-like panel: blocks of cells, cells repeated over seasons."""
    block = np.repeat(np.arange(G), cells * seasons)
    cell = np.repeat(np.arange(G * cells), seasons)
    a = sd_cell * rng.standard_normal(G * cells)[cell]
    v = rng.standard_normal(len(cell)) + a
    grp = (block % 2 == 0)
    th = np.where(grp, theta[0], theta[1])
    u = th * v + 2.0 * a + 0.5 * rng.standard_normal(len(cell))
    return u, v, cell, block, grp


class ProxyWindowTests(unittest.TestCase):
    def test_integral_closed_on_31_may(self):
        from dml import proxies as P
        df = pd.DataFrame({f"ndvi_m{m:02d}": [0.5, 0.4, np.nan] for m in (3, 4, 5, 6)})
        df.loc[1, "ndvi_m06"] = 0.9                    # June must not matter
        s = P.ProxySpec()
        full = P.ndvi_integral(df, s)
        may = P.ndvi_integral(df, s, months=[3, 4, 5], window_days=P.MAY_WINDOW_DAYS)
        self.assertAlmostEqual(full[0], 0.5 * 122)
        self.assertAlmostEqual(may[0], 0.5 * 92)
        self.assertAlmostEqual(may[1], 0.4 * 92)
        self.assertGreater(full[1], 0.4 * 122)
        self.assertTrue(np.isnan(may[2]))

    def test_pre_season_and_outcome_windows_do_not_touch(self):
        """The harmonics of season Y end eight months before its outcomes start."""
        from bands import CALENDAR
        day = lambda y, spec: pd.Timestamp(y + spec[0], spec[1], spec[2])
        for y in (2020, 2021, 2022):
            end = day(y, CALENDAR["pre"][1])                    # exclusive
            self.assertEqual(end, pd.Timestamp(y, 7, 1))
            for w in ("greenup_base", "late", "peak"):
                self.assertGreater((day(y, CALENDAR[w][0]) - end).days, 220, (y, w))
            for w in ("summer", "early", "fert"):               # treatment windows
                self.assertGreaterEqual(day(y, CALENDAR[w][0]), end)
                self.assertLessEqual(day(y, CALENDAR[w][1]), day(y, CALENDAR["late_clim"][0]))


class SampleOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from synthetic import make_v2_table
        from dml.data import ERA5_X
        cls.df = make_v2_table(ny=20, nx=24)
        cls.gap = cls.df["pixel_x"] < 500
        cls.df.loc[cls.gap, ERA5_X] = np.nan

    def _load(self, **kw):
        from dml.data import load_parcel_data
        return load_parcel_data(None, df=self.df, verbose=False,
                                outcomes=["peak_evi", "ndvi_integral", "ndvi_integral_may"], **kw)

    def test_same_records_for_both_integrals(self):
        from dml.data import load_parcel_data
        a = load_parcel_data(None, df=self.df, verbose=False,
                             outcomes=["peak_evi", "ndvi_integral"])
        b = self._load()
        self.assertTrue(a.X.index.equals(b.X.index))
        self.assertEqual(list(b.Y.columns), ["peak_evi", "ndvi_integral", "ndvi_integral_may"])

    def test_exclude_imputed(self):
        full, sub = self._load(), self._load(exclude_imputed="era5")
        self.assertEqual(len(sub.X), int((~full.imputed["era5"]).sum()))
        self.assertFalse(sub.imputed["era5"].any())
        self.assertNotIn("miss_weather", sub.X)
        self.assertIn("miss_weather", full.X)
        self.assertTrue(self.df.loc[sub.X.index, "pixel_x"].ge(500).all())
        self.assertFalse(self._load(exclude_imputed="any").imputed["any"].any())

    def test_drop_x_and_controls(self):
        from dml.data import OUTCOME_PERIOD_X, x_columns_for, base_x_columns
        d = self._load(drop_x=OUTCOME_PERIOD_X, control_other_treatments=True)
        self.assertFalse(set(OUTCOME_PERIOD_X) & set(d.X.columns))
        cols = x_columns_for(d, "irrigation_proxy")
        self.assertNotIn("ctl_irrigation_proxy", cols)
        self.assertEqual(sum(c.startswith("ctl_") for c in cols), 4)
        self.assertFalse(any(c.startswith("ctl_") for c in base_x_columns(d)))

    def test_block_origin(self):
        from dml.folds import make_blocks
        lon, lat = self.df["longitude"].values, self.df["latitude"].values
        a = make_blocks(lon, lat, 1.0)[0]
        b = make_blocks(lon, lat, 1.0, origin=(0.5, 0.5))[0]
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a, make_blocks(lon, lat, 1.0, origin=(0, 0))[0]))


class PostEstimationTests(unittest.TestCase):
    def test_group_contrast(self):
        from dml.robustness import group_contrast
        rng = np.random.default_rng(0)
        u, v, cell, block, grp = _panel(rng, theta=(2.0, 1.0))
        r = group_contrast([(u, v)], grp, block)
        self.assertAlmostEqual(r["theta_in"], 2.0, delta=0.05)
        self.assertAlmostEqual(r["theta_out"], 1.0, delta=0.05)
        self.assertLess(r["p_diff"], 1e-6)
        self.assertAlmostEqual(r["theta_diff"], r["theta_in"] - r["theta_out"])

    def test_within_cell_removes_persistent_confounder(self):
        from dml.robustness import within_cell
        from dml.inference import plr_theta
        rng = np.random.default_rng(1)
        u, v, cell, block, _ = _panel(rng, theta=(1.0, 1.0), sd_cell=1.0)
        self.assertGreater(plr_theta(u, v), 1.7)          # biased by the cell effect
        r = within_cell([(u, v)], cell, block)
        self.assertAlmostEqual(r["theta_within"], 1.0, delta=0.05)
        self.assertGreater(r["theta_between"], 1.7)

    def test_conley_limits(self):
        from dml.robustness import conley_se
        from dml.inference import clustered_se, plr_theta
        rng = np.random.default_rng(2)
        u, v, cell, block, _ = _panel(rng)
        G = cell.max() + 1
        x, y = (cell % 40).astype(float), (cell // 40).astype(float)
        th = plr_theta(u, v)
        # cutoff below the spacing: only seasons of the same cell are dependent
        se_cell, _ = clustered_se(u, v, th, cell)
        self.assertAlmostEqual(conley_se(u, v, th, x, y, 0.5),
                               se_cell / np.sqrt(G / (G - 1)), places=10)
        # positively dependent scores: the error grows with the cutoff
        shock = rng.standard_normal(100)[(y // 5 * 8 + x // 5).astype(int)]
        u2 = v * (1 + shock)
        th2 = plr_theta(u2, v)
        self.assertGreater(conley_se(u2, v, th2, x, y, 5.0), conley_se(u2, v, th2, x, y, 0.5))

    def test_joint_regression(self):
        from dml.robustness import joint_plr
        rng = np.random.default_rng(3)
        n = 6000
        block = np.repeat(np.arange(60), 100)
        a = rng.standard_normal(n)
        b = 0.7 * a + rng.standard_normal(n)
        y = 1.0 * a + 0.0 * b + rng.standard_normal(n)
        D = namedtuple("D", "T Y")(pd.DataFrame({"a": a, "b": b}), pd.DataFrame({"y": y}))
        cf = {"res": {(0, ("base", "y")): y, (0, ("base", "a")): a, (0, ("base", "b")): b}}
        r = joint_plr(cf, D, "y", 1, block).set_index("treatment")
        self.assertAlmostEqual(r.loc["b", "theta"], 0.0, delta=0.06)
        self.assertGreater(r.loc["b", "theta_one_at_a_time_same_x"], 0.3)


class ProxyVariationTests(unittest.TestCase):
    def test_magnitude_separates_where_sign_does_not(self):
        """Irrigated in some seasons only: larger swings, no signed agreement."""
        from dml.robustness import proxy_variation
        rng = np.random.default_rng(5)
        n_cell, S = 1200, 3
        cell = np.repeat(np.arange(n_cell), S)
        season = np.tile([2020, 2021, 2022], n_cell)
        block = cell // 20
        lab = (cell % 10) == 0
        v = rng.standard_normal(n_cell * S) * np.where(lab, 5.0, 1.0)
        u = 2.0 * v + rng.standard_normal(len(v))
        a, c = proxy_variation(v, v, u, season, cell, block, lab, draws=60)
        a = a.set_index("season").loc["all"]
        c = c.set_index("quantity")["value"]
        # sampling SD of this AUC is 0.024 (360 reference records), so 4 SD
        self.assertAlmostEqual(a["auc_residual"], 0.5, delta=0.1)
        self.assertGreater(a["auc_abs_residual"], 0.75)
        self.assertGreater(c["auc_between_season_sd"], 0.9)
        self.assertGreater(c["share_of_residual_variance_reference"], 0.5)
        self.assertAlmostEqual(c["theta_without_top_10pct"], 2.0, delta=0.1)


class RunnerTests(unittest.TestCase):
    def test_runner_and_restart(self):
        import run_robustness as R
        from synthetic import make_v2_table
        from dml.data import ERA5_X
        df = make_v2_table(ny=18, nx=22)
        lo, la = df["longitude"].min(), df["latitude"].min()
        df["longitude"] = lo + (df["longitude"] - lo) * 8     # about 18 km x 14 km
        df["latitude"] = la + (df["latitude"] - la) * 8
        df.loc[df["pixel_x"] < 600, ERA5_X] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            df.to_csv(tmp / "t.csv", index=False)
            args = ["-i", str(tmp / "t.csv"), "-o", str(tmp / "out"), "--learner", "elasticnet",
                    "--reps", "2", "--wcb-draws", "49", "--cate-trees", "20",
                    "--cate-cal-trees", "10", "--samples", "A", "--n-jobs", "1",
                    "--stages", "main", "no_imputed", "combined", "post", "proxy", "variation",
                    "forest", "layers"]
            self.assertEqual(R.main(args), 0)
            for f in ("scenarios/main_A.csv", "scenarios/combined_A.csv", "group_contrasts.csv",
                      "within_cell.csv", "joint_regression.csv", "cluster_length.csv",
                      "irrigation_proxy_auc.csv", "irrigation_proxy_variation.csv",
                      "forest/importance_groups.csv",
                      "forest/calibration.csv", "map_layers.csv.gz", "ROBUSTNESS.md"):
                self.assertTrue((tmp / "out" / f).exists(), f)
            self.assertTrue((tmp / "out_results.zip").exists())
            g = pd.read_csv(tmp / "out" / "forest" / "importance_groups.csv")
            tot = g.groupby(["forest", "outcome"])["importance"].sum()
            self.assertTrue(np.allclose(tot, 1.0))
            before = (tmp / "out" / "scenarios" / "main_A.csv").stat().st_mtime_ns
            self.assertEqual(R.main(args), 0)              # second start skips everything
            self.assertEqual(before, (tmp / "out" / "scenarios" / "main_A.csv").stat().st_mtime_ns)


if __name__ == "__main__":
    unittest.main()
