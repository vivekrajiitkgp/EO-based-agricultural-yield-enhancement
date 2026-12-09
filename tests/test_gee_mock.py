"""Smoke test of the Earth Engine side without Earth Engine.

A stand-in `ee` module (unittest.mock.MagicMock) records calls instead of
computing anything. This catches Python-level faults in the v2 Earth Engine
code (wrong names, signatures, imports, band lists) on a machine without
earthengine-api; it cannot check server-side semantics, which need a real
`run_pipeline.py --dry-run`."""

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _fake_ee():
    ee = mock.MagicMock(name="ee")
    ee.__spec__ = types.SimpleNamespace(name="ee")
    return ee


class GeeMockTests(unittest.TestCase):
    def setUp(self):
        self._saved = {k: v for k, v in sys.modules.items()
                       if k == "ee" or k.split(".")[0] in
                       ("config", "harmonics", "stack_v2", "treatment", "outcome",
                        "ingest", "stack", "grid", "export")}
        for k in list(self._saved):
            sys.modules.pop(k, None)
        self.ee = _fake_ee()
        sys.modules["ee"] = self.ee

    def tearDown(self):
        for k in list(sys.modules):
            if k == "ee" or k.split(".")[0] in ("config", "harmonics", "stack_v2",
                                                 "treatment", "outcome", "ingest",
                                                 "stack", "grid", "export"):
                sys.modules.pop(k, None)
        sys.modules.update(self._saved)

    def test_v2_stack_builds(self):
        import stack_v2
        from bands import V2_BANDS
        from harmonics import fit_legacy_harmonics
        from ingest.s1_events import build_wetting_pairs
        from ingest.landcover import build_landcover_fractions
        from ingest.sentinel2 import build_s2_collection

        aoi = self.ee.Geometry.Rectangle([32.35, 34.68, 32.65, 34.85])
        s2 = build_s2_collection(aoi=aoi, start="2019-07-01", end="2023-12-31")
        s1 = mock.MagicMock(name="s1")
        coef = fit_legacy_harmonics(s2, ["NDVI", "EVI", "NDWI", "LSWI"], aoi)
        pairs = build_wetting_pairs(s1, aoi, "2019-07-01", "2023-12-31")
        lc = build_landcover_fractions(aoi, "EPSG:32636", 100)
        soil = mock.MagicMock(name="soil")
        for season in (2020, 2021, 2022):
            stack_v2.build_v2_stack(s2, s1, pairs, coef, soil, lc, season, aoi,
                                    "EPSG:32636", 100)
        # the final band order is the documented one
        sel_calls = [c for c in self.ee.Image.cat.return_value.select.call_args_list]
        self.assertTrue(any(list(c.args[0]) == list(V2_BANDS) for c in sel_calls
                            if c.args))

    def test_window_dates(self):
        import config
        self.assertEqual(config.window_dates(2020, "pre"), ("2019-07-01", "2020-07-01"))
        self.assertEqual(config.window_dates(2020, "fert"), ("2021-01-01", "2021-02-15"))
        self.assertEqual(config.window_dates(2022, "late"), ("2023-03-01", "2023-07-01"))
        self.assertEqual(config.utm_epsg(32.5, 34.8), "EPSG:32636")
        self.assertEqual(config.utm_epsg(15.6, 41.4), "EPSG:32633")

    def test_treatment_windows_end_before_outcomes(self):
        from bands import CALENDAR
        def end(name):
            y, m, d = CALENDAR[name][1]
            return (y, m, d)
        def start(name):
            y, m, d = CALENDAR[name][0]
            return (y, m, d)
        last_treatment = max(end(w) for w in ("summer", "early", "fert"))
        first_outcome = min(start(w) for w in ("greenup_base", "late", "peak"))
        self.assertLessEqual(last_treatment, first_outcome)
        self.assertLessEqual(end("pre"), start("summer"))


if __name__ == "__main__":
    unittest.main()
