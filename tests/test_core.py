"""Lightweight offline checks. These do not validate causal estimates."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from dml._raster import points_to_grid
from download_exports import download_exports


class CoreChecks(unittest.TestCase):
    def test_map_averages_repeated_seasons(self):
        grid, _, _, _ = points_to_grid(
            [32.30, 32.30, 32.301], [34.70, 34.70, 34.70],
            [10.0, 20.0, 30.0], 100)
        self.assertTrue(np.isclose(grid, 15.0).any())
        self.assertTrue(np.isclose(grid, 30.0).any())

    def test_download_bucket_option(self):
        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if cmd[:2] == ["which", "gsutil"]:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["gsutil", "ls"]:
                return SimpleNamespace(returncode=0, stdout="gs://example-bucket/paphos/data.tif\n", stderr="")
            raise AssertionError(cmd)

        with patch("download_exports.subprocess.run", side_effect=fake_run):
            download_exports("paphos", 100, bucket="example-bucket", dry_run=True, verbose=False)
        self.assertIn(["gsutil", "ls", "gs://example-bucket/paphos/"], commands)


if __name__ == "__main__":
    unittest.main()
