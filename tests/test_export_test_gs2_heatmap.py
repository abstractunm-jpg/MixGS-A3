import importlib.util
import pathlib
import unittest

import numpy as np


SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "export_test_gs2_heatmap.py"
SPEC = importlib.util.spec_from_file_location("export_test_gs2_heatmap", SCRIPT_PATH)
EXPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORTER)


class ExportHeatmapHelpersTest(unittest.TestCase):
    def test_density_metrics_and_enrichment_are_finite(self):
        heatmap = EXPORTER.build_weighted_heatmap(
            width=16,
            height=12,
            xs=np.array([4.0, 12.0]),
            ys=np.array([3.0, 9.0]),
            weights=np.array([1.0, 0.5]),
            sigma=2.0,
        )
        error = np.zeros((12, 16), dtype=np.float32)
        error[3, 4] = 1.0
        metrics = EXPORTER.compute_spatial_metrics(error, heatmap)

        self.assertEqual(heatmap.shape, error.shape)
        self.assertGreater(float(heatmap.max()), 0.0)
        self.assertTrue(np.isfinite(metrics["pearson"]))
        self.assertTrue(np.isfinite(metrics["spearman"]))
        self.assertGreater(metrics["enrichment_top10"], 1.0)


if __name__ == "__main__":
    unittest.main()
