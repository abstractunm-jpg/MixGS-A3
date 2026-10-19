import unittest

import torch

from utils.scale_diagnostics import summarize_scale_tensor


class ScaleDiagnosticsTest(unittest.TestCase):
    def test_reports_raw_and_rendered_scale_health_separately(self):
        raw = torch.tensor([
            [-1.0, 0.0, 0.25],
            [0.5, 1.0, 2.0],
        ])

        result = summarize_scale_tensor(raw, scale_min=0.5)

        self.assertEqual(result["gaussian_count"], 2)
        self.assertEqual(result["axis_count"], 6)
        self.assertAlmostEqual(result["raw_nonpositive_axis_fraction"], 2 / 6)
        self.assertAlmostEqual(result["raw_any_nonpositive_gaussian_fraction"], 0.5)
        self.assertAlmostEqual(result["rendered_floor_axis_fraction"], 4 / 6)
        self.assertEqual(result["raw_axis_min"], -1.0)
        self.assertEqual(result["raw_axis_p50"], 0.375)
        self.assertEqual(result["rendered_axis_min"], 0.5)
        self.assertGreater(result["rendered_geomean_p50"], 0.5)

    def test_rejects_non_matrix_scale_input(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            summarize_scale_tensor(torch.tensor([1.0, 2.0, 3.0]), scale_min=0.5)


if __name__ == "__main__":
    unittest.main()
