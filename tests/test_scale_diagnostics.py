import unittest

import torch

from utils.scale_diagnostics import summarize_a3_attributes, summarize_scale_tensor


class ScaleDiagnosticsTest(unittest.TestCase):
    def test_reports_a3_scale_rgb_opacity_and_live_coarse_health(self):
        result = summarize_a3_attributes(
            raw_scaling=torch.tensor([[-2.0, 0.0, 2.0], [1.0, 3.0, 5.0]]),
            scale_ratio=torch.tensor([[0.05, 0.5, 1.0], [1.5, 1.99, 2.0]]),
            scaling=torch.tensor([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]]),
            color=torch.tensor([[0.01, 0.50, 0.91], [0.99, 0.20, 0.40]]),
            opacity=torch.tensor([[0.01], [0.99]]),
            live_coarse_scale=torch.tensor([[0.02, 0.04, 0.06], [0.01, 0.10, 0.12]]),
            reference_scale=torch.tensor([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]]),
            ratio_min=0.05,
            ratio_max=2.0,
        )

        self.assertEqual(result["gaussian_count"], 2)
        self.assertEqual(result["raw_scale_p50"], 1.5)
        self.assertEqual(result["actual_scale_nonpositive_axis_fraction"], 0.0)
        self.assertAlmostEqual(result["scale_ratio_near_lower_fraction"], 1 / 6)
        self.assertAlmostEqual(result["scale_ratio_near_upper_fraction"], 2 / 6)
        self.assertAlmostEqual(result["rgb_gt_0_90_fraction"], 2 / 6)
        self.assertAlmostEqual(result["rgb_gt_0_98_fraction"], 1 / 6)
        self.assertAlmostEqual(result["rgb_lt_0_02_fraction"], 1 / 6)
        self.assertAlmostEqual(result["opacity_p50"], 0.5)
        self.assertAlmostEqual(result["live_reference_ratio_p50"], 2.0)

    def test_a3_summary_rejects_misaligned_tensors(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            summarize_a3_attributes(
                raw_scaling=torch.ones(2, 3),
                scale_ratio=torch.ones(1, 3),
                scaling=torch.ones(2, 3),
                color=torch.ones(2, 3),
                opacity=torch.ones(2, 1),
                live_coarse_scale=torch.ones(2, 3),
                reference_scale=torch.ones(2, 3),
                ratio_min=0.05,
                ratio_max=2.0,
            )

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
