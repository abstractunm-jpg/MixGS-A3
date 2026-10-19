import importlib.util
import pathlib
import unittest

import torch


MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "scene" / "progressive_growth.py"
SPEC = importlib.util.spec_from_file_location("progressive_growth", MODULE_PATH)
PROGRESSIVE_GROWTH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROGRESSIVE_GROWTH)
compose_inherited_gs2 = PROGRESSIVE_GROWTH.compose_inherited_gs2
compose_refined_gs1 = PROGRESSIVE_GROWTH.compose_refined_gs1
progressive_activation = PROGRESSIVE_GROWTH.progressive_activation
weighted_growth_score = PROGRESSIVE_GROWTH.weighted_growth_score


class WeightedGrowthScoreTest(unittest.TestCase):
    def test_reference_scaled_score_is_comparable_across_events(self):
        common = {
            "tail_ratio": torch.tensor([0.0]),
            "tail_persistence": torch.tensor([0.0]),
            "residual": torch.tensor([0.0]),
            "coverage": torch.tensor([0.0]),
            "residual_persistence": torch.tensor([0.0]),
            "weights": {
                "tail_pressure": 1.0,
                "tail_ratio": 0.0,
                "residual": 0.0,
                "coverage": 0.0,
                "persistence": 0.0,
            },
            "references": {
                "tail_pressure": 1.0,
                "tail_ratio": 1.0,
                "residual": 1.0,
                "coverage": 1.0,
                "persistence": 1.0,
            },
        }
        high = weighted_growth_score(tail_pressure=torch.tensor([9.0]), **common)
        low = weighted_growth_score(tail_pressure=torch.tensor([1.0]), **common)

        torch.testing.assert_close(high, torch.tensor([0.9]))
        torch.testing.assert_close(low, torch.tensor([0.5]))

    def test_tail_and_residual_are_weighted_evidence_not_simultaneous_gates(self):
        scores = weighted_growth_score(
            tail_pressure=torch.tensor([10.0, 0.0, 4.0]),
            tail_ratio=torch.tensor([0.9, 0.0, 0.5]),
            tail_persistence=torch.tensor([0.8, 0.0, 0.5]),
            residual=torch.tensor([0.0, 10.0, 4.0]),
            coverage=torch.tensor([0.0, 0.9, 0.5]),
            residual_persistence=torch.tensor([0.0, 0.8, 0.5]),
            weights={
                "tail_pressure": 0.35,
                "tail_ratio": 0.15,
                "residual": 0.25,
                "coverage": 0.15,
                "persistence": 0.10,
            },
        )

        self.assertGreater(float(scores[0]), 0.0)
        self.assertGreater(float(scores[1]), 0.0)
        self.assertGreater(float(scores[2]), 0.0)
        self.assertGreater(float(scores[0]), float(scores[1]))

    def test_invalid_weights_are_rejected(self):
        values = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            weighted_growth_score(
                values, values, values, values, values, values,
                weights={
                    "tail_pressure": -1.0,
                    "tail_ratio": 0.0,
                    "residual": 0.0,
                    "coverage": 0.0,
                    "persistence": 0.0,
                },
            )


class InheritedGS2Test(unittest.TestCase):
    def test_zero_fine_refinement_preserves_a_valid_gs1(self):
        parent_color = torch.tensor([[0.2, -0.4, 0.6]], requires_grad=True)
        parent_rotation = torch.tensor([[0.1, 0.2, 0.3, 0.4]], requires_grad=True)
        parent_scale = torch.tensor([[0.8, 0.6, 0.4]], requires_grad=True)
        parent_opacity = torch.tensor([[0.7]], requires_grad=True)
        delta_color = torch.zeros_like(parent_color, requires_grad=True)
        delta_rotation = torch.zeros_like(parent_rotation, requires_grad=True)
        delta_log_scale = torch.zeros_like(parent_scale, requires_grad=True)
        delta_opacity = torch.zeros_like(parent_opacity, requires_grad=True)

        result = compose_refined_gs1(
            parent_color=parent_color,
            parent_rotation=parent_rotation,
            parent_scale=parent_scale,
            base_scale=parent_scale.detach(),
            parent_opacity=parent_opacity,
            delta_color=delta_color,
            delta_rotation=delta_rotation,
            delta_log_scale=delta_log_scale,
            delta_opacity=delta_opacity,
            scale_floor=1.0e-4,
            max_log_scale_delta=1.5,
            max_rotation_delta=0.25,
        )

        torch.testing.assert_close(result["color"], parent_color)
        torch.testing.assert_close(result["rotation"], parent_rotation)
        torch.testing.assert_close(result["scale"], parent_scale)
        torch.testing.assert_close(result["opacity"], parent_opacity)
        sum(value.sum() for value in result.values()).backward()
        self.assertIsNotNone(parent_color.grad)
        self.assertIsNotNone(delta_color.grad)

    def test_zero_fine_residual_inherits_parent_and_has_positive_scale(self):
        parent_color = torch.tensor([[0.2, -0.4, 0.6]])
        parent_rotation = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        parent_scale = torch.tensor([[0.0, -0.2, 0.3]])
        base_scale = torch.tensor([[0.8, 0.6, 0.4]])
        parent_opacity = torch.tensor([[0.7]])

        result = compose_inherited_gs2(
            parent_color=parent_color,
            parent_rotation=parent_rotation,
            parent_scale=parent_scale,
            base_scale=base_scale,
            parent_opacity=parent_opacity,
            delta_color=torch.zeros_like(parent_color),
            delta_rotation=torch.zeros_like(parent_rotation),
            delta_log_scale=torch.zeros_like(parent_scale),
            delta_opacity=torch.zeros_like(parent_opacity),
            scale_ratio=0.7,
            opacity_ratio=0.25,
            scale_floor=1.0e-4,
            max_log_scale_delta=1.5,
            max_rotation_delta=0.25,
        )

        torch.testing.assert_close(result["color"], parent_color)
        torch.testing.assert_close(result["rotation"], parent_rotation)
        torch.testing.assert_close(result["scale"], torch.tensor([[0.56, 0.42, 0.21]]))
        torch.testing.assert_close(result["opacity"], torch.tensor([[0.175]]))
        self.assertTrue(bool(torch.all(result["scale"] > 0)))

    def test_parent_attributes_are_detached_but_fine_residual_gets_gradient(self):
        parent = torch.ones(1, 3, requires_grad=True)
        delta = torch.zeros(1, 3, requires_grad=True)
        result = compose_inherited_gs2(
            parent_color=parent,
            parent_rotation=torch.zeros(1, 4, requires_grad=True),
            parent_scale=torch.zeros(1, 3, requires_grad=True),
            base_scale=torch.ones(1, 3, requires_grad=True),
            parent_opacity=torch.full((1, 1), 0.8, requires_grad=True),
            delta_color=delta,
            delta_rotation=torch.zeros(1, 4, requires_grad=True),
            delta_log_scale=torch.zeros(1, 3, requires_grad=True),
            delta_opacity=torch.zeros(1, 1, requires_grad=True),
            scale_ratio=0.7,
            opacity_ratio=0.25,
            scale_floor=1.0e-4,
            max_log_scale_delta=1.5,
            max_rotation_delta=0.25,
        )
        result["color"].sum().backward()

        self.assertIsNone(parent.grad)
        torch.testing.assert_close(delta.grad, torch.ones_like(delta))


class ProgressiveActivationTest(unittest.TestCase):
    def test_activation_starts_nonzero_and_reaches_one(self):
        age = torch.tensor([0, 50, 100, 200])
        activation = progressive_activation(age, warmup_iters=100, floor=0.1)

        torch.testing.assert_close(
            activation.squeeze(1),
            torch.tensor([0.1, 0.55, 1.0, 1.0]),
        )


if __name__ == "__main__":
    unittest.main()
