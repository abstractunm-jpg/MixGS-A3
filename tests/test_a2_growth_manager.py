import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_file(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROGRESSIVE = load_file("scene.progressive_growth", ROOT / "scene" / "progressive_growth.py")


def load_mixgs_module():
    scene_package = types.ModuleType("scene")
    scene_package.__path__ = [str(ROOT / "scene")]
    network_module = types.ModuleType("scene.network")
    network_module.GSDecoder = object
    network_module.GSEncoder = object
    system_utils = types.ModuleType("utils.system_utils")
    system_utils.searchForMaxIteration = lambda path: 0
    general_utils = types.ModuleType("utils.general_utils")
    general_utils.get_expon_lr_func = lambda **kwargs: (lambda iteration: 0.0)
    with mock.patch.dict(
        sys.modules,
        {
            "scene": scene_package,
            "scene.network": network_module,
            "scene.progressive_growth": PROGRESSIVE,
            "utils.system_utils": system_utils,
            "utils.general_utils": general_utils,
        },
    ):
        return load_file("a2_mixgs_model", ROOT / "scene" / "mixgs_model.py")


MIXGS = load_mixgs_module()


def weighted_args():
    return {
        "growth_signal": "weighted",
        "start_iter": 10,
        "stop_iter": 100,
        "interval": 10,
        "min_views": 3,
        "tail_threshold": 1.0e-8,
        "tail_ratio_threshold": 0.25,
        "persistence_threshold": 0.2,
        "max_growth_ratio": 1.0,
        "growth_per_event": 3,
        "ema_beta": 0.9,
        "warmup_iters": 100,
        "activation_floor": 0.1,
        "incubation_iters": 10,
        "promotion_score_threshold": 0.3,
        "promotion_retention_threshold": 0.8,
        "residual_abs_threshold": 0.03,
        "residual_gate_threshold": 0.04,
        "residual_percentile": 0.8,
        "coverage_threshold": 0.2,
        "residual_persistence_threshold": 0.3,
        "residual_min_views": 3,
        "footprint_radius_scale": 1.0,
        "footprint_min_radius": 1.0,
        "residual_chunk_size": 1024,
        "growth_score_threshold": 0.2,
        "growth_weights": {
            "tail_pressure": 0.35,
            "tail_ratio": 0.15,
            "residual": 0.25,
            "coverage": 0.15,
            "persistence": 0.10,
        },
        "gs2_scale_ratio": 0.7,
        "gs2_opacity_ratio": 0.25,
        "gs2_scale_floor": 1.0e-4,
        "gs2_max_log_scale_delta": 1.5,
        "gs2_max_rotation_delta": 0.25,
    }


class WeightedGrowthManagerTest(unittest.TestCase):
    def test_register_is_a_noop_for_no_grad_validation_features(self):
        manager = MIXGS.GrowthManager(32, 2, weighted_args())
        manager.reset(2, torch.device("cpu"))
        validation_features = torch.zeros(2, 64)

        manager.register(validation_features, torch.tensor([0, 1]))

        self.assertIsNone(manager._pending)

    def test_either_tail_or_residual_evidence_can_propose_growth(self):
        manager = MIXGS.GrowthManager(32, 2, weighted_args())
        manager.reset(3, torch.device("cpu"))
        manager.view_count[:] = torch.tensor([5, 0, 5])
        manager.effective_view_count[:] = torch.tensor([0, 5, 5])
        manager.ema_tail_pressure[:] = torch.tensor([10.0, 0.0, 4.0])
        manager.ema_tail_ratio[:] = torch.tensor([0.9, 0.0, 0.5])
        manager.positive_count[:] = torch.tensor([4, 0, 3])
        manager.residual_ema[:] = torch.tensor([0.0, 10.0, 4.0])
        manager.high_error_coverage_ema[:] = torch.tensor([0.0, 0.9, 0.5])
        manager.error_positive_count[:] = torch.tensor([0, 4, 3])

        selected = manager.growth_candidates(iteration=10)

        self.assertEqual(set(selected.tolist()), {0, 1, 2})

    def test_activation_uses_nonzero_floor(self):
        manager = MIXGS.GrowthManager(32, 2, weighted_args())
        manager.reset(1, torch.device("cpu"))
        manager.grown_mask[0] = True
        manager.grow_iter[0] = 10

        activation = manager.activation(torch.tensor([0]), iteration=10)

        torch.testing.assert_close(activation, torch.tensor([[0.1]]))

    def test_fine_representation_is_tried_before_gs2_promotion(self):
        class FakeGaussians:
            def __init__(self):
                self.initialized_masks = []

            def initialize_offset2_from_offset(self, mask):
                self.initialized_masks.append(mask.clone())

        manager = MIXGS.GrowthManager(32, 2, weighted_args())
        manager.reset(2, torch.device("cpu"))
        manager.view_count[:] = 5
        manager.effective_view_count[:] = 5
        manager.ema_tail_pressure[:] = torch.tensor([10.0, 8.0])
        manager.ema_tail_ratio[:] = 0.8
        manager.positive_count[:] = 4
        manager.residual_ema[:] = torch.tensor([10.0, 8.0])
        manager.high_error_coverage_ema[:] = 0.8
        manager.error_positive_count[:] = 4
        gaussians = FakeGaussians()

        first_promoted = manager.grow(iteration=10, gaussians=gaussians)

        self.assertEqual(first_promoted.numel(), 0)
        self.assertTrue(bool(manager.fine_mask.all()))
        self.assertTrue(bool(manager.pending_mask.all()))
        self.assertFalse(bool(manager.grown_mask.any()))
        self.assertEqual(len(gaussians.initialized_masks), 0)

        manager.ema_tail_pressure[1] = 0.0
        manager.ema_tail_ratio[1] = 0.0
        manager.positive_count[1] = 0
        manager.residual_ema[1] = 0.0
        manager.high_error_coverage_ema[1] = 0.0
        manager.error_positive_count[1] = 0

        second_promoted = manager.grow(iteration=20, gaussians=gaussians)

        self.assertEqual(second_promoted.tolist(), [0])
        self.assertTrue(bool(manager.grown_mask[0]))
        self.assertFalse(bool(manager.grown_mask[1]))
        self.assertFalse(bool(manager.pending_mask.any()))
        self.assertTrue(bool(manager.fine_mask.all()))
        self.assertEqual(len(gaussians.initialized_masks), 1)

        manager.ema_tail_pressure[1] = 9.0
        manager.ema_tail_ratio[1] = 0.8
        manager.positive_count[1] = 4
        manager.residual_ema[1] = 9.0
        manager.high_error_coverage_ema[1] = 0.8
        manager.error_positive_count[1] = 4

        third_promoted = manager.grow(iteration=30, gaussians=gaussians)

        self.assertEqual(third_promoted.tolist(), [1])
        self.assertTrue(bool(manager.grown_mask.all()))
        self.assertEqual(len(gaussians.initialized_masks), 2)


if __name__ == "__main__":
    unittest.main()
