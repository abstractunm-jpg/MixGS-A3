import importlib.util
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn


ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeHashEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.embeddings = nn.Parameter(torch.zeros(1))


def load_network():
    package = types.ModuleType("hashencoder")
    hashgrid = types.ModuleType("hashencoder.hashgrid")
    hashgrid.HashEncoder = FakeHashEncoder
    spec = importlib.util.spec_from_file_location("a2_step_network", ROOT / "scene" / "network.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"hashencoder": package, "hashencoder.hashgrid": hashgrid}):
        spec.loader.exec_module(module)
    return module


def load_mixgs(network):
    scene_package = types.ModuleType("scene")
    scene_package.__path__ = [str(ROOT / "scene")]
    network_module = types.ModuleType("scene.network")
    network_module.GSDecoder = network.GSDecoder
    network_module.GSEncoder = object
    system_utils = types.ModuleType("utils.system_utils")
    system_utils.searchForMaxIteration = lambda path: 0
    general_utils = types.ModuleType("utils.general_utils")
    general_utils.get_expon_lr_func = lambda **kwargs: (lambda iteration: 0.0)

    progressive_spec = importlib.util.spec_from_file_location(
        "scene.progressive_growth", ROOT / "scene" / "progressive_growth.py"
    )
    progressive = importlib.util.module_from_spec(progressive_spec)
    progressive_spec.loader.exec_module(progressive)
    with mock.patch.dict(
        sys.modules,
        {
            "scene": scene_package,
            "scene.network": network_module,
            "scene.progressive_growth": progressive,
            "utils.system_utils": system_utils,
            "utils.general_utils": general_utils,
        },
    ):
        spec = importlib.util.spec_from_file_location("a2_step_model", ROOT / "scene" / "mixgs_model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


NETWORK = load_network()
MIXGS = load_mixgs(NETWORK)


class FakeEncoder(nn.Module):
    canonical_num_levels = 32
    canonical_level_dim = 2

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, coords, pose):
        spatial = torch.cat([coords, coords.new_zeros((coords.shape[0], 61))], dim=1)
        temporal = pose.unsqueeze(0).repeat(coords.shape[0], 1)
        return spatial, temporal

    def encode_fine(self, coords):
        return torch.cat([coords, coords.new_zeros((coords.shape[0], 29))], dim=1)


class A2ModelStepTest(unittest.TestCase):
    @staticmethod
    def make_model(reference_scale):
        model = object.__new__(MIXGS.MixGSModel)
        model.encoder = FakeEncoder()
        model.decoder = NETWORK.GSDecoder(64, 10, depth=1, width=64)
        model.spatial_dim = 64
        model.overlap_start_level = 16
        model.overlap_dim = 32
        model.scale_min_ratio = 0.05
        model.scale_initial_ratio = 0.5
        model.scale_max_ratio = 2.0
        model.scale_reference = None
        model.growth_manager = SimpleNamespace(
            args={
                "gs2_scale_ratio": 0.7,
                "gs2_opacity_ratio": 0.25,
                "gs2_scale_floor": 1.0e-4,
                "gs2_max_log_scale_delta": 1.5,
                "gs2_max_rotation_delta": 0.25,
            },
            grown_mask=torch.zeros(reference_scale.shape[0], dtype=torch.bool),
            load_state_dict=lambda state: None,
        )
        model.initialize_scale_reference(reference_scale)
        return model

    def test_gs1_scale_uses_frozen_reference_and_ignores_live_coarse_scale(self):
        reference = torch.tensor([
            [0.002, 0.004, 0.008],
            [0.003, 0.006, 0.012],
        ])
        model = self.make_model(reference)
        coords = torch.tensor([[0.1, 0.2, 0.3], [-0.1, 0.0, 0.1]])
        rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)

        first = model.step(
            [coords, reference.clone(), rotation],
            torch.tensor([0.0, 0.0, 1.0]),
        )
        changed_live_scale = reference * 100.0
        second = model.step(
            [coords, changed_live_scale, rotation],
            torch.tensor([0.0, 0.0, 1.0]),
        )

        torch.testing.assert_close(first["d_scaling"], second["d_scaling"])
        self.assertTrue(bool(torch.all(first["d_scaling"] > 0)))
        self.assertTrue(bool(torch.all(first["scale_ratio"] >= 0.05)))
        self.assertTrue(bool(torch.all(first["scale_ratio"] <= 2.0)))

    def test_scale_reference_is_a_detached_snapshot(self):
        source = torch.full((2, 3), 0.02, requires_grad=True)
        model = self.make_model(source)

        with torch.no_grad():
            source.fill_(1.0)

        torch.testing.assert_close(model.scale_reference, torch.full((2, 3), 0.02))
        self.assertFalse(model.scale_reference.requires_grad)

    def test_training_checkpoint_persists_scale_reference(self):
        reference = torch.full((2, 3), 0.02)
        model = self.make_model(reference)
        model.optimizer = torch.optim.Adam(model.decoder.parameters(), lr=1.0e-3)
        model.growth_state_dict = lambda: {"grown_mask": torch.zeros(2, dtype=torch.bool)}

        state = model.training_state_dict()

        self.assertEqual(
            set(state),
            {"encoder", "decoder", "optimizer", "growth", "scale_reference"},
        )
        torch.testing.assert_close(state["scale_reference"], reference)

        restored = self.make_model(torch.full((2, 3), 1.0))
        restored.optimizer = torch.optim.Adam(restored.decoder.parameters(), lr=1.0e-3)
        restored.load_training_state_dict(state)
        torch.testing.assert_close(restored.scale_reference, reference)

    def test_fine_only_then_budded_paths_share_features_and_keep_scale_positive(self):
        coords = torch.tensor([[0.1, 0.2, 0.3], [-0.1, 0.0, 0.1]])
        base_scale = torch.full((2, 3), 0.02)
        model = self.make_model(base_scale)
        rotation = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
        fine_mask = torch.tensor([True, False])
        grown_mask = torch.tensor([True, False])

        output = model.step(
            [coords, base_scale, rotation],
            torch.tensor([0.0, 0.0, 1.0]),
            gs2_visible_mask=grown_mask,
            gs2_activation=torch.tensor([[0.1]]),
            fine_visible_mask=fine_mask,
        )

        self.assertEqual(output["gs2"]["d_scaling"].shape, (1, 3))
        self.assertTrue(bool(torch.all(output["d_scaling"][fine_mask] > 0)))
        self.assertTrue(bool(torch.all(output["gs2"]["d_scaling"] > 0)))
        torch.testing.assert_close(output["gs2"]["d_color"], output["d_color"][fine_mask])
        output["gs2"]["d_color"].sum().backward()
        self.assertIsNotNone(model.decoder.fine_delta_color.weight.grad)
        self.assertIsNone(model.decoder.fine_refine_color.weight.grad)


if __name__ == "__main__":
    unittest.main()
