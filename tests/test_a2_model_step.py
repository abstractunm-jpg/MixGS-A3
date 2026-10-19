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

    def forward(self, coords, pose):
        spatial = torch.cat([coords, coords.new_zeros((coords.shape[0], 61))], dim=1)
        temporal = pose.unsqueeze(0).repeat(coords.shape[0], 1)
        return spatial, temporal

    def encode_fine(self, coords):
        return torch.cat([coords, coords.new_zeros((coords.shape[0], 29))], dim=1)


class A2ModelStepTest(unittest.TestCase):
    def test_fine_only_then_budded_paths_share_features_and_keep_scale_positive(self):
        model = object.__new__(MIXGS.MixGSModel)
        model.encoder = FakeEncoder()
        model.decoder = NETWORK.GSDecoder(64, 10, depth=1, width=64)
        model.spatial_dim = 64
        model.overlap_start_level = 16
        model.overlap_dim = 32
        model.growth_manager = SimpleNamespace(args={
            "gs2_scale_ratio": 0.7,
            "gs2_opacity_ratio": 0.25,
            "gs2_scale_floor": 1.0e-4,
            "gs2_max_log_scale_delta": 1.5,
            "gs2_max_rotation_delta": 0.25,
        })
        coords = torch.tensor([[0.1, 0.2, 0.3], [-0.1, 0.0, 0.1]])
        base_scale = torch.full((2, 3), 0.02)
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
