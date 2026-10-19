import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn


class FakeHashEncoder(nn.Module):
    def __init__(
            self,
            base_resolution=16,
            per_level_scale=2,
            num_levels=16,
            desired_resolution=None,
            **kwargs,
    ):
        super().__init__()
        if desired_resolution is not None:
            per_level_scale = (desired_resolution / base_resolution) ** (1.0 / (num_levels - 1))
        self.num_levels = num_levels
        self.level_dim = kwargs.get("level_dim", 2)
        self.base_resolution = torch.as_tensor([base_resolution], dtype=torch.float32)
        self.per_level_scale = torch.as_tensor([per_level_scale], dtype=torch.float32)
        self.embeddings = nn.Parameter(torch.zeros(1))
        self.last_inputs = None
        self.last_size = None

    def forward(self, inputs, size=1):
        self.last_inputs = inputs.detach().clone()
        self.last_size = torch.as_tensor(size).detach().clone()
        return inputs.new_zeros((inputs.shape[0], self.num_levels * self.level_dim))


def load_network_module():
    hashencoder_package = types.ModuleType("hashencoder")
    hashgrid_module = types.ModuleType("hashencoder.hashgrid")
    hashgrid_module.HashEncoder = FakeHashEncoder
    module_path = pathlib.Path(__file__).resolve().parents[1] / "scene" / "network.py"
    spec = importlib.util.spec_from_file_location("a2_network", module_path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {"hashencoder": hashencoder_package, "hashencoder.hashgrid": hashgrid_module},
    ):
        spec.loader.exec_module(module)
    return module


NETWORK = load_network_module()


class FineResidualDecoderTest(unittest.TestCase):
    def test_gs1_opacity_starts_uniformly_at_point_one(self):
        decoder = NETWORK.GSDecoder(spatial_in_dim=64, mlp_in_dim=10, depth=1, width=64)
        batch = 4

        _, _, _, opacity = decoder(
            torch.randn(batch, 64),
            torch.randn(batch, 3),
            torch.rand(batch, 3),
            torch.randn(batch, 4),
        )

        torch.testing.assert_close(opacity, torch.full_like(opacity, 0.1))

    def test_hash_domain_uses_centered_per_axis_bounds_for_base_and_fine(self):
        center = [1.0, -2.0, 0.5]
        bound = [2.0, 4.0, 1.0]
        encoder = NETWORK.GSEncoder(
            canonical_num_levels=32,
            canonical_level_dim=2,
            canonical_base_resolution=32,
            canonical_desired_resolution=2048,
            canonical_log2_hashmap_size=22,
            center=center,
            bound=bound,
            oob_policy="error",
        )
        encoder.initialize_fine_encoder({
            "num_levels": 16,
            "level_dim": 2,
            "log2_hashmap_size": 22,
            "max_resolution": 65536,
        })
        points = torch.tensor([
            [-1.0, -6.0, -0.5],
            [3.0, 2.0, 1.5],
            [1.0, -2.0, 0.5],
        ])
        expected_centered = points - torch.tensor(center)

        encoder(points, torch.zeros(3))
        torch.testing.assert_close(encoder.xyz_encoding.last_inputs, expected_centered)
        torch.testing.assert_close(encoder.xyz_encoding.last_size, torch.tensor(bound))

        encoder.encode_fine(points)
        torch.testing.assert_close(encoder.fine_xyz_encoding.last_inputs, expected_centered)
        torch.testing.assert_close(encoder.fine_xyz_encoding.last_size, torch.tensor(bound))
        torch.testing.assert_close(
            encoder.normalize_hash_coordinates(points),
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]),
        )

    def test_hash_domain_reports_and_rejects_out_of_bounds_points(self):
        encoder = NETWORK.GSEncoder(center=[0.0, 0.0, 0.0], bound=[1.0, 2.0, 3.0], oob_policy="error")
        points = torch.tensor([[0.0, 0.0, 0.0], [1.01, 0.0, 0.0], [0.0, -2.01, 0.0]])

        stats = encoder.hash_domain_stats(points)

        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["outside"], 2)
        self.assertAlmostEqual(stats["outside_fraction"], 2.0 / 3.0)
        with self.assertRaisesRegex(ValueError, "2/3"):
            encoder.validate_hash_domain(points, context="test points")

    def test_hash_domain_rejects_invalid_shapes_and_nonpositive_bounds(self):
        with self.assertRaisesRegex(ValueError, "center"):
            NETWORK.GSEncoder(center=[0.0, 0.0], bound=3.0)
        with self.assertRaisesRegex(ValueError, "bound"):
            NETWORK.GSEncoder(center=0.0, bound=[3.0, 0.0, 3.0])

    def test_fine_residual_heads_start_at_exactly_zero(self):
        decoder = NETWORK.GSDecoder(spatial_in_dim=64, mlp_in_dim=10, depth=1, width=64)
        batch = 4
        residuals = decoder.forward_fine_residual(
            torch.randn(batch, 64),
            torch.randn(batch, 3),
            torch.rand(batch, 3),
            torch.randn(batch, 4),
        )

        self.assertEqual(set(residuals), {"color", "rotation", "log_scale", "opacity"})
        for value in residuals.values():
            torch.testing.assert_close(value, torch.zeros_like(value))

        refinements = decoder.forward_fine_refinement(
            torch.randn(batch, 64),
            torch.randn(batch, 3),
            torch.rand(batch, 3),
            torch.randn(batch, 4),
        )
        self.assertEqual(set(refinements), {"color", "rotation", "log_scale", "opacity"})
        for value in refinements.values():
            torch.testing.assert_close(value, torch.zeros_like(value))

    def test_fine_encoder_starts_above_the_base_finest_resolution(self):
        encoder = NETWORK.GSEncoder(
            canonical_num_levels=32,
            canonical_level_dim=2,
            canonical_base_resolution=32,
            canonical_desired_resolution=2048,
            canonical_log2_hashmap_size=22,
        )
        encoder.initialize_fine_encoder({
            "num_levels": 16,
            "level_dim": 2,
            "log2_hashmap_size": 22,
            "max_resolution": 65536,
        })

        base_finest = 2048
        self.assertGreater(encoder.fine_base_resolution, base_finest)


if __name__ == "__main__":
    unittest.main()
