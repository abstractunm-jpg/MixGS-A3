import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch


MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "scene" / "gaussian_model.py"
SPEC = importlib.util.spec_from_file_location("a2_gaussian_model", MODULE_PATH)
GAUSSIAN_MODEL = importlib.util.module_from_spec(SPEC)
SCENE_PACKAGE = types.ModuleType("scene")
SCENE_PACKAGE.__path__ = [str(MODULE_PATH.parent)]
with mock.patch.dict(sys.modules, {"scene": SCENE_PACKAGE}):
    SPEC.loader.exec_module(GAUSSIAN_MODEL)
GaussianModel = GAUSSIAN_MODEL.GaussianModel


class GaussianOffsetLayoutTest(unittest.TestCase):
    def test_offset2_accepts_runtime_and_a1_checkpoint_layouts(self):
        model = GaussianModel(sh_degree=3)
        expected = torch.tensor([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ])

        model._offset2 = expected.unsqueeze(1)
        torch.testing.assert_close(model.get_offset2, expected)

        model._offset2 = expected.unsqueeze(2)
        torch.testing.assert_close(model.get_offset2, expected)

    def test_offset2_rejects_ambiguous_layout(self):
        model = GaussianModel(sh_degree=3)
        model._offset2 = torch.zeros(2, 2, 3)

        with self.assertRaisesRegex(RuntimeError, "offset2 must have layout"):
            _ = model.get_offset2


if __name__ == "__main__":
    unittest.main()
