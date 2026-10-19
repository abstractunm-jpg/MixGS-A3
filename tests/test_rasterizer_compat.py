import importlib.util
import pathlib
import unittest
from collections import namedtuple

import torch


MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "gaussian_renderer" / "compat.py"
SPEC = importlib.util.spec_from_file_location("a2_rasterizer_compat", MODULE_PATH)
COMPAT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPAT)


class RasterizerCompatibilityTest(unittest.TestCase):
    def test_antialiasing_is_only_passed_to_new_rasterizer(self):
        OldSettings = namedtuple("OldSettings", "image_height debug")
        NewSettings = namedtuple("NewSettings", "image_height debug antialiasing")

        old = COMPAT.build_raster_settings(
            OldSettings, image_height=8, debug=False, antialiasing=False
        )
        new = COMPAT.build_raster_settings(
            NewSettings, image_height=8, debug=False, antialiasing=False
        )

        self.assertEqual(old._fields, ("image_height", "debug"))
        self.assertFalse(new.antialiasing)

    def test_old_two_value_output_marks_depth_unavailable(self):
        image = torch.ones(3, 8, 6)
        radii = torch.ones(4)

        unpacked_image, unpacked_radii, depth = COMPAT.unpack_raster_output((image, radii))

        self.assertIs(unpacked_image, image)
        self.assertIs(unpacked_radii, radii)
        self.assertIsNone(depth)
        with self.assertRaisesRegex(RuntimeError, "does not provide depth"):
            COMPAT.require_depth(depth)

    def test_new_three_value_output_is_preserved(self):
        output = (torch.ones(3, 2, 2), torch.ones(1), torch.full((1, 2, 2), 7.0))
        self.assertEqual(COMPAT.unpack_raster_output(output), output)


if __name__ == "__main__":
    unittest.main()
