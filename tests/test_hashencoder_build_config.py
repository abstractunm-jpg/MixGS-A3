import pathlib
import unittest


class HashEncoderBuildConfigTest(unittest.TestCase):
    def test_extension_uses_pytorch_supported_cpp_standard(self):
        backend = (
            pathlib.Path(__file__).resolve().parents[1] / "hashencoder" / "backend.py"
        ).read_text(encoding="utf-8")

        self.assertIn("-std=c++17", backend)
        self.assertNotIn("-std=c++14", backend)


if __name__ == "__main__":
    unittest.main()
