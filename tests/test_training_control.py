import unittest

from utils.training_control import should_stop_before_iteration


class TrainingControlTest(unittest.TestCase):
    def test_maximum_iteration_is_processed_before_stopping(self):
        self.assertFalse(should_stop_before_iteration(100, 100))
        self.assertTrue(should_stop_before_iteration(101, 100))


if __name__ == "__main__":
    unittest.main()
