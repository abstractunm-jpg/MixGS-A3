import unittest

import torch

from utils.a3_parameterization import positive_scale_from_reference


class PositiveReferenceScaleTest(unittest.TestCase):
    def test_zero_logit_starts_at_configured_reference_ratio(self):
        reference = torch.tensor([[0.002, 0.004, 0.008]])
        raw = torch.zeros_like(reference)

        actual, ratio = positive_scale_from_reference(reference, raw)

        torch.testing.assert_close(ratio, torch.full_like(reference, 0.5))
        torch.testing.assert_close(actual, reference * 0.5)

    def test_negative_logits_stay_positive_and_receive_gradient(self):
        reference = torch.tensor([[0.002, 0.004, 0.008]])
        raw = torch.tensor([[-0.08, -0.02, -0.5]], requires_grad=True)

        actual, ratio = positive_scale_from_reference(reference, raw)
        actual.sum().backward()

        self.assertTrue(bool(torch.all(actual > 0)))
        self.assertTrue(bool(torch.all(ratio >= 0.05)))
        self.assertTrue(bool(torch.all(raw.grad > 0)))

    def test_ratio_is_bounded_and_reference_is_detached(self):
        reference = torch.ones((1, 3), requires_grad=True)
        raw = torch.tensor([[-100.0, 0.0, 100.0]], requires_grad=True)

        actual, ratio = positive_scale_from_reference(reference, raw)
        actual.sum().backward()

        self.assertTrue(bool(torch.all(ratio >= 0.05)))
        self.assertTrue(bool(torch.all(ratio <= 2.0)))
        self.assertIsNone(reference.grad)


if __name__ == "__main__":
    unittest.main()
