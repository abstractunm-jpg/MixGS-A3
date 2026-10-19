import math

import torch


def positive_scale_from_reference(
        reference_scale,
        raw_scale,
        min_ratio=0.05,
        initial_ratio=0.5,
        max_ratio=2.0,
):
    """Map scale logits to a bounded positive ratio of a frozen reference."""
    if reference_scale.shape != raw_scale.shape:
        raise ValueError("Reference and raw scale tensors must have the same shape")
    if not 0.0 < float(min_ratio) < float(initial_ratio) < float(max_ratio):
        raise ValueError("Expected 0 < min_ratio < initial_ratio < max_ratio")
    if not bool(torch.all(reference_scale > 0)):
        raise ValueError("Reference scales must be positive")

    initial_unit = (
        (float(initial_ratio) - float(min_ratio))
        / (float(max_ratio) - float(min_ratio))
    )
    bias = math.log(initial_unit / (1.0 - initial_unit))
    ratio = float(min_ratio) + (
        float(max_ratio) - float(min_ratio)
    ) * torch.sigmoid(raw_scale + bias)
    return reference_scale.detach() * ratio, ratio
