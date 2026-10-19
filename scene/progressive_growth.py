import math

import torch


_WEIGHT_KEYS = {
    "tail_pressure",
    "tail_ratio",
    "residual",
    "coverage",
    "persistence",
}


def robust_normalize(values):
    """Map non-negative evidence to [0, 1] with a robust per-event scale."""
    if values.numel() == 0:
        return values
    finite = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    positive = finite[finite > 0]
    if positive.numel() == 0:
        return torch.zeros_like(finite)
    reference = torch.quantile(positive, 0.95) if positive.numel() > 1 else positive[0]
    return finite.clamp_max(reference) / reference.clamp_min(1.0e-12)


def weighted_growth_score(
        tail_pressure,
        tail_ratio,
        tail_persistence,
        residual,
        coverage,
        residual_persistence,
        weights,
        references=None,
):
    """Fuse A's tail signal and A1's residual signal without hard AND gates."""
    tensors = (tail_pressure, tail_ratio, tail_persistence, residual, coverage, residual_persistence)
    if any(value.shape != tail_pressure.shape for value in tensors):
        raise ValueError("All growth evidence tensors must have the same shape")
    if set(weights) != _WEIGHT_KEYS:
        raise ValueError(f"Growth weights must contain exactly {sorted(_WEIGHT_KEYS)}")
    if any(float(value) < 0.0 for value in weights.values()):
        raise ValueError("Growth weights must be non-negative")
    weight_sum = sum(float(value) for value in weights.values())
    if weight_sum <= 0.0:
        raise ValueError("At least one growth weight must be positive")

    tail_persistence = torch.nan_to_num(tail_persistence.float()).clamp(0.0, 1.0)
    residual_persistence = torch.nan_to_num(residual_persistence.float()).clamp(0.0, 1.0)
    evidence = {
        "tail_pressure": torch.nan_to_num(tail_pressure.float()).clamp_min(0.0),
        "tail_ratio": torch.nan_to_num(tail_ratio.float()).clamp(0.0, 1.0),
        "residual": torch.nan_to_num(residual.float()).clamp_min(0.0),
        "coverage": torch.nan_to_num(coverage.float()).clamp(0.0, 1.0),
        # Persistence supports either diagnosis instead of requiring both.
        "persistence": torch.maximum(tail_persistence, residual_persistence),
    }
    if references is None:
        components = {
            "tail_pressure": robust_normalize(evidence["tail_pressure"]),
            "tail_ratio": evidence["tail_ratio"],
            "residual": robust_normalize(evidence["residual"]),
            "coverage": evidence["coverage"],
            "persistence": evidence["persistence"],
        }
    else:
        if set(references) != _WEIGHT_KEYS:
            raise ValueError(f"Growth references must contain exactly {sorted(_WEIGHT_KEYS)}")
        if any(float(value) <= 0.0 for value in references.values()):
            raise ValueError("Growth references must be positive")
        components = {
            name: value / (value + float(references[name]))
            for name, value in evidence.items()
        }
    score = torch.zeros_like(components["tail_pressure"])
    for name, component in components.items():
        score = score + float(weights[name]) * component
    return score / weight_sum


def compose_inherited_gs2(
        parent_color,
        parent_rotation,
        parent_scale,
        base_scale,
        parent_opacity,
        delta_color,
        delta_rotation,
        delta_log_scale,
        delta_opacity,
        scale_ratio,
        opacity_ratio,
        scale_floor,
        max_log_scale_delta,
        max_rotation_delta,
):
    """Create a GS2 as a bounded residual around its detached GS1 parent."""
    expected_pairs = (
        (parent_color, delta_color, "color"),
        (parent_rotation, delta_rotation, "rotation"),
        (parent_scale, delta_log_scale, "scale"),
        (parent_opacity, delta_opacity, "opacity"),
    )
    for parent, delta, name in expected_pairs:
        if parent.shape != delta.shape:
            raise ValueError(f"Parent and delta {name} tensors must have the same shape")
    if parent_scale.shape != base_scale.shape:
        raise ValueError("Parent and Base scale tensors must have the same shape")
    if float(scale_ratio) <= 0.0 or float(scale_floor) <= 0.0:
        raise ValueError("scale_ratio and scale_floor must be positive")
    if not 0.0 < float(opacity_ratio) < 1.0:
        raise ValueError("opacity_ratio must be in (0, 1)")
    if float(max_log_scale_delta) < 0.0 or float(max_rotation_delta) < 0.0:
        raise ValueError("Residual bounds must be non-negative")

    detached_parent_scale = parent_scale.detach()
    detached_base_scale = base_scale.detach()
    scale_seed = torch.where(
        detached_parent_scale > float(scale_floor),
        detached_parent_scale,
        detached_base_scale,
    ).clamp_min(float(scale_floor))
    log_scale_delta = delta_log_scale.clamp(
        min=-float(max_log_scale_delta),
        max=float(max_log_scale_delta),
    )
    opacity_logit = math.log(float(opacity_ratio) / (1.0 - float(opacity_ratio)))

    return {
        "color": parent_color.detach() + delta_color,
        "rotation": parent_rotation.detach() + float(max_rotation_delta) * torch.tanh(delta_rotation),
        "scale": scale_seed * float(scale_ratio) * torch.exp(log_scale_delta),
        "opacity": parent_opacity.detach() * torch.sigmoid(delta_opacity + opacity_logit),
    }


def compose_refined_gs1(
        parent_color,
        parent_rotation,
        parent_scale,
        base_scale,
        parent_opacity,
        delta_color,
        delta_rotation,
        delta_log_scale,
        delta_opacity,
        scale_floor,
        max_log_scale_delta,
        max_rotation_delta,
):
    """Apply Fine Hash as an identity-initialized refinement of GS1."""
    expected_pairs = (
        (parent_color, delta_color, "color"),
        (parent_rotation, delta_rotation, "rotation"),
        (parent_scale, delta_log_scale, "scale"),
        (parent_opacity, delta_opacity, "opacity"),
    )
    for parent, delta, name in expected_pairs:
        if parent.shape != delta.shape:
            raise ValueError(f"Parent and delta {name} tensors must have the same shape")
    if parent_scale.shape != base_scale.shape:
        raise ValueError("Parent and Base scale tensors must have the same shape")
    if float(scale_floor) <= 0.0:
        raise ValueError("scale_floor must be positive")

    scale_seed = torch.where(
        parent_scale > float(scale_floor),
        parent_scale,
        base_scale,
    ).clamp_min(float(scale_floor))
    log_scale_delta = delta_log_scale.clamp(
        min=-float(max_log_scale_delta),
        max=float(max_log_scale_delta),
    )
    opacity_multiplier = 2.0 * torch.sigmoid(delta_opacity)
    return {
        "color": parent_color + delta_color,
        "rotation": parent_rotation + float(max_rotation_delta) * torch.tanh(delta_rotation),
        "scale": scale_seed * torch.exp(log_scale_delta),
        "opacity": (parent_opacity * opacity_multiplier).clamp(0.0, 1.0),
    }


def progressive_activation(age, warmup_iters, floor):
    """Warm GS2 from a non-zero contribution to full activation."""
    if int(warmup_iters) <= 0:
        raise ValueError("warmup_iters must be positive")
    if not 0.0 <= float(floor) <= 1.0:
        raise ValueError("activation floor must be in [0, 1]")
    progress = age.float().clamp_min(0.0).div(float(warmup_iters)).clamp_max(1.0)
    return (float(floor) + (1.0 - float(floor)) * progress).unsqueeze(1)
