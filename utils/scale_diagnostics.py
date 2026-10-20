import torch


_QUANTILES = {
    "p01": 0.01,
    "p05": 0.05,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p95": 0.95,
    "p99": 0.99,
}


def _validate_matrix(name, tensor, columns, rows=None):
    if tensor.ndim != 2 or tensor.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}]")
    if rows is not None and tensor.shape[0] != rows:
        raise ValueError("A3 diagnostic tensors must have the same number of Gaussians")


def _distribution(values, prefix):
    values = values.detach().to(dtype=torch.float64, device="cpu").flatten()
    finite = torch.isfinite(values)
    finite_values = values[finite]
    result = {
        f"{prefix}_nonfinite_fraction": float((~finite).double().mean().item()),
    }
    if finite_values.numel() == 0:
        result.update({f"{prefix}_{key}": float("nan") for key in ("min", "p01", "p50", "p99", "max")})
        return result
    result.update({
        f"{prefix}_min": float(finite_values.min().item()),
        f"{prefix}_p01": float(torch.quantile(finite_values, 0.01).item()),
        f"{prefix}_p50": float(torch.quantile(finite_values, 0.50).item()),
        f"{prefix}_p99": float(torch.quantile(finite_values, 0.99).item()),
        f"{prefix}_max": float(finite_values.max().item()),
    })
    return result


@torch.no_grad()
def summarize_a3_attributes(
        raw_scaling,
        scale_ratio,
        scaling,
        color,
        opacity,
        live_coarse_scale,
        reference_scale,
        ratio_min,
        ratio_max,
):
    """Summarize A3 attributes for one visible set without changing tensors."""
    _validate_matrix("raw_scaling", raw_scaling, 3)
    rows = raw_scaling.shape[0]
    if rows == 0:
        raise ValueError("A3 diagnostic tensors must contain at least one Gaussian")
    for name, tensor, columns in (
        ("scale_ratio", scale_ratio, 3),
        ("scaling", scaling, 3),
        ("color", color, 3),
        ("opacity", opacity, 1),
        ("live_coarse_scale", live_coarse_scale, 3),
        ("reference_scale", reference_scale, 3),
    ):
        _validate_matrix(name, tensor, columns, rows=rows)
    if not 0.0 < float(ratio_min) < float(ratio_max):
        raise ValueError("ratio bounds must satisfy 0 < min < max")

    raw_scaling = raw_scaling.detach()
    scale_ratio = scale_ratio.detach()
    scaling = scaling.detach()
    color = color.detach()
    opacity = opacity.detach()
    live_reference_ratio = live_coarse_scale.detach() / reference_scale.detach()
    near_width = 0.01 * (float(ratio_max) - float(ratio_min))

    result = {"gaussian_count": int(rows)}
    result.update(_distribution(raw_scaling, "raw_scale"))
    result.update(_distribution(scale_ratio, "scale_ratio"))
    result.update(_distribution(scaling, "actual_scale"))
    result.update(_distribution(color, "rgb"))
    result.update(_distribution(opacity, "opacity"))
    result.update(_distribution(live_reference_ratio, "live_reference_ratio"))
    result.update({
        "actual_scale_nonpositive_axis_fraction": float((scaling <= 0).double().mean().item()),
        "scale_ratio_near_lower_fraction": float(
            (scale_ratio <= float(ratio_min) + near_width).double().mean().item()
        ),
        "scale_ratio_near_upper_fraction": float(
            (scale_ratio >= float(ratio_max) - near_width).double().mean().item()
        ),
        "rgb_gt_0_90_fraction": float((color > 0.90).double().mean().item()),
        "rgb_gt_0_98_fraction": float((color > 0.98).double().mean().item()),
        "rgb_lt_0_02_fraction": float((color < 0.02).double().mean().item()),
        "opacity_gt_0_98_fraction": float((opacity > 0.98).double().mean().item()),
        "opacity_lt_0_01_fraction": float((opacity < 0.01).double().mean().item()),
    })
    return result


@torch.no_grad()
def summarize_scale_tensor(raw_scales, scale_min):
    """Summarize view-weighted decoded Gaussian scales without changing them."""
    if raw_scales.ndim != 2 or raw_scales.shape[1] != 3:
        raise ValueError("decoded scales must have shape [N, 3]")
    if raw_scales.shape[0] == 0:
        raise ValueError("decoded scales must contain at least one Gaussian")

    raw_scales = raw_scales.detach().to(dtype=torch.float64, device="cpu")
    rendered_scales = torch.clamp_min(raw_scales, float(scale_min))
    raw_axes = raw_scales.flatten()
    rendered_axes = rendered_scales.flatten()
    rendered_geomean = rendered_scales.prod(dim=1).pow(1.0 / 3.0)

    result = {
        "gaussian_count": int(raw_scales.shape[0]),
        "axis_count": int(raw_axes.numel()),
        "scale_min": float(scale_min),
        "raw_nonpositive_axis_fraction": float((raw_axes <= 0).double().mean().item()),
        "raw_any_nonpositive_gaussian_fraction": float(
            (raw_scales <= 0).any(dim=1).double().mean().item()
        ),
        "rendered_floor_axis_fraction": float(
            (rendered_axes <= float(scale_min)).double().mean().item()
        ),
        "raw_axis_min": float(raw_axes.min().item()),
        "raw_axis_max": float(raw_axes.max().item()),
        "rendered_axis_min": float(rendered_axes.min().item()),
        "rendered_axis_max": float(rendered_axes.max().item()),
    }
    for label, quantile in _QUANTILES.items():
        result[f"raw_axis_{label}"] = float(torch.quantile(raw_axes, quantile).item())
        result[f"rendered_axis_{label}"] = float(torch.quantile(rendered_axes, quantile).item())
        result[f"rendered_geomean_{label}"] = float(
            torch.quantile(rendered_geomean, quantile).item()
        )
    return result
