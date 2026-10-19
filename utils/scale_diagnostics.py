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
