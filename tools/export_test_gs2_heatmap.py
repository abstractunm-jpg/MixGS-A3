#!/usr/bin/env python3
"""Export test-view GS2 density and error maps from a MixGS+A checkpoint.

This is analysis-only: it restores the train checkpoint in memory and uses the
same prefilter -> MixGS decode -> render_mix path as train_mixgs.py's test
evaluation.  It never changes the checkpoint, Gaussian state, or training
outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def build_weighted_heatmap(
    width: int,
    height: int,
    xs: np.ndarray,
    ys: np.ndarray,
    weights: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Accumulate activation-weighted projected points with a Gaussian kernel."""
    if sigma <= 0:
        raise ValueError("heatmap sigma must be positive")
    heatmap = np.zeros((height, width), dtype=np.float32)
    if xs.size == 0:
        return heatmap

    pixel_x = np.rint(xs).astype(np.int64)
    pixel_y = np.rint(ys).astype(np.int64)
    valid = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & np.isfinite(weights)
        & (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )
    np.add.at(heatmap, (pixel_y[valid], pixel_x[valid]), weights[valid].astype(np.float32))
    radius = max(1, math.ceil(3.0 * sigma))
    kernel_size = 2 * radius + 1
    return cv2.GaussianBlur(heatmap, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma)


def _pearson(values_a: np.ndarray, values_b: np.ndarray) -> float:
    if values_a.size < 2:
        return float("nan")
    centered_a = values_a - values_a.mean()
    centered_b = values_b - values_b.mean()
    denominator = math.sqrt(float(np.dot(centered_a, centered_a) * np.dot(centered_b, centered_b)))
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(np.dot(centered_a, centered_b) / denominator)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-indexed average ranks without requiring SciPy."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def compute_spatial_metrics(error_raw: np.ndarray, heatmap_raw: np.ndarray) -> dict[str, float]:
    """Compute raw-map correlations and high-error-region GS2 enrichment."""
    if error_raw.shape != heatmap_raw.shape:
        raise ValueError("error and heatmap arrays must have identical shapes")
    valid = np.isfinite(error_raw) & np.isfinite(heatmap_raw)
    errors = error_raw[valid].astype(np.float64, copy=False)
    heats = heatmap_raw[valid].astype(np.float64, copy=False)
    if errors.size == 0:
        return {
            "pearson": float("nan"),
            "spearman": float("nan"),
            "enrichment_top10": float("nan"),
            "enrichment_top20": float("nan"),
        }

    mean_heat = float(heats.mean())

    def enrichment(fraction: float) -> float:
        count = max(1, math.ceil(errors.size * fraction))
        high_error_indices = np.argpartition(errors, -count)[-count:]
        return float(heats[high_error_indices].mean() / (mean_heat + 1e-12))

    return {
        "pearson": _pearson(errors, heats),
        "spearman": _pearson(_average_ranks(errors), _average_ranks(heats)),
        "enrichment_top10": enrichment(0.10),
        "enrichment_top20": enrichment(0.20),
    }


def _normalize_for_display(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    maximum = float(finite.max()) if finite.size else 0.0
    if maximum <= 0.0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values / maximum * 255.0, 0, 255).astype(np.uint8)


def colorize_raw(values: np.ndarray, color_map: int) -> np.ndarray:
    """Colorize per-image normalized data and return RGB uint8 pixels."""
    bgr = cv2.applyColorMap(_normalize_for_display(values), color_map)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_rgb_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write image: {path}")


def _label_image(image: np.ndarray, label: str) -> np.ndarray:
    labeled = image.copy()
    cv2.putText(labeled, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(labeled, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
    return labeled


def make_panel(gt: np.ndarray, render: np.ndarray, error: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Build the requested labeled 2x2 RGB panel."""
    expected_shape = gt.shape
    if any(image.shape != expected_shape for image in (render, error, heatmap)):
        raise ValueError("all panel quadrants must have the same shape")
    return np.vstack(
        [
            np.hstack([_label_image(gt, "GT"), _label_image(render, "Render")]),
            np.hstack([_label_image(error, "Abs Error"), _label_image(heatmap, "GS2 Heatmap")]),
        ]
    )


def _safe_stem(view_id: int, image_name: str) -> str:
    clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(image_name).stem)
    return f"{view_id:03d}_{clean_name or 'view'}"


def _tensor_to_float_rgb(tensor: Any) -> np.ndarray:
    return tensor.detach().float().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()


def _float_rgb_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def project_world_points_to_image(points: Any, full_proj_transform: Any, width: int, height: int) -> tuple[Any, Any, Any]:
    """Project using this repository's row-vector `points_h @ full_proj` convention."""
    import torch

    points_h = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    clip = points_h @ full_proj_transform
    clip_w = clip[:, 3]
    ndc = clip[:, :3] / clip_w.unsqueeze(1).clamp_min(1e-8)
    pixel_x = (ndc[:, 0] + 1.0) * 0.5 * (width - 1)
    pixel_y = (ndc[:, 1] + 1.0) * 0.5 * (height - 1)
    valid = (
        torch.isfinite(ndc).all(dim=1)
        & (clip_w > 0)
        & (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )
    return pixel_x, pixel_y, valid


def verify_projection_convention(viewpoint: dict[str, Any], visible_xyz: Any) -> float:
    """Check the project row-vector convention against the camera's own matrices."""
    import torch

    world_view = viewpoint["world_view_transform"]
    full_proj = viewpoint["full_proj_transform"]
    width = int(viewpoint["image_width"])
    height = int(viewpoint["image_height"])
    view_to_world = torch.linalg.inv(world_view)
    central_view_point = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=world_view.device, dtype=world_view.dtype)
    central_world_h = central_view_point @ view_to_world
    central_world = central_world_h[:, :3] / central_world_h[:, 3:4]
    center_x, center_y, center_valid = project_world_points_to_image(central_world, full_proj, width, height)
    if not bool(center_valid.item()):
        raise RuntimeError("Camera forward point did not project into the image")
    if abs(float(center_x.item()) - (width - 1) * 0.5) > 1.0 or abs(float(center_y.item()) - (height - 1) * 0.5) > 1.0:
        raise RuntimeError("Camera forward point did not project to the image center")

    axis_view_points = torch.tensor(
        [[0.1, 0.0, 1.0, 1.0], [0.0, 0.1, 1.0, 1.0]], device=world_view.device, dtype=world_view.dtype
    )
    axis_world_h = axis_view_points @ view_to_world
    axis_world = axis_world_h[:, :3] / axis_world_h[:, 3:4]
    axis_x, axis_y, axis_valid = project_world_points_to_image(axis_world, full_proj, width, height)
    if not bool(axis_valid.all().item()) or float(axis_x[0].item()) <= float(center_x.item()) or float(axis_y[1].item()) <= float(center_y.item()):
        raise RuntimeError("Camera x/y projection-axis sanity check failed")

    if visible_xyz.numel() == 0:
        return 0.0
    _, _, visible_valid = project_world_points_to_image(visible_xyz, full_proj, width, height)
    valid_fraction = float(visible_valid.float().mean().item())
    if valid_fraction <= 0.5:
        raise RuntimeError(f"Projection sanity check failed: only {valid_fraction:.1%} of prefiltered points project in frame")
    return valid_fraction


def _load_runtime(config_path: Path, checkpoint_path: Path) -> tuple[Any, Any, Any, Any, list[Any], int]:
    """Restore the exact training checkpoint state without constructing a writing Scene."""
    import torch
    import yaml

    from scene import MixGSModel
    from scene.datasets import GSDataset
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.general_utils import parse_cfg

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=yaml.FullLoader)
    dataset, opt, pipe = parse_cfg(config, argparse.Namespace())
    modules = __import__("scene")
    gaussians = getattr(modules, dataset.model_config["name"])(dataset.sh_degree, **dataset.model_config["kwargs"])
    mixgs = MixGSModel(
        hash_args=dataset.hash_args,
        fine_hash_args=dataset.fine_hash_args,
        net_args=dataset.network_args,
        growth_args=dataset.growth_args,
    )
    mixgs.train_setting(opt)
    gaussians.training_setup(opt)

    checkpoint_data = torch.load(checkpoint_path, map_location="cuda")
    if not isinstance(checkpoint_data, tuple) or len(checkpoint_data) != 3:
        raise RuntimeError("Expected checkpoint tuple: (model_params, mixgs_state, iteration)")
    model_params, mixgs_state, iteration = checkpoint_data
    if set(mixgs_state) != {"encoder", "decoder", "optimizer", "growth"}:
        raise RuntimeError("Checkpoint does not contain the required MixGS training state")
    gaussians.restore(model_params, opt)
    mixgs.initialize_growth(gaussians.get_xyz.shape[0], gaussians.get_xyz.device)
    mixgs.load_training_state_dict(mixgs_state)
    mixgs.encoder.eval()
    mixgs.decoder.eval()

    if dataset.block_id >= 0:
        raise RuntimeError("Block-partitioned datasets are not supported by this analysis script")
    if not (Path(dataset.source_path) / "sparse").exists():
        raise RuntimeError("This analysis script currently expects the project's COLMAP dataset layout")
    scene_info = sceneLoadTypeCallbacks["Colmap"](
        dataset.source_path, dataset.images, dataset.eval, dataset.llffhold, partition=None
    )
    test_dataset = GSDataset(scene_info.test_cameras, None, dataset, pipe)
    return dataset, pipe, gaussians, mixgs, test_dataset, int(iteration)


def _write_metadata(output_dir: Path, metadata: dict[str, Any]) -> None:
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    summary = metadata["overall_summary"]
    lines = [f"{key}: {value}" for key, value in summary.items()]
    (output_dir / "overall_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _create_archive(output_dir: Path) -> Path:
    archive_path = output_dir.with_suffix(".zip")
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing archive: {archive_path}")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))
    return archive_path


def export_views(args: argparse.Namespace) -> None:
    import torch

    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing analysis directory: {output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the project's renderer and checkpoint tensors run on CUDA")

    output_dirs = {
        "gt": output_dir / "gt",
        "render": output_dir / "render",
        "error_png": output_dir / "error" / "png",
        "error_raw": output_dir / "error" / "raw",
        "heat_png": output_dir / "heatmap" / "png",
        "heat_raw": output_dir / "heatmap" / "raw",
        "overlay": output_dir / "heatmap_overlay",
        "panel": output_dir / "panel",
    }
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=False)

    dataset, pipe, gaussians, mixgs, test_dataset, iteration = _load_runtime(config_path, checkpoint_path)
    background = torch.tensor(
        [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device="cuda",
    )
    global_base_count = int(gaussians.get_xyz.shape[0])
    global_gs2_count = int(mixgs.growth_manager.grown_mask.sum().item())
    rows: list[dict[str, Any]] = []
    selected_views = range(len(test_dataset)) if args.max_views is None else range(min(args.max_views, len(test_dataset)))

    from gaussian_renderer import prefilter_voxel, render_mix

    with torch.no_grad():
        for view_id in selected_views:
            viewpoint, gt_tensor = test_dataset[view_id]
            width = int(viewpoint["image_width"])
            height = int(viewpoint["image_height"])
            vis_mask = prefilter_voxel(viewpoint, gaussians, pipe, background)
            visible_global_ids = torch.nonzero(vis_mask, as_tuple=False).squeeze(1)
            grown_visible = mixgs.growth_manager.grown_mask[visible_global_ids]
            fine_visible = mixgs.growth_manager.fine_mask[visible_global_ids]
            gs2_activation = mixgs.gs2_activation(visible_global_ids[grown_visible], iteration)
            hash_input = [
                gaussians.get_xyz[vis_mask].detach(),
                gaussians.get_scaling[vis_mask].detach(),
                gaussians.get_rotation[vis_mask].detach(),
            ]
            decoded_data = mixgs.step(
                hash_input,
                viewpoint["world_view_transform"][-1, :-1],
                visible_global_ids=visible_global_ids,
                gs2_visible_mask=grown_visible,
                gs2_activation=gs2_activation,
                fine_visible_mask=fine_visible,
            )
            rendering = render_mix(viewpoint, gaussians, pipe, background, vis_mask, decoded_data)["render"]

            # Exact GS2 placement used by gaussian_renderer.render_mix.
            gs2_means3d = hash_input[0][grown_visible] + gaussians.get_offset2[vis_mask][grown_visible]
            projection_valid_fraction = verify_projection_convention(viewpoint, hash_input[0])
            projected_x, projected_y, projected_valid = project_world_points_to_image(
                gs2_means3d, viewpoint["full_proj_transform"], width, height
            )
            valid_x = projected_x[projected_valid].detach().cpu().numpy()
            valid_y = projected_y[projected_valid].detach().cpu().numpy()
            valid_weights = gs2_activation.reshape(-1)[projected_valid].detach().cpu().numpy()
            heatmap_raw = build_weighted_heatmap(width, height, valid_x, valid_y, valid_weights, args.heat_sigma)

            gt_float = _tensor_to_float_rgb(gt_tensor[:3])
            render_float = _tensor_to_float_rgb(rendering)
            gt_rgb = _float_rgb_to_uint8(gt_float)
            render_rgb = _float_rgb_to_uint8(render_float)
            error_raw = np.mean(np.abs(render_float - gt_float), axis=2, dtype=np.float32)
            error_color = colorize_raw(error_raw, cv2.COLORMAP_JET)
            heatmap_color = colorize_raw(heatmap_raw, cv2.COLORMAP_TURBO)
            overlay = cv2.addWeighted(gt_rgb, 0.65, heatmap_color, 0.35, 0.0)
            panel = make_panel(gt_rgb, render_rgb, error_color, heatmap_color)
            metrics = compute_spatial_metrics(error_raw, heatmap_raw)
            stem = _safe_stem(view_id, str(viewpoint["image_name"]))

            _write_rgb_png(output_dirs["gt"] / f"{stem}.png", gt_rgb)
            _write_rgb_png(output_dirs["render"] / f"{stem}.png", render_rgb)
            _write_rgb_png(output_dirs["error_png"] / f"{stem}.png", error_color)
            _write_rgb_png(output_dirs["heat_png"] / f"{stem}.png", heatmap_color)
            _write_rgb_png(output_dirs["overlay"] / f"{stem}.png", overlay)
            _write_rgb_png(output_dirs["panel"] / f"{stem}.png", panel)
            np.save(output_dirs["error_raw"] / f"{stem}.npy", error_raw)
            np.save(output_dirs["heat_raw"] / f"{stem}.npy", heatmap_raw)

            activation_values = gs2_activation.reshape(-1)
            activation_min = float(activation_values.min().item()) if activation_values.numel() else float("nan")
            activation_mean = float(activation_values.mean().item()) if activation_values.numel() else float("nan")
            activation_max = float(activation_values.max().item()) if activation_values.numel() else float("nan")
            row = {
                "view_id": view_id,
                "image_name": str(viewpoint["image_name"]),
                "width": width,
                "height": height,
                "visible_base_count": int(visible_global_ids.numel()),
                "visible_gs2_count": int(grown_visible.sum().item()),
                "visible_gs2_ratio": float(grown_visible.float().mean().item()) if visible_global_ids.numel() else 0.0,
                "mean_abs_error": float(error_raw.mean()),
                "median_abs_error": float(np.median(error_raw)),
                "p90_abs_error": float(np.quantile(error_raw, 0.90)),
                "gs2_heat_mean": float(heatmap_raw.mean()),
                "gs2_heat_max": float(heatmap_raw.max()),
                "gs2_heat_sum": float(heatmap_raw.sum()),
                "error_heat_pearson": metrics["pearson"],
                "error_heat_spearman": metrics["spearman"],
                "gs2_enrichment_top10": metrics["enrichment_top10"],
                "gs2_enrichment_top20": metrics["enrichment_top20"],
                "gs2_activation_min": activation_min,
                "gs2_activation_mean": activation_mean,
                "gs2_activation_max": activation_max,
                "projected_gs2_valid_count": int(projected_valid.sum().item()),
                "prefilter_projection_valid_fraction": projection_valid_fraction,
            }
            rows.append(row)
            print(json.dumps(row, allow_nan=True))

    fieldnames = list(rows[0]) if rows else ["view_id", "image_name"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    def aggregate(name: str, reducer: Any) -> float:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        return float(reducer(finite)) if finite.size else float("nan")

    overall_summary = {
        "checkpoint_iteration": iteration,
        "base_gs_count": global_base_count,
        "total_grown_gs2_count": global_gs2_count,
        "global_gs2_base_ratio": global_gs2_count / global_base_count if global_base_count else float("nan"),
        "number_of_test_cameras_analyzed": len(rows),
        "number_of_test_cameras_total": len(test_dataset),
        "mean_visible_gs2_count": aggregate("visible_gs2_count", np.mean),
        "mean_visible_gs2_ratio": aggregate("visible_gs2_ratio", np.mean),
        "mean_pearson_correlation": aggregate("error_heat_pearson", np.mean),
        "median_pearson_correlation": aggregate("error_heat_pearson", np.median),
        "mean_spearman_correlation": aggregate("error_heat_spearman", np.mean),
        "median_spearman_correlation": aggregate("error_heat_spearman", np.median),
        "mean_gs2_enrichment_top10": aggregate("gs2_enrichment_top10", np.mean),
        "mean_gs2_enrichment_top20": aggregate("gs2_enrichment_top20", np.mean),
    }
    _write_metadata(
        output_dir,
        {
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "heat_sigma": args.heat_sigma,
            "activation_source": "MixGSModel.gs2_activation at checkpoint iteration",
            "gs2_means_formula": "xyz[vis_mask][grown_visible] + get_offset2[vis_mask][grown_visible]",
            "projection_convention": "row-vector homogeneous points @ full_proj_transform",
            "overall_summary": overall_summary,
        },
    )
    if args.zip:
        print(f"Created archive: {_create_archive(output_dir)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export GS2 heatmaps from a MixGS+A train checkpoint")
    parser.add_argument("--config", required=True, help="MixGS+A YAML config")
    parser.add_argument("--checkpoint", required=True, help="Triple-format training checkpoint")
    parser.add_argument(
        "--output_dir",
        default="analysis/saint_joseph_a_bold_100k_gs2",
        help="New output directory; an existing directory is never overwritten",
    )
    parser.add_argument("--heat_sigma", type=float, default=6.0, help="Gaussian heatmap sigma in pixels")
    parser.add_argument("--max_views", type=int, default=None, help="Analyze only the first N test cameras")
    parser.add_argument("--zip", action="store_true", help="Create an archive beside output_dir after analysis")
    args = parser.parse_args()
    if args.max_views is not None and args.max_views <= 0:
        parser.error("--max_views must be positive")
    if args.heat_sigma <= 0:
        parser.error("--heat_sigma must be positive")
    return args


if __name__ == "__main__":
    export_views(parse_args())
