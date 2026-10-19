import json
import math
from argparse import Namespace
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from gaussian_renderer import prefilter_voxel, render_mix
from scene import GaussianModel, LargeScene, MixGSModel
from scene.datasets import GSDataset
from utils.general_utils import parse_cfg, safe_state


CONFIG = Path("config/saint_joseph_mixgs_a2_100k_aabb_local_eval.yaml")
MODEL_ROOT = Path("output/saint_joseph_mixgs_a2_100k_aabb_analysis").resolve()
ITERATION = 100000


def values(tensor):
    return tensor.detach().float().cpu().numpy().reshape(-1)


def describe(array):
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    q = np.quantile(array, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "p01": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "p50": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "max": float(array.max()),
    }


def fractions(array, thresholds, op):
    array = np.asarray(array)
    return {str(threshold): float(op(array, threshold).mean()) for threshold in thresholds}


def point_stats(points):
    points = np.asarray(points, dtype=np.float64)
    return {
        "count": int(points.shape[0]),
        "min_xyz": points.min(axis=0).tolist(),
        "p05_xyz": np.quantile(points, 0.05, axis=0).tolist(),
        "median_xyz": np.median(points, axis=0).tolist(),
        "p95_xyz": np.quantile(points, 0.95, axis=0).tolist(),
        "max_xyz": points.max(axis=0).tolist(),
    }


safe_state(True)
with CONFIG.open() as handle:
    cfg = yaml.load(handle, Loader=yaml.FullLoader)
dataset, _, pipeline = parse_cfg(cfg, Namespace(model_path=str(MODEL_ROOT)))

gaussians = GaussianModel(dataset.sh_degree)
scene = LargeScene(dataset, gaussians, load_iteration=ITERATION, shuffle=False)
mixgs = MixGSModel(dataset.hash_args, dataset.fine_hash_args, dataset.network_args, dataset.growth_args)
mixgs.load_weights(str(MODEL_ROOT), ITERATION)
mixgs.encoder.eval()
mixgs.decoder.eval()

xyz = gaussians.get_xyz.detach()
offset1 = gaussians.get_offset.detach()
offset2 = gaussians.get_offset2.detach()
gs1_xyz = xyz + offset1
grown = mixgs.growth_manager.grown_mask
fine = mixgs.growth_manager.fine_mask
pending = mixgs.growth_manager.pending_mask
gs2_xyz = xyz[grown] + offset2[grown]

normalized = mixgs.encoder.normalize_hash_coordinates(xyz).detach()
margin = torch.minimum(normalized, 1.0 - normalized).amin(dim=1)
normalized_radius = torch.linalg.vector_norm((normalized - 0.5) * 2.0, dim=1)

base_scale = gaussians.get_scaling.detach()
base_scale_gm = base_scale.prod(dim=1).clamp_min(1.0e-18).pow(1.0 / 3.0)
base_opacity = gaussians.get_opacity.detach().squeeze(1)

spatial = {
    "gs1_centers": point_stats(gs1_xyz.cpu().numpy()),
    "gs2_centers": point_stats(gs2_xyz.cpu().numpy()),
    "grown_fraction": float(grown.float().mean().item()),
    "fine_fraction": float(fine.float().mean().item()),
    "pending_fraction": float(pending.float().mean().item()),
    "hash_boundary_margin": {
        "all": describe(values(margin)),
        "grown": describe(values(margin[grown])),
        "fraction_within_1pct_all": float((margin < 0.01).float().mean().item()),
        "fraction_within_1pct_grown": float((margin[grown] < 0.01).float().mean().item()),
        "fraction_within_5pct_all": float((margin < 0.05).float().mean().item()),
        "fraction_within_5pct_grown": float((margin[grown] < 0.05).float().mean().item()),
    },
    "normalized_radius": {
        "all": describe(values(normalized_radius)),
        "grown": describe(values(normalized_radius[grown])),
    },
    "offset_norm": {
        "gs1": describe(values(torch.linalg.vector_norm(offset1, dim=1))),
        "gs2": describe(values(torch.linalg.vector_norm(offset2[grown], dim=1))),
        "gs2_parent_separation": describe(values(torch.linalg.vector_norm(offset2[grown] - offset1[grown], dim=1))),
    },
    "original_parent_properties": {
        "scale_geomean_all": describe(values(base_scale_gm)),
        "scale_geomean_grown": describe(values(base_scale_gm[grown])),
        "opacity_all": describe(values(base_opacity)),
        "opacity_grown": describe(values(base_opacity[grown])),
    },
}

growth = mixgs.growth_manager
growth_stats = {
    "counts": {
        "original": int(xyz.shape[0]),
        "gs1": int(xyz.shape[0]),
        "fine": int(fine.sum().item()),
        "grown_gs2": int(grown.sum().item()),
        "pending": int(pending.sum().item()),
        "fine_not_grown": int((fine & ~grown).sum().item()),
    },
    "grow_iteration_histogram": {
        str(key): value
        for key, value in sorted(Counter(values(growth.grow_iter[grown]).astype(int)).items())
    },
}
scheduled_events = max(
    (ITERATION - int(dataset.growth_args["start_iter"])) // int(dataset.growth_args["interval"]) + 1,
    0,
)
scheduled_capacity = scheduled_events * int(dataset.growth_args["growth_per_event"])
grow_iterations = growth.grow_iter[grown]
growth_stats["quota"] = {
    "scheduled_events_through_checkpoint": scheduled_events,
    "scheduled_proposal_capacity": scheduled_capacity,
    "fine_allocated": int(fine.sum().item()),
    "proposal_quota_utilization": float(fine.sum().item() / max(scheduled_capacity, 1)),
    "promotion_rate_of_fine": float(grown.sum().item() / max(fine.sum().item(), 1)),
    "promoted_on_interval": int(((grow_iterations % int(dataset.growth_args["interval"])) == 0).sum().item()),
    "promoted_between_intervals": int(((grow_iterations % int(dataset.growth_args["interval"])) != 0).sum().item()),
}
for name in (
    "ema_tail_pressure", "ema_tail_ratio", "view_count", "positive_count",
    "residual_ema", "high_error_coverage_ema", "effective_view_count", "error_positive_count",
):
    metric = getattr(growth, name)
    growth_stats[name] = {
        "all": describe(values(metric)),
        "grown": describe(values(metric[grown])),
        "not_grown": describe(values(metric[~grown])),
    }

collected = {name: [] for name in (
    "gs1_scale_gm", "gs2_scale_gm", "gs1_scale_max", "gs2_scale_max",
    "gs1_anisotropy", "gs2_anisotropy", "gs1_opacity", "gs2_opacity",
    "gs2_parent_scale_ratio", "gs2_parent_opacity_ratio", "gs2_parent_rotation_deg",
    "gs2_parent_color_l1", "gs1_radius_px", "gs2_radius_px",
    "gs1_area_proxy", "gs2_area_proxy", "gs1_contribution_proxy", "gs2_contribution_proxy",
    "gs1_capped_area_proxy", "gs2_capped_area_proxy",
    "gs1_capped_contribution_proxy", "gs2_capped_contribution_proxy",
    "gs1_nonpositive_axis_fraction", "gs2_nonpositive_axis_fraction",
    "gs1_any_zero_scale", "gs2_any_zero_scale", "gs1_all_zero_scale", "gs2_all_zero_scale",
    "gs1_all_zero_opacity", "gs1_nonzero_opacity",
    "gs1_all_zero_capped_contribution", "gs1_nonzero_capped_contribution",
)}
per_view = []
background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
test_dataset = GSDataset(scene.getTestCameras(), scene, dataset, pipeline)
loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

with torch.no_grad():
    for view_index, (camera, _) in enumerate(loader):
        visible = prefilter_voxel(camera, gaussians, pipeline, background)
        ids = torch.nonzero(visible, as_tuple=False).squeeze(1)
        grown_visible = grown[ids]
        fine_visible = fine[ids]
        decoded = mixgs.step(
            [xyz[visible], base_scale[visible], gaussians.get_rotation[visible]],
            camera["world_view_transform"][0][-1, :-1],
            visible_global_ids=ids,
            gs2_visible_mask=grown_visible,
            gs2_activation=torch.ones((int(grown_visible.sum().item()), 1), device="cuda"),
            fine_visible_mask=fine_visible,
        )
        rendered = render_mix(camera, gaussians, pipeline, background, visible, decoded)
        radii = rendered["radii"]
        count1 = int(visible.sum().item())
        count2 = int(grown_visible.sum().item())
        radius1 = radii[:count1]
        radius2 = radii[2 * count1:2 * count1 + count2]
        raster1 = radius1 > 0
        raster2 = radius2 > 0

        raw_scale1 = decoded["d_scaling"]
        scale1 = rendered["scale"]
        opacity1 = decoded["d_opacity"].squeeze(1)
        raw_scale2 = decoded["gs2"]["d_scaling"]
        scale2 = rendered["gs2_scale"]
        opacity2 = decoded["gs2"]["d_opacity"].squeeze(1)
        parent_scale = scale1[grown_visible]
        parent_opacity = opacity1[grown_visible]

        gm1 = scale1.prod(dim=1).clamp_min(1.0e-18).pow(1.0 / 3.0)
        gm2 = scale2.prod(dim=1).clamp_min(1.0e-18).pow(1.0 / 3.0)
        parent_gm = parent_scale.prod(dim=1).clamp_min(1.0e-18).pow(1.0 / 3.0)
        anis1 = scale1.amax(dim=1) / scale1.amin(dim=1).clamp_min(1.0e-8)
        anis2 = scale2.amax(dim=1) / scale2.amin(dim=1).clamp_min(1.0e-8)
        image_pixels = float(camera["image_height"] * camera["image_width"])
        area1 = math.pi * radius1[raster1].float().square()
        area2 = math.pi * radius2[raster2].float().square()
        capped_area1 = area1.clamp_max(image_pixels)
        capped_area2 = area2.clamp_max(image_pixels)

        original_rotation = gaussians.get_rotation[visible]
        rotation1 = F.normalize(original_rotation + decoded["d_rotation"], dim=1)
        rotation2 = F.normalize(original_rotation[grown_visible] + decoded["gs2"]["d_rotation"], dim=1)
        rotation_dot = torch.abs((rotation1[grown_visible] * rotation2).sum(dim=1)).clamp(0.0, 1.0)
        rotation_deg = 2.0 * torch.acos(rotation_dot) * (180.0 / math.pi)
        color1 = torch.sigmoid(decoded["d_color"][grown_visible])
        color2 = torch.sigmoid(decoded["gs2"]["d_color"])

        pairs = {
            "gs1_scale_gm": gm1[raster1],
            "gs2_scale_gm": gm2[raster2],
            "gs1_scale_max": scale1.amax(dim=1)[raster1],
            "gs2_scale_max": scale2.amax(dim=1)[raster2],
            "gs1_anisotropy": anis1[raster1],
            "gs2_anisotropy": anis2[raster2],
            "gs1_opacity": opacity1[raster1],
            "gs2_opacity": opacity2[raster2],
            "gs2_parent_scale_ratio": (gm2 / parent_gm.clamp_min(1.0e-8))[raster2],
            "gs2_parent_opacity_ratio": (opacity2 / parent_opacity.clamp_min(1.0e-8))[raster2],
            "gs2_parent_rotation_deg": rotation_deg[raster2],
            "gs2_parent_color_l1": torch.abs(color2 - color1).mean(dim=1)[raster2],
            "gs1_radius_px": radius1[raster1],
            "gs2_radius_px": radius2[raster2],
            "gs1_area_proxy": area1,
            "gs2_area_proxy": area2,
            "gs1_contribution_proxy": opacity1[raster1] * area1,
            "gs2_contribution_proxy": opacity2[raster2] * area2,
            "gs1_capped_area_proxy": capped_area1,
            "gs2_capped_area_proxy": capped_area2,
            "gs1_capped_contribution_proxy": opacity1[raster1] * capped_area1,
            "gs2_capped_contribution_proxy": opacity2[raster2] * capped_area2,
            "gs1_nonpositive_axis_fraction": (raw_scale1[raster1] <= 0).float(),
            "gs2_nonpositive_axis_fraction": (raw_scale2[raster2] <= 0).float(),
            "gs1_any_zero_scale": (scale1[raster1] <= 0).any(dim=1).float(),
            "gs2_any_zero_scale": (scale2[raster2] <= 0).any(dim=1).float(),
            "gs1_all_zero_scale": (scale1[raster1] <= 0).all(dim=1).float(),
            "gs2_all_zero_scale": (scale2[raster2] <= 0).all(dim=1).float(),
        }
        zero_scale1 = (scale1[raster1] <= 0).all(dim=1)
        pairs["gs1_all_zero_opacity"] = opacity1[raster1][zero_scale1]
        pairs["gs1_nonzero_opacity"] = opacity1[raster1][~zero_scale1]
        pairs["gs1_all_zero_capped_contribution"] = pairs["gs1_capped_contribution_proxy"][zero_scale1]
        pairs["gs1_nonzero_capped_contribution"] = pairs["gs1_capped_contribution_proxy"][~zero_scale1]
        for name, tensor_value in pairs.items():
            collected[name].append(values(tensor_value))

        area1_sum = pairs["gs1_area_proxy"].sum().item()
        area2_sum = pairs["gs2_area_proxy"].sum().item()
        contrib1 = pairs["gs1_contribution_proxy"].sum().item()
        contrib2 = pairs["gs2_contribution_proxy"].sum().item()
        capped_area1_sum = capped_area1.sum().item()
        capped_area2_sum = capped_area2.sum().item()
        capped_contrib1 = pairs["gs1_capped_contribution_proxy"].sum().item()
        capped_contrib2 = pairs["gs2_capped_contribution_proxy"].sum().item()
        per_view.append({
            "view": view_index,
            "prefiltered_gs1": count1,
            "prefiltered_gs2": count2,
            "rasterized_gs1": int(raster1.sum().item()),
            "rasterized_gs2": int(raster2.sum().item()),
            "gs2_to_gs1_raster_count": float(raster2.sum().item() / max(raster1.sum().item(), 1)),
            "gs2_to_gs1_area_proxy": float(area2_sum / max(area1_sum, 1.0e-12)),
            "gs2_to_gs1_contribution_proxy": float(contrib2 / max(contrib1, 1.0e-12)),
            "gs2_to_gs1_capped_area_proxy": float(capped_area2_sum / max(capped_area1_sum, 1.0e-12)),
            "gs2_to_gs1_capped_contribution_proxy": float(capped_contrib2 / max(capped_contrib1, 1.0e-12)),
            "gs1_all_zero_share_of_capped_contribution": float(
                pairs["gs1_all_zero_capped_contribution"].sum().item() / max(capped_contrib1, 1.0e-12)
            ),
        })

arrays = {name: np.concatenate(chunks) for name, chunks in collected.items()}
rendered_stats = {name: describe(array) for name, array in arrays.items()}
rendered_stats["opacity_fractions"] = {
    "gs1_below": fractions(arrays["gs1_opacity"], [0.01, 0.05, 0.1], np.less),
    "gs2_below": fractions(arrays["gs2_opacity"], [0.01, 0.05, 0.1], np.less),
    "gs1_above": fractions(arrays["gs1_opacity"], [0.5, 0.9], np.greater),
    "gs2_above": fractions(arrays["gs2_opacity"], [0.5, 0.9], np.greater),
}
rendered_stats["screen_radius_fractions_above"] = {
    "gs1": fractions(arrays["gs1_radius_px"], [32, 64, 128, 512, 1000], np.greater),
    "gs2": fractions(arrays["gs2_radius_px"], [32, 64, 128, 512, 1000], np.greater),
}
rendered_stats["per_view_summary"] = {
    key: describe([row[key] for row in per_view])
    for key in per_view[0] if key != "view"
}

report = {
    "iteration": ITERATION,
    "evaluation_views": len(per_view),
    "spatial": spatial,
    "growth": growth_stats,
    "rendered_view_weighted": rendered_stats,
    "per_view": per_view,
}
(MODEL_ROOT / "gs1_gs2_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

# Spatial projections.
rng = np.random.default_rng(7)
points1 = gs1_xyz.cpu().numpy()
points2 = gs2_xyz.cpu().numpy()
sample1 = points1[rng.choice(points1.shape[0], min(70000, points1.shape[0]), replace=False)]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
for ax, dims, labels in zip(axes, ((0, 1), (0, 2), (1, 2)), (("X", "Y"), ("X", "Z"), ("Y", "Z"))):
    ax.scatter(sample1[:, dims[0]], sample1[:, dims[1]], s=0.4, c="#58758b", alpha=0.10, rasterized=True, label="GS1")
    ax.scatter(points2[:, dims[0]], points2[:, dims[1]], s=0.7, c="#d94b3d", alpha=0.30, rasterized=True, label="GS2")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(f"{labels[0]}-{labels[1]} projection")
    ax.grid(alpha=0.15)
axes[0].legend(markerscale=8)
fig.suptitle(f"A2 100k spatial distribution — GS1 {points1.shape[0]:,}, GS2 {points2.shape[0]:,}", fontsize=16)
fig.tight_layout()
fig.savefig(MODEL_ROOT / "gs1_gs2_spatial_distribution.png", dpi=180)
plt.close(fig)

# Property distributions, clipped at the 99.5th percentile only for display.
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
plots = [
    ("3D geometric-mean scale", "gs1_scale_gm", "gs2_scale_gm", True),
    ("Opacity", "gs1_opacity", "gs2_opacity", False),
    ("Projected radius (px)", "gs1_radius_px", "gs2_radius_px", False),
    ("Anisotropy max/min", "gs1_anisotropy", "gs2_anisotropy", True),
]
for ax, (title, key1, key2, logx) in zip(axes.flat[:4], plots):
    first, second = arrays[key1], arrays[key2]
    high = max(np.quantile(first, 0.995), np.quantile(second, 0.995))
    low = min(first.min(), second.min())
    if logx:
        low = max(low, 1.0e-8)
        bins = np.geomspace(low, high, 80)
        ax.set_xscale("log")
    else:
        bins = np.linspace(low, high, 80)
    ax.hist(first, bins=bins, density=True, alpha=0.55, label="GS1", color="#58758b")
    ax.hist(second, bins=bins, density=True, alpha=0.55, label="GS2", color="#d94b3d")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.15)

ax = axes.flat[4]
ax.hist(arrays["gs2_parent_scale_ratio"], bins=np.linspace(0, np.quantile(arrays["gs2_parent_scale_ratio"], 0.995), 80), alpha=0.65, label="scale ratio")
ax.hist(arrays["gs2_parent_opacity_ratio"], bins=np.linspace(0, 1, 80), alpha=0.65, label="opacity ratio")
ax.set_title("GS2 / parent GS1 ratios")
ax.legend()
ax.grid(alpha=0.15)

ax = axes.flat[5]
iterations = np.array(list(map(int, growth_stats["grow_iteration_histogram"].keys())))
counts = np.array(list(growth_stats["grow_iteration_histogram"].values()))
ax.bar(iterations, counts, width=700, color="#d94b3d")
ax.set_title("GS2 promotions by iteration")
ax.set_xlabel("iteration")
ax.set_ylabel("count")
ax.grid(alpha=0.15)
fig.suptitle("A2 100k GS1 / GS2 rendered-property distributions (31 test views)", fontsize=16)
fig.tight_layout()
fig.savefig(MODEL_ROOT / "gs1_gs2_property_distributions.png", dpi=180)
plt.close(fig)

print(json.dumps({
    "counts": growth_stats["counts"],
    "spatial": spatial,
    "rendered_view_weighted": rendered_stats,
}, indent=2))
