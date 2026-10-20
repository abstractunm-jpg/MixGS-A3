import torch
from scene.network import GSDecoder, GSEncoder
from scene.progressive_growth import (
    compose_inherited_gs2,
    compose_refined_gs1,
    progressive_activation,
    weighted_growth_score,
)
import os
from utils.system_utils import searchForMaxIteration
from utils.general_utils import get_expon_lr_func
from utils.a3_parameterization import positive_scale_from_reference


class GrowthManager:
    """Own tail statistics and irreversible GS2 growth state by global Gaussian ID.

    The hook is attached to the decoder's spatial input.  It reduces the
    transient [B, num_levels * level_dim] gradient immediately, retaining
    only per-Gaussian T/P scalars until the training loop consumes them.
    """

    def __init__(self, num_levels, level_dim, growth_args, tail_start=24):
        self.tail_end = 32
        if num_levels < self.tail_end:
            raise ValueError("Tail sensitivity requires levels L24 through L31")
        self.num_levels = num_levels
        self.level_dim = level_dim
        self.tail_start = tail_start
        required_args = {
            "start_iter", "stop_iter", "interval", "min_views", "tail_threshold",
            "tail_ratio_threshold", "persistence_threshold", "max_growth_ratio",
            "growth_per_event", "ema_beta", "warmup_iters",
        }
        missing_args = required_args.difference(growth_args)
        if missing_args:
            raise ValueError(f"growth_args is missing: {sorted(missing_args)}")
        if growth_args["interval"] <= 0 or growth_args["warmup_iters"] <= 0:
            raise ValueError("growth interval and warmup_iters must be positive")
        if not 0 <= growth_args["max_growth_ratio"] <= 1:
            raise ValueError("max_growth_ratio must be in [0, 1]")
        self.args = growth_args
        self.ema_beta = growth_args["ema_beta"]
        self.growth_signal = growth_args.get("growth_signal", "tail")
        if self.growth_signal not in {"tail", "residual", "residual_tail", "weighted"}:
            raise ValueError("growth_signal must be one of: tail, residual, residual_tail, weighted")
        self.uses_residual = self.growth_signal in {"residual", "residual_tail", "weighted"}
        if self.uses_residual:
            residual_args = {
                "residual_abs_threshold", "residual_gate_threshold", "residual_percentile", "coverage_threshold",
                "residual_persistence_threshold", "residual_min_views",
                "footprint_radius_scale", "footprint_min_radius", "residual_chunk_size",
            }
            missing_residual_args = residual_args.difference(growth_args)
            if missing_residual_args:
                raise ValueError(f"residual growth_args is missing: {sorted(missing_residual_args)}")
            if not 0.0 <= growth_args["residual_percentile"] <= 1.0:
                raise ValueError("residual_percentile must be in [0, 1]")
            if growth_args["residual_min_views"] <= 0 or growth_args["residual_chunk_size"] <= 0:
                raise ValueError("residual_min_views and residual_chunk_size must be positive")
        if self.growth_signal == "weighted":
            weighted_args = {
                "growth_score_threshold", "growth_weights", "incubation_iters",
                "promotion_score_threshold", "promotion_retention_threshold",
            }
            missing_weighted_args = weighted_args.difference(growth_args)
            if missing_weighted_args:
                raise ValueError(f"weighted growth_args is missing: {sorted(missing_weighted_args)}")
            if not 0.0 <= growth_args["growth_score_threshold"] <= 1.0:
                raise ValueError("growth_score_threshold must be in [0, 1]")
            if growth_args["incubation_iters"] <= 0:
                raise ValueError("incubation_iters must be positive")
            for name in ("promotion_score_threshold", "promotion_retention_threshold"):
                if not 0.0 <= growth_args[name] <= 1.0:
                    raise ValueError(f"{name} must be in [0, 1]")
            empty = torch.empty(0)
            weighted_growth_score(empty, empty, empty, empty, empty, empty, growth_args["growth_weights"])
            self.growth_references = {
                "tail_pressure": growth_args["tail_threshold"],
                "tail_ratio": growth_args["tail_ratio_threshold"],
                "residual": growth_args["residual_gate_threshold"],
                "coverage": growth_args["coverage_threshold"],
                "persistence": min(
                    growth_args["persistence_threshold"],
                    growth_args["residual_persistence_threshold"],
                ),
            }
            weighted_growth_score(
                empty, empty, empty, empty, empty, empty,
                growth_args["growth_weights"], references=self.growth_references,
            )
        self.ema_tail_pressure = None
        self.ema_tail_ratio = None
        self.view_count = None
        self.positive_count = None
        self.residual_ema = None
        self.high_error_coverage_ema = None
        self.effective_view_count = None
        self.error_positive_count = None
        self.grown_mask = None
        self.grow_iter = None
        self.fine_mask = None
        self.pending_mask = None
        self.fine_iter = None
        self.proposal_score = None
        self._pending = None
        self._last_candidate_count = 0
        self._last_proposed_ids = None

    def reset(self, num_gaussians, device):
        self.ema_tail_pressure = torch.zeros(num_gaussians, device=device)
        self.ema_tail_ratio = torch.zeros(num_gaussians, device=device)
        self.view_count = torch.zeros(num_gaussians, device=device, dtype=torch.long)
        self.positive_count = torch.zeros(num_gaussians, device=device, dtype=torch.long)
        self.residual_ema = torch.zeros(num_gaussians, device=device)
        self.high_error_coverage_ema = torch.zeros(num_gaussians, device=device)
        self.effective_view_count = torch.zeros(num_gaussians, device=device, dtype=torch.long)
        self.error_positive_count = torch.zeros(num_gaussians, device=device, dtype=torch.long)
        self.grown_mask = torch.zeros(num_gaussians, device=device, dtype=torch.bool)
        self.grow_iter = torch.full((num_gaussians,), -1, device=device, dtype=torch.long)
        self.fine_mask = torch.zeros(num_gaussians, device=device, dtype=torch.bool)
        self.pending_mask = torch.zeros(num_gaussians, device=device, dtype=torch.bool)
        self.fine_iter = torch.full((num_gaussians,), -1, device=device, dtype=torch.long)
        self.proposal_score = torch.zeros(num_gaussians, device=device)
        self._pending = None
        self._last_candidate_count = 0
        self._last_proposed_ids = torch.empty(0, device=device, dtype=torch.long)

    def register(self, spatial_h, global_ids):
        """Register exactly one gradient hook for the current training view."""
        expected_dim = self.num_levels * self.level_dim
        if spatial_h.ndim != 2 or spatial_h.shape[1] != expected_dim:
            raise RuntimeError(
                f"Expected Base Hash feature [B, {expected_dim}], got {tuple(spatial_h.shape)}"
            )
        if global_ids.ndim != 1 or global_ids.shape[0] != spatial_h.shape[0]:
            raise RuntimeError("Global Gaussian IDs must align with Base Hash feature rows")
        if global_ids.numel() == 0:
            self._pending = None
            return
        if not spatial_h.requires_grad:
            self._pending = None
            return

        # This is a view of the forward activation, not a second forward result.
        feature = spatial_h.detach()
        ids = global_ids.detach()
        self._pending = None

        def reduce_sensitivity(grad):
            with torch.no_grad():
                per_level = (feature.float() * grad.detach().float()).reshape(
                    -1, self.num_levels, self.level_dim
                ).norm(dim=-1)
                tail = per_level[:, self.tail_start:self.tail_end]
                tail_pressure = tail.mean(dim=1)
                tail_ratio = tail.sum(dim=1) / per_level.sum(dim=1).clamp_min(1e-12)
                # Preserve the finite-value formula while preventing one bad
                # backward value from poisoning persistent growth statistics.
                tail_pressure = torch.nan_to_num(tail_pressure, nan=0.0, posinf=0.0, neginf=0.0)
                tail_ratio = torch.nan_to_num(tail_ratio, nan=0.0, posinf=0.0, neginf=0.0)
                # Do not retain the [B, 64] gradient or a computation graph.
                self._pending = (ids, tail_pressure, tail_ratio)
            return grad

        spatial_h.register_hook(reduce_sensitivity)

    def update(self):
        """Apply the completed hook result to global per-Gaussian statistics."""
        if self._pending is None:
            return None
        if self.ema_tail_pressure is None:
            raise RuntimeError("Tail sensitivity tracker was not initialized")

        ids, tail_pressure, tail_ratio = self._pending
        with torch.no_grad():
            self.ema_tail_pressure[ids] = (
                self.ema_beta * self.ema_tail_pressure[ids]
                + (1.0 - self.ema_beta) * tail_pressure
            )
            self.ema_tail_ratio[ids] = (
                self.ema_beta * self.ema_tail_ratio[ids]
                + (1.0 - self.ema_beta) * tail_ratio
            )
            self.view_count.index_add_(0, ids, torch.ones_like(ids, dtype=self.view_count.dtype))
            positive = torch.logical_and(
                tail_pressure > self.args["tail_threshold"],
                tail_ratio > self.args["tail_ratio_threshold"],
            )
            self.positive_count.index_add_(0, ids, positive.to(self.positive_count.dtype))
            visible_views = self.view_count[ids]
            summary = {
                "visible": int(ids.numel()),
                "tail_pressure_mean": tail_pressure.mean().item(),
                "tail_pressure_median": tail_pressure.median().item(),
                "tail_pressure_max": tail_pressure.max().item(),
                "tail_ratio_mean": tail_ratio.mean().item(),
                "tail_ratio_median": tail_ratio.median().item(),
                "tail_ratio_max": tail_ratio.max().item(),
                "view_count_min": visible_views.min().item(),
                "view_count_mean": visible_views.float().mean().item(),
                "view_count_max": visible_views.max().item(),
            }
        self._pending = None
        return summary

    @staticmethod
    def robust_normalize_tail_pressure(values):
        """Clamp by the candidate 95th percentile to keep one outlier bounded."""
        if values.numel() == 0:
            return values
        reference = torch.quantile(values, 0.95) if values.numel() > 1 else values[0]
        return values.clamp_min(0).clamp_max(reference) / reference.clamp_min(1e-12)

    def persistence(self):
        return self.positive_count.float() / self.view_count.clamp_min(1).float()

    def residual_persistence(self):
        return self.error_positive_count.float() / self.effective_view_count.clamp_min(1).float()

    def weighted_scores(self, ids):
        tail_confidence = (
            self.view_count[ids].float() / float(self.args["min_views"])
        ).clamp(0.0, 1.0)
        residual_confidence = (
            self.effective_view_count[ids].float() / float(self.args["residual_min_views"])
        ).clamp(0.0, 1.0)
        return weighted_growth_score(
            self.ema_tail_pressure[ids] * tail_confidence,
            self.ema_tail_ratio[ids] * tail_confidence,
            self.persistence()[ids] * tail_confidence,
            self.residual_ema[ids] * residual_confidence,
            self.high_error_coverage_ema[ids] * residual_confidence,
            self.residual_persistence()[ids] * residual_confidence,
            self.args["growth_weights"],
            references=self.growth_references,
        )

    @staticmethod
    def _robust_normalize(values):
        if values.numel() == 0:
            return values
        reference = torch.quantile(values, 0.95) if values.numel() > 1 else values[0]
        return values.clamp_min(0).clamp_max(reference) / reference.clamp_min(1e-12)

    @staticmethod
    def _project_base_centers(base_xyz, full_proj_transform, image_height, image_width):
        """Project row-vector world coordinates using the renderer's camera matrix."""
        homogeneous = torch.cat([base_xyz, torch.ones_like(base_xyz[:, :1])], dim=1)
        clip = homogeneous @ full_proj_transform
        ndc = clip[:, :3] / clip[:, 3:].clamp_min(1e-12)
        # Match the repository's verified row-vector projection used by the
        # existing GS2 heatmap exporter: image tensor coordinates grow with NDC.
        x = (ndc[:, 0] + 1.0) * 0.5 * (image_width - 1)
        y = (ndc[:, 1] + 1.0) * 0.5 * (image_height - 1)
        return torch.stack([x, y], dim=1), torch.isfinite(ndc).all(dim=1) & (clip[:, 3] > 0)

    def record_residual(self, error_map, global_ids, base_xyz, base_radii, full_proj_transform):
        """Accumulate detached residual statistics for visible original/Base Gaussians.

        This deliberately uses the renderer's explicit original/Base radii slice,
        rather than inferring IDs from the mixed GS1/Base/GS2 rasterizer arrays.
        A nine-point Gaussian-weighted footprint is a low-intrusion responsibility
        approximation; it is normalized per Gaussian, so large footprints cannot
        win merely by covering more pixels.
        """
        if not self.uses_residual or global_ids.numel() == 0:
            return None
        if error_map.ndim == 3:
            error_map = error_map.squeeze(0)
        if error_map.ndim != 2:
            raise RuntimeError("Residual error map must have shape [H, W]")
        if not (global_ids.shape[0] == base_xyz.shape[0] == base_radii.shape[0]):
            raise RuntimeError("Residual inputs must align with visible Base Gaussian IDs")

        with torch.no_grad():
            error_map = torch.nan_to_num(error_map.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            height, width = error_map.shape
            percentile_threshold = torch.quantile(error_map.flatten(), self.args["residual_percentile"])
            error_threshold = max(float(self.args["residual_abs_threshold"]), float(percentile_threshold.item()))
            centers, finite_projection = self._project_base_centers(
                base_xyz.detach().float(), full_proj_transform.detach().float(), height, width
            )
            radii = base_radii.detach().float() * self.args["footprint_radius_scale"]
            valid = finite_projection & torch.isfinite(radii) & (radii > 0)
            radii = radii.clamp_min(self.args["footprint_min_radius"])

            # Center plus a ring at one radius: enough to distinguish local error
            # concentration without allocating an Nv × H × W responsibility map.
            sample_offsets = error_map.new_tensor([
                [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
                [0.7071, 0.7071], [0.7071, -0.7071], [-0.7071, 0.7071], [-0.7071, -0.7071],
            ])
            sample_weights = torch.exp(-0.5 * sample_offsets.square().sum(dim=1))
            scores = torch.zeros_like(radii)
            coverage = torch.zeros_like(radii)
            valid_ids = torch.nonzero(valid, as_tuple=False).squeeze(1)
            chunk_size = self.args["residual_chunk_size"]
            for start in range(0, valid_ids.numel(), chunk_size):
                local_ids = valid_ids[start:start + chunk_size]
                points = centers[local_ids, None, :] + radii[local_ids, None, None] * sample_offsets
                in_image = (
                    (points[..., 0] >= 0) & (points[..., 0] < width) &
                    (points[..., 1] >= 0) & (points[..., 1] < height)
                )
                x = points[..., 0].round().long().clamp(0, width - 1)
                y = points[..., 1].round().long().clamp(0, height - 1)
                weights = sample_weights.unsqueeze(0) * in_image.to(sample_weights.dtype)
                normalizer = weights.sum(dim=1).clamp_min(1e-12)
                sampled_error = error_map[y, x]
                scores[local_ids] = (weights * sampled_error).sum(dim=1) / normalizer
                coverage[local_ids] = (weights * (sampled_error > error_threshold)).sum(dim=1) / normalizer

            ids = global_ids[valid]
            if ids.numel() == 0:
                return {
                    "residual_mean": 0.0, "residual_threshold": error_threshold,
                    "residual_visible": 0, "effective_view_count_mean": 0.0,
                }
            current_scores = scores[valid]
            current_coverage = coverage[valid]
            self.residual_ema[ids] = (
                self.ema_beta * self.residual_ema[ids] + (1.0 - self.ema_beta) * current_scores
            )
            self.high_error_coverage_ema[ids] = (
                self.ema_beta * self.high_error_coverage_ema[ids] +
                (1.0 - self.ema_beta) * current_coverage
            )
            self.effective_view_count.index_add_(0, ids, torch.ones_like(ids, dtype=torch.long))
            positive = (current_scores > self.args["residual_gate_threshold"]) & (
                current_coverage >= self.args["coverage_threshold"]
            )
            self.error_positive_count.index_add_(0, ids, positive.to(torch.long))
            effective_views = self.effective_view_count[ids]
            return {
                "residual_mean": current_scores.mean().item(),
                "residual_threshold": error_threshold,
                "residual_visible": int(ids.numel()),
                "coverage_mean": current_coverage.mean().item(),
                "effective_view_count_min": effective_views.min().item(),
                "effective_view_count_mean": effective_views.float().mean().item(),
                "effective_view_count_max": effective_views.max().item(),
            }

    def growth_candidates(self, iteration):
        if not (self.args["start_iter"] <= iteration <= self.args["stop_iter"]):
            self._last_candidate_count = 0
            return self.grown_mask.new_empty((0,), dtype=torch.long)
        if iteration % self.args["interval"] != 0:
            self._last_candidate_count = 0
            return self.grown_mask.new_empty((0,), dtype=torch.long)

        if self.growth_signal == "weighted":
            tail_ready = self.view_count >= self.args["min_views"]
            residual_ready = self.effective_view_count >= self.args["residual_min_views"]
            eligible = (~self.fine_mask) & (tail_ready | residual_ready)
            candidate_ids = torch.nonzero(eligible, as_tuple=False).squeeze(1)
            scores = self.weighted_scores(candidate_ids)
            above_threshold = scores >= self.args["growth_score_threshold"]
            candidate_ids = candidate_ids[above_threshold]
            scores = scores[above_threshold]
        elif self.uses_residual:
            persistence = self.residual_persistence()
            eligible = torch.logical_and(~self.grown_mask, self.effective_view_count >= self.args["residual_min_views"])
            eligible = torch.logical_and(eligible, self.residual_ema > self.args["residual_gate_threshold"])
            eligible = torch.logical_and(eligible, self.high_error_coverage_ema >= self.args["coverage_threshold"])
            eligible = torch.logical_and(eligible, persistence >= self.args["residual_persistence_threshold"])
            candidate_ids = torch.nonzero(eligible, as_tuple=False).squeeze(1)
            scores = (
                self._robust_normalize(self.residual_ema[candidate_ids]) *
                self._robust_normalize(self.high_error_coverage_ema[candidate_ids]) *
                persistence[candidate_ids]
            )
            if self.growth_signal == "residual_tail":
                tail_weight = self.args.get("residual_tail_weight", 1.0)
                scores = scores * (
                    1.0 + tail_weight * self._robust_normalize(self.ema_tail_pressure[candidate_ids])
                )
        else:
            persistence = self.persistence()
            eligible = torch.logical_and(~self.grown_mask, self.view_count >= self.args["min_views"])
            eligible = torch.logical_and(eligible, self.ema_tail_pressure > self.args["tail_threshold"])
            eligible = torch.logical_and(eligible, self.ema_tail_ratio > self.args["tail_ratio_threshold"])
            eligible = torch.logical_and(eligible, persistence >= self.args["persistence_threshold"])
            candidate_ids = torch.nonzero(eligible, as_tuple=False).squeeze(1)
            scores = (
                self.robust_normalize_tail_pressure(self.ema_tail_pressure[candidate_ids]) *
                self.ema_tail_ratio[candidate_ids] *
                persistence[candidate_ids]
            )
        self._last_candidate_count = int(candidate_ids.numel())
        if candidate_ids.numel() == 0:
            return candidate_ids
        ranking = torch.argsort(scores, descending=True)
        max_grown = int(self.grown_mask.numel() * self.args["max_growth_ratio"])
        allocated = self.fine_mask if self.growth_signal == "weighted" else self.grown_mask
        remaining_budget = max(max_grown - int(allocated.sum().item()), 0)
        event_budget = min(self.args["growth_per_event"], remaining_budget, candidate_ids.numel())
        return candidate_ids[ranking[:event_budget]]

    def grow(self, iteration, gaussians):
        if self.growth_signal == "weighted":
            with torch.no_grad():
                matured = self.pending_mask & (
                    (iteration - self.fine_iter) >= self.args["incubation_iters"]
                )
                matured_ids = torch.nonzero(matured, as_tuple=False).squeeze(1)
                promoted_ids = matured_ids.new_empty((0,))
                if matured_ids.numel():
                    current_scores = self.weighted_scores(matured_ids)
                    retained_need = current_scores >= (
                        self.proposal_score[matured_ids] * self.args["promotion_retention_threshold"]
                    )
                    still_high = current_scores >= self.args["promotion_score_threshold"]
                    promoted_ids = matured_ids[retained_need | still_high]
                    self.pending_mask[matured_ids] = False

                settled_fine = self.fine_mask & ~self.grown_mask & ~self.pending_mask & ~matured
                settled_ids = torch.nonzero(settled_fine, as_tuple=False).squeeze(1)
                if settled_ids.numel():
                    resurgent_scores = self.weighted_scores(settled_ids)
                    resurgent_ids = settled_ids[
                        resurgent_scores >= self.args["promotion_score_threshold"]
                    ]
                    promoted_ids = torch.cat([promoted_ids, resurgent_ids])

                if promoted_ids.numel():
                    selected_mask = torch.zeros_like(self.grown_mask)
                    selected_mask[promoted_ids] = True
                    gaussians.initialize_offset2_from_offset(selected_mask)
                    self.grown_mask[promoted_ids] = True
                    self.grow_iter[promoted_ids] = iteration

                proposed_ids = self.growth_candidates(iteration)
                self._last_proposed_ids = proposed_ids
                if proposed_ids.numel():
                    self.fine_mask[proposed_ids] = True
                    self.pending_mask[proposed_ids] = True
                    self.fine_iter[proposed_ids] = iteration
                    self.proposal_score[proposed_ids] = self.weighted_scores(proposed_ids)
            return promoted_ids

        selected_ids = self.growth_candidates(iteration)
        if selected_ids.numel() == 0:
            return selected_ids
        with torch.no_grad():
            selected_mask = torch.zeros_like(self.grown_mask)
            selected_mask[selected_ids] = True
            gaussians.initialize_offset2_from_offset(selected_mask)
            self.grown_mask[selected_ids] = True
            self.grow_iter[selected_ids] = iteration
        return selected_ids

    def diagnostics(self, selected_ids):
        diagnostics = {
            "candidate_count": self._last_candidate_count,
            "fine_new": 0 if self._last_proposed_ids is None else int(self._last_proposed_ids.numel()),
            "fine_total": 0 if self.fine_mask is None else int(self.fine_mask.sum().item()),
            "pending_total": 0 if self.pending_mask is None else int(self.pending_mask.sum().item()),
        }
        if selected_ids.numel() == 0:
            return diagnostics
        if self.uses_residual:
            diagnostics.update({
                "selected_residual_mean": self.residual_ema[selected_ids].mean().item(),
                "selected_persistence_mean": self.residual_persistence()[selected_ids].mean().item(),
            })
        return diagnostics

    def activation(self, selected_global_ids, iteration):
        if selected_global_ids.numel() == 0:
            return self.ema_tail_pressure.new_empty((0, 1))
        age = iteration - self.grow_iter[selected_global_ids]
        return progressive_activation(
            age,
            warmup_iters=self.args["warmup_iters"],
            floor=self.args.get("activation_floor", 0.0),
        )

    def state_dict(self):
        return {
            "grown_mask": self.grown_mask,
            "grow_iter": self.grow_iter,
            "fine_mask": self.fine_mask,
            "pending_mask": self.pending_mask,
            "fine_iter": self.fine_iter,
            "proposal_score": self.proposal_score,
            "ema_tail_pressure": self.ema_tail_pressure,
            "ema_tail_ratio": self.ema_tail_ratio,
            "view_count": self.view_count,
            "positive_count": self.positive_count,
            "residual_ema": self.residual_ema,
            "high_error_coverage_ema": self.high_error_coverage_ema,
            "effective_view_count": self.effective_view_count,
            "error_positive_count": self.error_positive_count,
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        legacy_fields = {
            "residual_ema", "high_error_coverage_ema", "effective_view_count", "error_positive_count",
            "fine_mask", "pending_mask", "fine_iter", "proposal_score",
        }
        unknown_fields = set(state).difference(expected)
        missing_fields = set(expected).difference(state)
        if unknown_fields or (missing_fields - legacy_fields):
            raise RuntimeError("Growth checkpoint fields do not match the current GrowthManager")
        for name, tensor in expected.items():
            if name not in state:
                # A checkpoints predate residual statistics.  Keep the reset
                # zero values so an A checkpoint can start an A1 run safely.
                continue
            if state[name].shape != tensor.shape or state[name].dtype != tensor.dtype:
                raise RuntimeError(f"Growth checkpoint field {name} has incompatible shape or dtype")
            tensor.copy_(state[name].to(device=tensor.device))
        if "fine_mask" not in state:
            self.fine_mask.copy_(self.grown_mask)


class MixGSModel:
    def __init__(
            self, 
            hash_args,
            fine_hash_args,
            net_args,
            growth_args,
    ):
        # Preserve the baseline Base HashEncoder -> Decoder RNG sequence.  Fine
        # modules are intentionally created only after every baseline Decoder
        # module has been initialized.
        self.encoder = GSEncoder(**hash_args).cuda()
        self.spatial_dim = self.encoder.canonical_level_dim * self.encoder.canonical_num_levels
        self.overlap_start_level = 16
        self.overlap_dim = (self.encoder.canonical_num_levels - self.overlap_start_level) * self.encoder.canonical_level_dim
        self.mlp_dim = 10
        self.decoder = GSDecoder(spatial_in_dim=self.spatial_dim, mlp_in_dim=self.mlp_dim, **net_args).cuda()
        self.encoder.initialize_fine_encoder(fine_hash_args)
        self.fine_dim = self.encoder.fine_num_levels * self.encoder.fine_level_dim
        if self.spatial_dim != 64 or self.overlap_dim != 32 or self.fine_dim != 32:
            raise ValueError("Phase 2 requires Base [B,32,2] and Fine [Ng,16,2] features")
        inherited_args = {
            "gs2_scale_ratio", "gs2_opacity_ratio", "gs2_scale_floor",
            "gs2_max_log_scale_delta", "gs2_max_rotation_delta",
        }
        missing_inherited_args = inherited_args.difference(growth_args)
        if missing_inherited_args:
            raise ValueError(f"A2 growth_args is missing: {sorted(missing_inherited_args)}")

        self.scale_min_ratio = float(growth_args.get("gs1_scale_min_ratio", 0.05))
        self.scale_initial_ratio = float(growth_args.get("gs1_scale_initial_ratio", 0.5))
        self.scale_max_ratio = float(growth_args.get("gs1_scale_max_ratio", 2.0))
        if not 0.0 < self.scale_min_ratio < self.scale_initial_ratio < self.scale_max_ratio:
            raise ValueError(
                "A3 requires 0 < gs1_scale_min_ratio < "
                "gs1_scale_initial_ratio < gs1_scale_max_ratio"
            )
        self.scale_reference = None

        self.decoder_lr_scale = 50.0
        self.encoder_lr_scale = 100.0
        self.growth_manager = GrowthManager(
            self.encoder.canonical_num_levels,
            self.encoder.canonical_level_dim,
            growth_args,
        )

    def initialize_growth(self, num_gaussians, device):
        self.growth_manager.reset(num_gaussians, device)

    def initialize_scale_reference(self, scale):
        """Capture the immutable pre-joint-training coarse scale used by A3."""
        if scale.ndim != 2 or scale.shape[1] != 3:
            raise ValueError("Scale reference must have shape [N, 3]")
        if not bool(torch.isfinite(scale).all()) or not bool(torch.all(scale > 0)):
            raise ValueError("Scale reference must contain finite positive values")
        self.scale_reference = scale.detach().clone()

    def visible_scale_reference(self, visible_global_ids, visible_count):
        if self.scale_reference is None:
            raise RuntimeError("A3 scale reference has not been initialized")
        if visible_global_ids is None:
            if self.scale_reference.shape[0] != visible_count:
                raise RuntimeError(
                    "visible_global_ids are required when only part of the scale reference is visible"
                )
            return self.scale_reference
        if visible_global_ids.ndim != 1 or visible_global_ids.shape[0] != visible_count:
            raise RuntimeError("Visible global IDs must be a 1-D tensor aligned with visible Gaussians")
        return self.scale_reference[visible_global_ids]

    def step(
            self,
            data,
            pose,
            visible_global_ids=None,
            gs2_visible_mask=None,
            gs2_activation=None,
            fine_visible_mask=None,
    ):
        coords = data[0]
        live_scale_input = data[1]
        rotate_input = data[2]
        if live_scale_input.shape != (coords.shape[0], 3):
            raise RuntimeError("Live coarse scale input must have shape [Nv, 3]")
        scale_input = self.visible_scale_reference(visible_global_ids, coords.shape[0])

        spatial_h, temporal_h = self.encoder(coords, pose)
        if visible_global_ids is not None:
            self.growth_manager.register(spatial_h, visible_global_ids)
        color, rotation, raw_scaling, opacity = self.decoder(
            spatial_h, temporal_h, scale_input, rotate_input
        )
        scaling, scale_ratio = positive_scale_from_reference(
            scale_input,
            raw_scaling,
            min_ratio=self.scale_min_ratio,
            initial_ratio=self.scale_initial_ratio,
            max_ratio=self.scale_max_ratio,
        )

        if gs2_visible_mask is None:
            gs2_visible_mask = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
        if gs2_visible_mask.dtype != torch.bool or gs2_visible_mask.ndim != 1 or gs2_visible_mask.shape[0] != coords.shape[0]:
            raise RuntimeError("GS2 mask must be a bool [Nv] mask aligned to visible Base features")
        if fine_visible_mask is None:
            fine_visible_mask = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
        if fine_visible_mask.dtype != torch.bool or fine_visible_mask.ndim != 1 or fine_visible_mask.shape[0] != coords.shape[0]:
            raise RuntimeError("Fine mask must be a bool [Nv] mask aligned to visible Base features")

        active_fine_mask = fine_visible_mask | gs2_visible_mask
        active_fine_count = int(active_fine_mask.sum().item())
        if active_fine_count:
            base_overlap = spatial_h.reshape(
                -1, self.encoder.canonical_num_levels, self.encoder.canonical_level_dim
            )[active_fine_mask, self.overlap_start_level:].reshape(active_fine_count, self.overlap_dim)
            fine_h = self.encoder.encode_fine(coords[active_fine_mask])
            active_fine_spatial_h = torch.cat([base_overlap, fine_h], dim=1)
            if active_fine_spatial_h.shape != (active_fine_count, self.spatial_dim):
                raise RuntimeError(
                    f"Expected Fine spatial input [{active_fine_count}, {self.spatial_dim}], "
                    f"got {tuple(active_fine_spatial_h.shape)}"
                )
        else:
            active_fine_spatial_h = spatial_h.new_empty((0, self.spatial_dim))

        fine_count = int(fine_visible_mask.sum().item())
        if fine_count:
            refine_in_active = fine_visible_mask[active_fine_mask]
            fine_delta = self.decoder.forward_fine_refinement(
                active_fine_spatial_h[refine_in_active],
                temporal_h[fine_visible_mask],
                scale_input[fine_visible_mask],
                rotate_input[fine_visible_mask],
            )
            refined = compose_refined_gs1(
                parent_color=color[fine_visible_mask],
                parent_rotation=rotation[fine_visible_mask],
                parent_scale=scaling[fine_visible_mask],
                base_scale=scale_input[fine_visible_mask],
                parent_opacity=opacity[fine_visible_mask],
                delta_color=fine_delta["color"],
                delta_rotation=fine_delta["rotation"],
                delta_log_scale=fine_delta["log_scale"],
                delta_opacity=fine_delta["opacity"],
                scale_floor=self.growth_manager.args["gs2_scale_floor"],
                max_log_scale_delta=self.growth_manager.args["gs2_max_log_scale_delta"],
                max_rotation_delta=self.growth_manager.args["gs2_max_rotation_delta"],
            )
            color = color.clone()
            rotation = rotation.clone()
            scaling = scaling.clone()
            opacity = opacity.clone()
            color[fine_visible_mask] = refined["color"]
            rotation[fine_visible_mask] = refined["rotation"]
            scaling[fine_visible_mask] = refined["scale"]
            opacity[fine_visible_mask] = refined["opacity"]

        gs2_count = int(gs2_visible_mask.sum().item())
        if gs2_count:
            gs2_in_active = gs2_visible_mask[active_fine_mask]
            gs2_spatial_h = active_fine_spatial_h[gs2_in_active]
            fine_delta = self.decoder.forward_fine_residual(
                gs2_spatial_h,
                temporal_h[gs2_visible_mask],
                scale_input[gs2_visible_mask],
                rotate_input[gs2_visible_mask],
            )
            inherited = compose_inherited_gs2(
                parent_color=color[gs2_visible_mask],
                parent_rotation=rotation[gs2_visible_mask],
                parent_scale=scaling[gs2_visible_mask],
                base_scale=scale_input[gs2_visible_mask],
                parent_opacity=opacity[gs2_visible_mask],
                delta_color=fine_delta["color"],
                delta_rotation=fine_delta["rotation"],
                delta_log_scale=fine_delta["log_scale"],
                delta_opacity=fine_delta["opacity"],
                scale_ratio=self.growth_manager.args["gs2_scale_ratio"],
                opacity_ratio=self.growth_manager.args["gs2_opacity_ratio"],
                scale_floor=self.growth_manager.args["gs2_scale_floor"],
                max_log_scale_delta=self.growth_manager.args["gs2_max_log_scale_delta"],
                max_rotation_delta=self.growth_manager.args["gs2_max_rotation_delta"],
            )
            color2 = inherited["color"]
            rotation2 = inherited["rotation"]
            scaling2 = inherited["scale"]
            opacity2 = inherited["opacity"]
        else:
            color2 = spatial_h.new_empty((0, 3))
            rotation2 = spatial_h.new_empty((0, 4))
            scaling2 = spatial_h.new_empty((0, 3))
            opacity2 = spatial_h.new_empty((0, 1))

        if gs2_activation is not None:
            if gs2_activation.numel() != gs2_count:
                raise RuntimeError("GS2 activation must provide one value per selected visible Gaussian")
            gs2_activation = gs2_activation.reshape(gs2_count, 1)

        return {
            "d_color": color,
            "d_rotation": rotation, 
            "d_scaling": scaling,
            "raw_scaling": raw_scaling,
            "scale_ratio": scale_ratio,
            "d_opacity": opacity,
            "gs2": {
                "local_mask": gs2_visible_mask,
                "d_color": color2,
                "d_rotation": rotation2,
                "d_scaling": scaling2,
                "d_opacity": opacity2,
                "activation": gs2_activation,
            },
        }

    def update_tail_sensitivity(self):
        return self.growth_manager.update()

    def update_residual_statistics(self, error_map, visible_global_ids, base_xyz, base_radii, full_proj_transform):
        return self.growth_manager.record_residual(
            error_map, visible_global_ids, base_xyz, base_radii, full_proj_transform
        )

    def grow(self, iteration, gaussians):
        return self.growth_manager.grow(iteration, gaussians)

    def growth_diagnostics(self, selected_ids):
        return self.growth_manager.diagnostics(selected_ids)

    def gs2_activation(self, selected_global_ids, iteration):
        return self.growth_manager.activation(selected_global_ids, iteration)

    def growth_state_dict(self):
        return self.growth_manager.state_dict()

    def load_growth_state_dict(self, state):
        self.growth_manager.load_state_dict(state)

    def training_state_dict(self):
        """Single authoritative MixGS payload for resumable training checkpoints."""
        if self.scale_reference is None:
            raise RuntimeError("Cannot checkpoint A3 before initializing its scale reference")
        return {
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "growth": self.growth_state_dict(),
            "scale_reference": self.scale_reference.detach().clone(),
        }

    def load_training_state_dict(self, state):
        expected = {"encoder", "decoder", "optimizer", "growth", "scale_reference"}
        if set(state) != expected:
            raise RuntimeError(
                "A3 training checkpoint fields do not match the current model; "
                "A2 checkpoints cannot be resumed because they lack the frozen scale reference"
            )
        self.initialize_scale_reference(
            state["scale_reference"].to(next(self.encoder.parameters()).device)
        )
        encoder_result = self.encoder.load_state_dict(state["encoder"], strict=False)
        if encoder_result.unexpected_keys:
            raise RuntimeError(f"Unexpected encoder checkpoint keys: {encoder_result.unexpected_keys}")
        legacy_domain_keys = {"hash_center", "hash_bound"}
        unsupported_encoder_missing = set(encoder_result.missing_keys).difference(legacy_domain_keys)
        if unsupported_encoder_missing:
            raise RuntimeError(
                f"Encoder checkpoint is missing unsupported keys: {sorted(unsupported_encoder_missing)}"
            )
        if encoder_result.missing_keys:
            if not self.encoder.uses_legacy_symmetric_domain():
                raise RuntimeError(
                    "Legacy MixGS checkpoint has no hash-domain metadata and cannot be resumed "
                    "with a centered/per-axis hash domain"
                )
            print("Legacy MixGS checkpoint: hash domain is taken from the current config")
        decoder_result = self.decoder.load_state_dict(state["decoder"], strict=False)
        if decoder_result.unexpected_keys:
            raise RuntimeError(f"Unexpected decoder checkpoint keys: {decoder_result.unexpected_keys}")
        a2_prefixes = ("fine_delta_", "fine_refine_")
        unsupported_missing = [
            key for key in decoder_result.missing_keys if not key.startswith(a2_prefixes)
        ]
        if unsupported_missing:
            raise RuntimeError(f"Decoder checkpoint is missing unsupported keys: {unsupported_missing}")
        if decoder_result.missing_keys:
            print("A2 warm start: initialized new Fine refinement/budding heads; optimizer state starts fresh")
        else:
            self.optimizer.load_state_dict(state["optimizer"])
        growth_state = state["growth"]
        if self.growth_manager.grown_mask is None:
            self.initialize_growth(growth_state["grown_mask"].shape[0], next(self.encoder.parameters()).device)
        self.load_growth_state_dict(growth_state)
    
    def train_setting(self, training_args):
        self.decoder_lr_scale = training_args.decoder_lr_scale
        self.encoder_lr_scale = training_args.encoder_lr_scale

        l = [
            {'params': list(self.decoder.parameters()),
             'lr': training_args.position_lr_init * self.decoder_lr_scale,
             "name": "decoder"},
            {'params': list(self.encoder.parameters()),
             'lr': training_args.position_lr_init * self.encoder_lr_scale,
             "name": "encoder"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.decoder_lr_scheduler = get_expon_lr_func(lr_init=training_args.position_lr_init * self.decoder_lr_scale,
                                                       lr_final=training_args.position_lr_final,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.decoder_lr_max_steps)
        self.encoder_lr_scheduler = get_expon_lr_func(lr_init=training_args.position_lr_init * self.encoder_lr_scale,
                                                       lr_final=training_args.position_lr_final * self.encoder_lr_scale,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.decoder_lr_max_steps)

    def save_weights(self, model_path, iteration, is_best=False):
        if self.scale_reference is None:
            raise RuntimeError("Cannot save A3 weights before initializing its scale reference")
        if is_best:
            out_weights_path = os.path.join(model_path, "decoder/iteration_best")
            os.makedirs(out_weights_path, exist_ok=True)
            with open(os.path.join(out_weights_path, "iter.txt"), "w") as f:
                f.write("Best iter: {}".format(iteration))
        else:
            out_weights_path = os.path.join(model_path, "decoder/iteration_{}".format(iteration))
            os.makedirs(out_weights_path, exist_ok=True)
        torch.save(
            (
                self.encoder.state_dict(),
                self.decoder.state_dict(),
                self.growth_state_dict(),
                self.scale_reference.detach().clone(),
            ),
            os.path.join(out_weights_path, 'decoder.pth'),
        )

    def load_weights(self, model_path, iteration=-1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, "decoder"))
            weights_path = os.path.join(model_path, "decoder/iteration_{}/decoder.pth".format(loaded_iter))
        else:
            loaded_iter = iteration
            weights_path = os.path.join(model_path, "decoder/iteration_{}/decoder.pth".format(loaded_iter))

        print("Load weight:", weights_path)
        checkpoint = torch.load(weights_path, map_location='cuda')
        if len(checkpoint) != 4:
            raise RuntimeError(
                "A3 decoder weights must include the frozen scale reference; "
                "A2 decoder weights are not directly compatible"
            )
        grid_weight, network_weight, growth_state, scale_reference = checkpoint
        self.initialize_scale_reference(scale_reference)
        # Phase-1 checkpoints have no Fine Hash entries and use spatial_mlp.0.*.
        if "spatial_mlp.0.weight" in network_weight:
            network_weight = dict(network_weight)
            network_weight["base_adapter.weight"] = network_weight.pop("spatial_mlp.0.weight")
            network_weight["base_adapter.bias"] = network_weight.pop("spatial_mlp.0.bias")
        decoder_result = self.decoder.load_state_dict(network_weight, strict=False)
        encoder_result = self.encoder.load_state_dict(grid_weight, strict=False)
        unexpected = decoder_result.unexpected_keys + encoder_result.unexpected_keys
        if unexpected:
            raise RuntimeError(f"Unexpected MixGS checkpoint keys: {unexpected}")
        missing_domain_keys = {"hash_center", "hash_bound"}.intersection(encoder_result.missing_keys)
        if missing_domain_keys and not self.encoder.uses_legacy_symmetric_domain():
            raise RuntimeError(
                "Legacy MixGS weights have no hash-domain metadata; use their original symmetric-bound "
                "config instead of a centered/per-axis hash config"
            )
        if growth_state is not None:
            if self.growth_manager.grown_mask is None:
                self.initialize_growth(growth_state["grown_mask"].shape[0], next(self.encoder.parameters()).device)
            self.load_growth_state_dict(growth_state)

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "decoder":
                lr = self.decoder_lr_scheduler(iteration)
                param_group['lr'] = lr
            elif param_group['name'] == "encoder":
                lr = self.encoder_lr_scheduler(iteration)
                param_group['lr'] = lr
