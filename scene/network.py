import math
import warnings
import torch
import torch.nn as nn
from hashencoder.hashgrid import HashEncoder


def _xyz_tensor(value, name, *, positive=False):
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() == 1:
        tensor = tensor.reshape(1).repeat(3)
    elif tensor.shape == (3,):
        tensor = tensor.clone()
    else:
        raise ValueError(f"hash {name} must be a scalar or a length-3 sequence")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"hash {name} must contain only finite values")
    if positive and not torch.all(tensor > 0):
        raise ValueError(f"hash {name} must be strictly positive")
    return tensor


class GSEncoder(nn.Module):
    def __init__(
            self,
            canonical_num_levels=16,
            canonical_level_dim=2,
            canonical_base_resolution=16,
            canonical_desired_resolution=2048,
            canonical_log2_hashmap_size=19,
            fine_hash_args=None,
            decoder_num_levels=32,
            decoder_level_dim=2,
            bound=256.0,
            center=None,
            oob_policy="warn",
    ):
        super(GSEncoder, self).__init__()
        self.out_dim = canonical_num_levels * canonical_level_dim + decoder_num_levels * decoder_level_dim * 3
        self.canonical_num_levels = canonical_num_levels
        self.canonical_level_dim = canonical_level_dim
        if oob_policy not in {"ignore", "warn", "error"}:
            raise ValueError("hash oob_policy must be one of: ignore, warn, error")
        self.oob_policy = oob_policy
        self.register_buffer("hash_center", _xyz_tensor(0.0 if center is None else center, "center"))
        self.register_buffer("hash_bound", _xyz_tensor(bound, "bound", positive=True))

        self.xyz_encoding = HashEncoder(
            input_dim=3,
            num_levels=canonical_num_levels,
            level_dim=canonical_level_dim, 
            per_level_scale=2,
            base_resolution=canonical_base_resolution, 
            log2_hashmap_size=canonical_log2_hashmap_size,
            desired_resolution=canonical_desired_resolution,
        )
        self.fine_xyz_encoding = None
        self.fine_num_levels = None
        self.fine_level_dim = None
        self.fine_base_resolution = None
        if fine_hash_args is not None:
            self.initialize_fine_encoder(fine_hash_args)

    def initialize_fine_encoder(self, fine_hash_args):
        """Create Fine HashEncoder after baseline Decoder initialization when needed."""
        if self.fine_xyz_encoding is not None:
            raise RuntimeError("Fine HashEncoder is already initialized")
        required_fine_args = {"num_levels", "level_dim", "log2_hashmap_size", "max_resolution"}
        missing_fine_args = required_fine_args.difference(fine_hash_args)
        if missing_fine_args:
            raise ValueError(f"fine_hash_args is missing: {sorted(missing_fine_args)}")
        if fine_hash_args["num_levels"] != 16 or fine_hash_args["level_dim"] != 2:
            raise ValueError("Fine HashEncoder must use 16 levels with level_dim=2")
        if fine_hash_args["log2_hashmap_size"] != 22:
            raise ValueError("Fine HashEncoder must use log2_hashmap_size=22")

        base_finest = torch.ceil(
            self.xyz_encoding.base_resolution
            * self.xyz_encoding.per_level_scale ** (self.canonical_num_levels - 1)
        ).max().item()
        fine_num_levels = fine_hash_args["num_levels"]
        fine_max_resolution = fine_hash_args["max_resolution"]
        fine_cross_scale = (fine_max_resolution / base_finest) ** (1.0 / fine_num_levels)
        fine_base_resolution = math.ceil(base_finest * fine_cross_scale)
        if fine_max_resolution <= fine_base_resolution:
            raise ValueError("Fine Hash max_resolution must be greater than the Base finest resolution")
        fine_xyz_encoding = HashEncoder(
            input_dim=3,
            num_levels=fine_num_levels,
            level_dim=fine_hash_args["level_dim"],
            base_resolution=fine_base_resolution,
            log2_hashmap_size=fine_hash_args["log2_hashmap_size"],
            desired_resolution=fine_max_resolution,
        )
        self.fine_xyz_encoding = fine_xyz_encoding.to(self.xyz_encoding.embeddings.device)
        self.fine_num_levels = fine_hash_args["num_levels"]
        self.fine_level_dim = fine_hash_args["level_dim"]
        self.fine_base_resolution = fine_base_resolution

    def forward(self, coords, pose):
        centered_coords = coords - self.hash_center
        return self.xyz_encoding(centered_coords, size=self.hash_bound), pose.unsqueeze(0).repeat(coords.size()[0], 1)

    def encode_fine(self, coords):
        if self.fine_xyz_encoding is None:
            raise RuntimeError("Fine HashEncoder has not been initialized")
        centered_coords = coords - self.hash_center
        return self.fine_xyz_encoding(centered_coords, size=self.hash_bound)

    def normalize_hash_coordinates(self, coords):
        """Map world-space coordinates into the CUDA HashEncoder's [0, 1]^3 domain."""
        return (coords - self.hash_center + self.hash_bound) / (2 * self.hash_bound)

    def uses_legacy_symmetric_domain(self):
        return bool(
            torch.all(self.hash_center == 0).item()
            and torch.all(self.hash_bound == self.hash_bound[0]).item()
        )

    @torch.no_grad()
    def hash_domain_stats(self, coords):
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("hash-domain coordinates must have shape [N, 3]")
        normalized = self.normalize_hash_coordinates(coords)
        finite = torch.isfinite(normalized).all(dim=1)
        inside = finite & ((normalized >= 0) & (normalized <= 1)).all(dim=1)
        total = int(coords.shape[0])
        outside = int((~inside).sum().item())
        return {
            "total": total,
            "outside": outside,
            "outside_fraction": outside / max(total, 1),
            "nonfinite": int((~finite).sum().item()),
        }

    def validate_hash_domain(self, coords, context="Gaussian centers"):
        stats = self.hash_domain_stats(coords)
        if stats["outside"] == 0 or self.oob_policy == "ignore":
            return stats
        message = (
            f"Hash domain excludes {stats['outside']}/{stats['total']} {context} "
            f"({stats['outside_fraction']:.4%}); center={self.hash_center.tolist()}, "
            f"bound={self.hash_bound.tolist()}. CUDA HashEncoder would replace their features with zeros."
        )
        if self.oob_policy == "error":
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return stats


class GSDecoder(nn.Module):
    def __init__(
            self,
            spatial_in_dim,
            mlp_in_dim,
            depth=1,
            width=256,
            initial_opacity=0.1,
    ):
        super(GSDecoder, self).__init__()
        self.depth = depth
        self.width = width

        self.base_adapter = nn.Linear(spatial_in_dim, width)

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, width),
            nn.ReLU(),
        )

        mlp = []
        for _ in range(depth):
            mlp.append(nn.Linear(width, width))
            mlp.append(nn.ReLU())
        self.tiny_mlp = nn.Sequential(*mlp)

        self.gaussian_color = nn.Linear(width, 3)
        self.gaussian_rotation = nn.Linear(width, 4)
        self.gaussian_scaling = nn.Linear(width, 3)
        self.gaussian_opacity = nn.Linear(width, 1)

        # Construct after all baseline modules so GS1's initial RNG sequence is unchanged.
        self.fine_adapter = nn.Linear(spatial_in_dim, width)
        self.initialize_fine_adapter_from_base()
        self.fine_delta_color = nn.Linear(width, 3)
        self.fine_delta_rotation = nn.Linear(width, 4)
        self.fine_delta_log_scale = nn.Linear(width, 3)
        self.fine_delta_opacity = nn.Linear(width, 1)
        self.fine_refine_color = nn.Linear(width, 3)
        self.fine_refine_rotation = nn.Linear(width, 4)
        self.fine_refine_log_scale = nn.Linear(width, 3)
        self.fine_refine_opacity = nn.Linear(width, 1)
        self.initialize_fine_residual_heads()
        self.initialize_gs1_opacity(initial_opacity)

    def initialize_fine_adapter_from_base(self):
        """Seed GS2's overlap channels from the real [width, 64] BaseAdapter."""
        base_weight = self.base_adapter.weight
        fine_weight = self.fine_adapter.weight
        if base_weight.ndim != 2 or base_weight.shape != fine_weight.shape:
            raise RuntimeError("BaseAdapter and FineAdapter must have identical 2-D weight shapes")
        if base_weight.shape[1] != 64:
            raise RuntimeError(f"Expected adapter input width 64, got {base_weight.shape[1]}")
        with torch.no_grad():
            fine_weight.zero_()
            # FineAdapter[:, 0:32] corresponds to BaseAdapter[:, 32:64] (L16~L31).
            fine_weight[:, :32].copy_(base_weight[:, 32:64])
            self.fine_adapter.bias.copy_(self.base_adapter.bias)

    def initialize_fine_residual_heads(self):
        """Make a newly budded GS2 identical to its parent before learning."""
        with torch.no_grad():
            for head in (
                    self.fine_delta_color,
                    self.fine_delta_rotation,
                    self.fine_delta_log_scale,
                    self.fine_delta_opacity,
                    self.fine_refine_color,
                    self.fine_refine_rotation,
                    self.fine_refine_log_scale,
                    self.fine_refine_opacity,
            ):
                head.weight.zero_()
                head.bias.zero_()

    def initialize_gs1_opacity(self, initial_opacity):
        """Start GS1 as a weak, uniform contribution instead of near 0.5 opacity."""
        initial_opacity = float(initial_opacity)
        if not 0.0 < initial_opacity < 1.0:
            raise ValueError("initial_opacity must be in (0, 1)")
        opacity_logit = math.log(initial_opacity / (1.0 - initial_opacity))
        with torch.no_grad():
            self.gaussian_opacity.weight.zero_()
            self.gaussian_opacity.bias.fill_(opacity_logit)

    def conditioned_hidden(self, spatial_h, pose_input, scale_input, rotate_input):
        cat_feat = torch.cat([pose_input, scale_input, rotate_input], dim=1)
        cat_feat = self.mlp(cat_feat)
        h = spatial_h * (2 * torch.sigmoid(cat_feat) - 1)
        return self.tiny_mlp(h)

    def decode(self, spatial_h, pose_input, scale_input, rotate_input):
        h = self.conditioned_hidden(spatial_h, pose_input, scale_input, rotate_input)

        color = self.gaussian_color(h)
        scaling = self.gaussian_scaling(h)
        rotation = self.gaussian_rotation(h)
        opacity = torch.sigmoid(self.gaussian_opacity(h))

        return color, rotation, scaling, opacity

    def forward(self, spatial_h, pose_input, scale_input, rotate_input):
        return self.decode(self.base_adapter(spatial_h), pose_input, scale_input, rotate_input)

    def forward_fine(self, spatial_h, pose_input, scale_input, rotate_input):
        return self.decode(self.fine_adapter(spatial_h), pose_input, scale_input, rotate_input)

    def forward_fine_residual(self, spatial_h, pose_input, scale_input, rotate_input):
        h = self.conditioned_hidden(
            self.fine_adapter(spatial_h), pose_input, scale_input, rotate_input
        )
        return {
            "color": self.fine_delta_color(h),
            "rotation": self.fine_delta_rotation(h),
            "log_scale": self.fine_delta_log_scale(h),
            "opacity": self.fine_delta_opacity(h),
        }

    def forward_fine_refinement(self, spatial_h, pose_input, scale_input, rotate_input):
        h = self.conditioned_hidden(
            self.fine_adapter(spatial_h), pose_input, scale_input, rotate_input
        )
        return {
            "color": self.fine_refine_color(h),
            "rotation": self.fine_refine_rotation(h),
            "log_scale": self.fine_refine_log_scale(h),
            "opacity": self.fine_refine_opacity(h),
        }
