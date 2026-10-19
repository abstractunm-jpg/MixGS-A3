"""Reproducible, hand-sized MixGS inference fixture for ONE visible coarse GS.

Run from visual-demo: python3 scripts/generate_trace.py > src/trace.json

All weights below are deliberately specified example values, NOT trained weights.
The graph, tensor dimensions, activations, hash-grid interpolation/indexing,
and fine/coarse assembly follow the Rubble MixGS source. Python uses float64,
so the last digits may differ from the CUDA float32 implementation.
"""

import json
import math


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def normalize(xs):
    norm = math.sqrt(sum(x * x for x in xs))
    return [x / norm for x in xs]


def grid_index(grid, resolution, table_size):
    # hashencoder/src/hashencoder.cu: get_grid_index<3, 2>
    if math.prod(resolution) <= table_size:
        return (grid[0] + grid[1] * resolution[0]
                + grid[2] * resolution[0] * resolution[1]) % table_size
    primes = [1, 2654435761, 805459861]
    value = 0
    for coord, prime in zip(grid, primes):
        value ^= (coord * prime) & 0xFFFFFFFF
    return value % table_size


def level_geometry(level, norm_xyz, ratio, max_params):
    side = 32 * ratio**level
    # In exact arithmetic level 31 is 2048; float64 pow can yield
    # 2048.0000000000018 and make ceil spuriously produce 2049.
    if abs(side - round(side)) < 1e-9:
        side = float(round(side))
    # CUDA: scale = exp2(level * log2(ratio)) * base_resolution - 1
    scale = side - 1
    resolution = [math.ceil(scale) + 1] * 3
    table_size = min(max_params, math.prod([math.ceil(side)] * 3))
    position = [v * scale for v in norm_xyz]
    base = [math.floor(v) for v in position]
    fraction = [v - b for v, b in zip(position, base)]
    smooth = [v * v * (3 - 2 * v) for v in fraction]
    corners = []
    for bits in range(8):
        bit_xyz = [(bits >> d) & 1 for d in range(3)]
        grid = [base[d] + bit_xyz[d] for d in range(3)]
        weight = math.prod(smooth[d] if bit_xyz[d] else 1 - smooth[d]
                           for d in range(3))
        corners.append({
            "bits_xyz": bit_xyz,
            "grid": grid,
            "local_table_index": grid_index(grid, resolution, table_size),
            "weight": weight,
        })
    return {
        "level": level,
        "scale": scale,
        "resolution": resolution[0],
        "table_size": table_size,
        "grid_base": base,
        "fraction": fraction,
        "smooth_fraction": smooth,
        "corners": corners,
    }


def quaternion_to_rotation(q):
    w, x, y, z = q
    return [
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ]


def covariance(scale, q):
    rotation = quaternion_to_rotation(q)
    return [[sum(rotation[i][k] * scale[k]**2 * rotation[j][k]
                 for k in range(3)) for j in range(3)] for i in range(3)]


def main():
    # One example coarse GS, after visibility prefilter. Raw scale/opacity
    # and quaternion are represented just as GaussianModel stores them.
    xyz = [10.0, 2.0, 5.0]
    offset = [0.03, -0.01, 0.02]
    raw_scale = [math.log(0.10), math.log(0.06), math.log(0.03)]
    raw_rotation = [1.0, 0.0, 0.0, 0.0]
    raw_opacity = math.log(4.0)
    pose = [-2.0, 1.0, 0.5]  # world_view_transform[-1, :-1]
    scale = [math.exp(v) for v in raw_scale]
    rotation = normalize(raw_rotation)
    opacity = sigmoid(raw_opacity)

    bound = 202.19  # config/rubble_mixgs.yaml
    normalized_xyz = [(v + bound) / (2 * bound) for v in xyz]
    ratio = (2048 / 32) ** (1 / 31)
    max_params = 2**22
    levels = [level_geometry(l, normalized_xyz, ratio, max_params)
              for l in range(32)]

    # Example hash-table checkpoint: every entry is [0, 0] except the eight
    # queried corners at levels 0 and 31. These are parameter values, not
    # decoder outputs. The rule specifies each of the sixteen nonzero entries.
    tables = {}
    for level in (0, 31):
        table = {}
        for corner in levels[level]["corners"]:
            bx, by, bz = corner["bits_xyz"]
            if level == 0:
                embedding = [0.1 + .02*bx + .04*by + .08*bz,
                             -0.1 + .03*bx - .02*by + .01*bz]
            else:
                embedding = [.01 + .002*bx + .004*by + .008*bz,
                             -.01 + .003*bx - .002*by + .001*bz]
            idx = corner["local_table_index"]
            if idx in table and table[idx] != embedding:
                raise ValueError("Hash collision in the selected example corners")
            table[idx] = embedding
        tables[level] = table

    hash_features = []
    offset_in_full_table = 0
    for item in levels:
        level = item["level"]
        item["table_offset"] = offset_in_full_table
        weighted = [0.0, 0.0]
        for corner in item["corners"]:
            embedding = tables.get(level, {}).get(corner["local_table_index"], [0.0, 0.0])
            corner["global_table_index"] = offset_in_full_table + corner["local_table_index"]
            corner["embedding"] = embedding
            corner["weighted_embedding"] = [corner["weight"] * v for v in embedding]
            weighted = [a + b for a, b in zip(weighted, corner["weighted_embedding"])]
        item["output"] = weighted
        hash_features.extend(weighted)
        offset_in_full_table += item["table_size"]
    assert len(hash_features) == 64

    # spatial_mlp: Linear(64,32), all unspecified weights/biases are exactly 0.
    # W[0,0]=1, W[0,62]=2, W[1,1]=-1, W[1,63]=1.
    spatial = [0.0] * 32
    spatial[0] = hash_features[0] + 2 * hash_features[62]
    spatial[1] = -hash_features[1] + hash_features[63]

    # mlp: Linear(10,32) then ReLU. Input order = pose3, scale3, rotation4.
    condition_input = pose + scale + rotation
    assert len(condition_input) == 10
    # W[0,0]=-.25,W[0,3]=1; W[1,1]=.4,W[1,6]=.1.
    condition_linear = [0.0] * 32
    condition_linear[0] = -.25 * condition_input[0] + condition_input[3]
    condition_linear[1] = .4 * condition_input[1] + .1 * condition_input[6]
    condition_relu = [max(0.0, v) for v in condition_linear]
    gate = [2 * sigmoid(v) - 1 for v in condition_relu]
    gated = [a * g for a, g in zip(spatial, gate)]

    # tiny_mlp: Linear(32,32) then ReLU, W[0,0]=W[1,1]=1, others zero.
    tiny_linear = [gated[0], gated[1]] + [0.0] * 30
    hidden = [max(0.0, v) for v in tiny_linear]
    h0, h1 = hidden[:2]

    # Four heads. Unspecified weights are zero. Color/rotation/scaling are
    # raw outputs; sigmoid is INSIDE the opacity head only.
    color_logits = [0.1 + 2*h0, -0.2 - 2*h1, 0.3 + h0 - h1]
    delta_rotation = [0.0, .5*h0, .5*h1, 0.0]
    predicted_scale = [.05 + .1*h0, .03 + .1*h1, .01]
    opacity_logit = .5 + h0 + h1
    predicted_opacity = sigmoid(opacity_logit)

    # render_mix: fine GS then original coarse GS. The coarse SHs have only
    # degree-0 coefficients. C0*dc + .5 = [.6,.5,.4].
    sh_c0 = .28209479177387814
    coarse_dc = [.1/sh_c0, 0.0, -.1/sh_c0]
    coarse_color = [max(0, .5 + sh_c0*v) for v in coarse_dc]
    fine = {
        "xyz": [a+b for a,b in zip(xyz,offset)],
        "rgb": [sigmoid(v) for v in color_logits],
        "opacity": predicted_opacity,
        "scale": [max(v, .0005) for v in predicted_scale],
        "quaternion_wxyz": normalize([a+b for a,b in zip(rotation,delta_rotation)]),
    }
    fine["covariance"] = covariance(fine["scale"],fine["quaternion_wxyz"])
    coarse = {
        "xyz": xyz, "rgb": coarse_color, "opacity": opacity,
        "scale": scale, "quaternion_wxyz": rotation,
        "covariance": covariance(scale, rotation),
    }
    result = {
        "assumption": "The selected coarse GS passes prefilter_voxel; all network and table values are illustrative, explicitly specified above.",
        "coarse_raw": {
            "xyz": xyz, "offset": offset, "raw_scaling": raw_scale,
            "raw_rotation": raw_rotation, "raw_opacity": raw_opacity,
            "sh_dc": coarse_dc, "pose_translation": pose,
        },
        "encoder": {
            "normalized_xyz": normalized_xyz, "per_level_scale": ratio,
            "hash_levels": levels, "concatenated_hash_features": hash_features,
        },
        "decoder": {
            "spatial_linear_32": spatial, "condition_input_10": condition_input,
            "condition_linear_32": condition_linear,
            "condition_relu_32": condition_relu, "gate_32": gate,
            "gated_32": gated, "tiny_linear_32": tiny_linear,
            "hidden_relu_32": hidden, "color_logits": color_logits,
            "delta_rotation": delta_rotation, "predicted_scaling": predicted_scale,
            "opacity_logit": opacity_logit, "predicted_opacity": predicted_opacity,
        },
        "rasterizer_input_order": ["fine", "coarse"],
        "fine_gaussian": fine, "original_coarse_gaussian": coarse,
    }
    # The UI opens the corner inspector only at levels 0 and 31. For the
    # thirty all-zero levels, retain their outputs without redundant corners.
    result["encoder"]["hash_levels"] = [
        item if item["level"] in (0, 31) else
        {"level": item["level"], "output": item["output"]}
        for item in levels
    ]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
