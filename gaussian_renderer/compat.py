def build_raster_settings(settings_type, *, antialiasing=False, **kwargs):
    """Construct settings for rasterizer builds with or without AA support."""
    if "antialiasing" in getattr(settings_type, "_fields", ()):
        kwargs["antialiasing"] = antialiasing
    return settings_type(**kwargs)


def unpack_raster_output(output):
    """Normalize old (color, radii) and new (color, radii, depth) ABIs."""
    if len(output) == 3:
        return output
    if len(output) == 2:
        image, radii = output
        return image, radii, None
    raise RuntimeError(f"Rasterizer returned {len(output)} values; expected 2 or 3")


def require_depth(depth):
    if depth is None:
        raise RuntimeError(
            "The installed Gaussian rasterizer does not provide depth; "
            "install the depth-enabled rasterizer before exporting depth maps"
        )
    return depth
