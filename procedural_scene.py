from functools import lru_cache

import numpy as np


SUPERSAMPLE = 2

_LIGHT = np.array([-0.48, 0.62, 0.78], dtype=np.float32)
_LIGHT /= np.linalg.norm(_LIGHT)
_ORNAMENT_PALETTE = np.array(
    [
        [0.95, 0.12, 0.10],
        [0.98, 0.55, 0.12],
        [0.12, 0.38, 0.95],
        [0.78, 0.14, 0.68],
        [0.94, 0.84, 0.58],
    ],
    dtype=np.float32,
)
_TREE_TIERS = (
    (1.00, 0.66, 0.080, 11),
    (0.84, 0.44, 0.125, 13),
    (0.64, 0.22, 0.175, 15),
    (0.43, 0.00, 0.235, 17),
)


def _smoothstep(edge0, edge1, value):
    amount = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return amount * amount * (3.0 - 2.0 * amount)


def _over(image, mask, color, opacity=1.0):
    alpha = np.clip(mask * opacity, 0.0, 1.0).astype(np.float32)
    image *= 1.0 - alpha[..., None]
    image += alpha[..., None] * color


def _crop_region(image, x, y, x_min, x_max, y_min, y_max):
    columns = np.flatnonzero((x[0] >= x_min) & (x[0] <= x_max))
    rows = np.flatnonzero((y[:, 0] >= y_min) & (y[:, 0] <= y_max))
    if len(columns) == 0 or len(rows) == 0:
        return None
    c0, c1 = int(columns[0]), int(columns[-1]) + 1
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    return image[r0:r1, c0:c1], x[:, c0:c1], y[r0:r1, :]


def _resize_noise(source, height, width):
    y = np.linspace(0, source.shape[0] - 1, height, dtype=np.float32)
    x = np.linspace(0, source.shape[1] - 1, width, dtype=np.float32)
    y0 = y.astype(np.int32)
    x0 = x.astype(np.int32)
    y1 = np.minimum(y0 + 1, source.shape[0] - 1)
    x1 = np.minimum(x0 + 1, source.shape[1] - 1)
    fy = (y - y0)[:, None]
    fx = (x - x0)[None, :]
    top = source[y0[:, None], x0[None, :]] * (1.0 - fx) + source[y0[:, None], x1[None, :]] * fx
    bottom = source[y1[:, None], x0[None, :]] * (1.0 - fx) + source[y1[:, None], x1[None, :]] * fx
    return top * (1.0 - fy) + bottom * fy


@lru_cache(maxsize=4)
def _texture(height, width):
    rng = np.random.default_rng(24)
    texture = np.zeros((height, width), dtype=np.float32)
    total = 0.0
    for rows, columns, weight in ((5, 6, 0.48), (13, 17, 0.30), (37, 43, 0.16), (91, 107, 0.06)):
        coarse = rng.random((rows, columns), dtype=np.float32)
        texture += weight * _resize_noise(coarse, height, width)
        total += weight
    return texture / total


@lru_cache(maxsize=1)
def _particles():
    rng = np.random.default_rng(113)
    stars = (
        rng.uniform(-0.49, 0.49, 360).astype(np.float32),
        rng.uniform(0.025, 0.80, 360).astype(np.float32),
        rng.uniform(0.28, 1.0, 360).astype(np.float32),
        rng.uniform(0.0, 6.2832, 360).astype(np.float32),
    )
    snow = (
        rng.uniform(-0.49, 0.49, 300).astype(np.float32),
        rng.uniform(0.0, 1.0, 300).astype(np.float32),
        rng.uniform(0.11, 0.27, 300).astype(np.float32),
        rng.uniform(0.0, 6.2832, 300).astype(np.float32),
    )
    ornaments = (
        rng.uniform(0.22, 0.90, 28).astype(np.float32),
        rng.uniform(0.0, 6.2832, 28).astype(np.float32),
        rng.integers(0, len(_ORNAMENT_PALETTE), 28),
    )
    return stars, snow, ornaments


def _stamp_particles(image, width, height, columns, rows, x, screen_y, colors, intensity=1.0):
    col = np.rint((x / (width / height) + 0.5) * columns * SUPERSAMPLE).astype(np.int32)
    row = np.rint(screen_y * rows * SUPERSAMPLE).astype(np.int32)
    valid = (col >= 0) & (col < image.shape[1]) & (row >= 0) & (row < image.shape[0])
    col, row = col[valid], row[valid]
    if len(col) == 0:
        return
    rgb = np.asarray(colors, dtype=np.float32)
    if rgb.ndim == 1:
        rgb = np.broadcast_to(rgb, (len(valid), 3))
    rgb = rgb[valid] * np.asarray(intensity, dtype=np.float32)[valid, None] if np.ndim(intensity) else rgb[valid] * intensity
    image[row, col] = np.maximum(image[row, col], rgb)


def _stamp_stars(image, width, height, columns, rows, x, screen_y, colors, intensity):
    dx = width / height / columns / SUPERSAMPLE
    dy = 1.0 / rows / SUPERSAMPLE
    for offset_x, offset_y, strength in (
        (0.0, 0.0, 1.0),
        (-dx, 0.0, 0.55),
        (dx, 0.0, 0.55),
        (0.0, -dy, 0.55),
        (0.0, dy, 0.55),
    ):
        _stamp_particles(
            image,
            width,
            height,
            columns,
            rows,
            x + offset_x,
            screen_y + offset_y,
            colors,
            intensity * strength,
        )


def _capsule_mask(x, y, start, end, radius, softness=0.0025):
    sx, sy = start
    ex, ey = end
    vx, vy = ex - sx, ey - sy
    amount = np.clip(((x - sx) * vx + (y - sy) * vy) / (vx * vx + vy * vy + 1e-8), 0.0, 1.0)
    distance = np.sqrt((x - (sx + amount * vx)) ** 2 + (y - (sy + amount * vy)) ** 2)
    return _smoothstep(radius + softness, max(0.0, radius - softness), distance)


def _draw_ground(image, x, y, texture):
    snowline = 0.003 + 0.006 * np.sin(x * 37.0) + 0.003 * np.sin(x * 83.0 + 1.7)
    ground = _smoothstep(snowline + 0.006, snowline - 0.004, y)
    ground *= _smoothstep(-0.20, -0.13, y)
    shade = 0.55 + 0.26 * texture + 0.19 * np.sin(x * 300.0 + y * 170.0)
    color = np.stack((0.035 * shade, 0.065 * shade, 0.11 * shade), axis=-1)
    _over(image, ground, color)

    crest = _smoothstep(0.004, 0.001, np.abs(y - snowline))
    _over(image, crest, np.array([0.53, 0.66, 0.78], dtype=np.float32), 0.38)
    snow_sparkle = ground * _smoothstep(0.74, 0.94, texture) * 0.62
    _over(image, snow_sparkle, np.array([0.62, 0.76, 0.96], dtype=np.float32))

    spacing = 32.0
    phase = np.mod((x + 1.0) * spacing, 1.0)
    blade_index = np.floor((x + 1.0) * spacing)
    blade_height = 0.010 + 0.020 * (0.5 + 0.5 * np.sin(blade_index * 7.3))
    blade_profile = np.sin(phase * np.pi)
    blade_y = snowline + blade_height * blade_profile
    blades = (np.abs(y - blade_y) < 0.0018) & (blade_profile > 0.22)
    _over(image, blades, np.array([0.20, 0.38, 0.27], dtype=np.float32), 0.85)


def _draw_tree(image, x, y, texture, growth):
    if growth <= 0.005:
        return

    region = _crop_region(image, x, y, -0.27, 0.27, -0.025, 0.73)
    if region is None:
        return
    texture_region = _crop_region(texture, x, y, -0.27, 0.27, -0.025, 0.73)
    if texture_region is None:
        return
    image, x, y = region
    texture = texture_region[0]
    ground_y = 0.006
    height = 0.68 * growth
    local_y = (y - ground_y) / max(height, 1e-5)
    depth = np.full(y.shape, -1.0, dtype=np.float32)
    selected_radius = np.zeros(y.shape, dtype=np.float32)
    selected_level = np.zeros(y.shape, dtype=np.float32)

    for index, (top, bottom, base_radius, branches) in enumerate(_TREE_TIERS):
        span = top - bottom
        inside_y = (local_y <= top) & (local_y >= bottom)
        progress = np.clip((top - local_y) / span, 0.0, 1.0)
        radius = base_radius * (0.10 + 0.90 * progress ** 0.76)
        angular = np.arctan2(np.sqrt(np.maximum(radius * radius - x * x, 0.0)), x)
        scallop = 0.91 + 0.09 * np.abs(np.cos(angular * branches * 0.5 + index * 0.45))
        radius = radius * scallop
        ratio = np.abs(x) / (radius + 1e-7)
        front_depth = np.sqrt(np.clip(1.0 - ratio * ratio, 0.0, 1.0))
        visible = inside_y & (ratio < 1.025) & (front_depth > depth)
        depth = np.where(visible, front_depth, depth)
        selected_radius = np.where(visible, radius, selected_radius)
        selected_level = np.where(visible, index, selected_level)

    coverage = _smoothstep(1.035, 0.96, np.abs(x) / (selected_radius + 1e-7))
    coverage *= (depth >= 0.0)
    radial = np.clip(np.abs(x) / (selected_radius + 1e-7), 0.0, 1.0)
    normal_x = np.sign(x) * radial
    diffuse = np.maximum(
        0.0,
        normal_x * _LIGHT[0] + depth * _LIGHT[2] + 0.34 * _LIGHT[1],
    )
    vertical = np.clip(local_y, 0.0, 1.0)
    grain = 0.83 + 0.30 * texture + 0.07 * np.sin(x * 610.0 + y * 810.0)
    shade = (0.52 + 0.62 * diffuse + 0.13 * depth) * grain
    lower_shadow = 1.0 - 0.20 * _smoothstep(0.0, 0.45, vertical)
    tier_ridge = 0.86 + 0.14 * np.sin((local_y * 47.0 + selected_level * 2.0) * np.pi) ** 2
    foliage = np.stack(
        (
            0.025 + 0.075 * shade,
            (0.22 + 0.30 * shade) * lower_shadow * tier_ridge,
            (0.065 + 0.15 * shade) * lower_shadow,
        ),
        axis=-1,
    )

    frost = np.clip((texture - 0.76) * 2.7, 0.0, 0.52)
    frost *= _smoothstep(0.64, 0.95, vertical) * (0.30 + 0.70 * (1.0 - depth))
    foliage = foliage * (1.0 - frost[..., None]) + np.array([0.60, 0.76, 0.89], dtype=np.float32) * frost[..., None]
    _over(image, coverage, foliage)

    trunk_top = ground_y + height * 0.15
    trunk = _smoothstep(0.008, 0.004, np.abs(x)) * _smoothstep(trunk_top + 0.003, trunk_top - 0.003, y)
    trunk *= _smoothstep(ground_y - 0.01, ground_y + 0.004, y)
    bark = np.stack(
        (
            0.20 + 0.09 * texture,
            0.105 + 0.05 * texture,
            0.045 + 0.025 * texture,
        ),
        axis=-1,
    )
    _over(image, trunk, bark)


def tree_radius_at(local_y):
    radius = 0.0
    for top, bottom, base_radius, _ in _TREE_TIERS:
        if bottom <= local_y <= top:
            progress = np.clip((top - local_y) / (top - bottom), 0.0, 1.0)
            radius = max(radius, base_radius * (0.10 + 0.90 * progress ** 0.76))
    return radius


def _draw_ornaments(image, x, y, growth, star, ornaments):
    if growth <= 0.01:
        return
    fractions, angles, palette_indices = ornaments
    height = 0.68 * growth
    for index, (fraction, angle, color_index) in enumerate(zip(fractions, angles, palette_indices)):
        yy = 0.015 + height * fraction
        local = np.clip((yy - 0.006) / height, 0.0, 1.0)
        radius = 0.92 * tree_radius_at(float(local))
        xx = radius * np.sin(angle)
        size = 0.0060 * (0.65 + 0.35 * local)
        patch_data = _crop_region(
            image, x, y, xx - size * 1.5, xx + size * 1.5,
            yy - size * 1.5, yy + size * 1.5,
        )
        if patch_data is None:
            continue
        patch, patch_x, patch_y = patch_data
        distance = np.sqrt((patch_x - xx) ** 2 + (patch_y - yy) ** 2)
        sphere = _smoothstep(size * 1.12, size * 0.90, distance)
        highlight = np.exp(-(((patch_x - (xx - size * 0.28)) / (size * 0.23)) ** 2
                             + ((patch_y - (yy + size * 0.30)) / (size * 0.20)) ** 2))
        normal_x = (patch_x - xx) / size
        shade = 0.42 + 0.48 * np.clip(0.7 - normal_x * _LIGHT[0], 0.0, 1.0)
        color = np.broadcast_to(_ORNAMENT_PALETTE[int(color_index)], patch.shape) * shade[..., None]
        color += highlight[..., None] * np.array([0.9, 0.83, 0.65], dtype=np.float32)
        _over(patch, sphere, color)

    if star <= 0.01:
        return
    star_x = 0.0
    star_y = 0.006 + height + 0.032
    star_data = _crop_region(
        image, x, y, star_x - 0.13, star_x + 0.13, star_y - 0.13, star_y + 0.13
    )
    if star_data is None:
        return
    image, x, y = star_data
    dx, dy = x - star_x, y - star_y
    angle = np.arctan2(dy, dx)
    radius = np.sqrt(dx * dx + dy * dy)
    edge_radius = 0.055 * (0.34 + 0.66 * np.maximum(np.cos(angle * 5.0), 0.0) ** 0.65)
    star_mask = _smoothstep(edge_radius + 0.0015, edge_radius - 0.0015, radius) * star
    glow = np.exp(-(radius / 0.13) ** 2) * 1.35 * star
    image += glow[..., None] * np.array([1.0, 0.58, 0.15], dtype=np.float32)
    gold = np.stack((0.96 + 0.04 * (1.0 - radius / 0.055),
                     0.68 + 0.30 * (1.0 - radius / 0.055),
                     0.20 + 0.28 * (1.0 - radius / 0.055)), axis=-1)
    _over(image, star_mask, np.clip(gold, 0.0, 1.0))


def _draw_gift(image, x, y, center, width, height, color, reveal):
    if reveal <= 0.005:
        return
    region = _crop_region(image, x, y, center - width * 0.9, center + width * 0.9, -0.055, 0.055)
    if region is None:
        return
    image, x, y = region
    left, right = center - width * 0.5, center + width * 0.5
    bottom, top = -0.048, -0.048 + height
    top_slope = 0.12 * (x - center)
    front = (x >= left) & (x <= right) & (y >= bottom) & (y <= top + top_slope)
    side = (x > right) & (x < right + width * 0.22) & (y >= bottom) & (y <= top - (x - right) * 0.18)
    top_face = (x >= left) & (x <= right + width * 0.22) & (y > top - 0.002) & (y <= top + height * 0.13)
    shadow = np.exp(-(((x - center) / (width * 0.75)) ** 2 + ((y + 0.019) / 0.010) ** 2))
    image *= 1.0 - (shadow * 0.48 * reveal)[..., None]

    face_shade = 0.79 + 0.21 * np.clip((x - left) / width, 0.0, 1.0)
    front_color = np.stack([color[channel] * face_shade for channel in range(3)], axis=-1)
    _over(image, side, np.asarray(color) * 0.56, reveal)
    _over(image, front, front_color, reveal)
    _over(image, top_face, np.asarray(color) * 1.18, reveal)

    ribbon = np.asarray([0.92, 0.72, 0.28], dtype=np.float32)
    vertical = np.abs(x - center) < width * 0.085
    horizontal = np.abs(y - (bottom + height * 0.48)) < height * 0.08
    _over(image, (front | side) & (vertical | horizontal), ribbon, reveal)
    outline = (
        (np.abs(x - left) < 0.0025)
        | (np.abs(x - right) < 0.0025)
        | (np.abs(y - bottom) < 0.0035)
        | (np.abs(y - (top + top_slope)) < 0.0035)
    ) & (front | side)
    _over(image, outline, np.asarray(color) * 0.42, reveal)
    bow_y = top + height * 0.10
    bow = np.zeros(x.shape, dtype=np.float32)
    for direction in (-1.0, 1.0):
        loop = ((x - (center + direction * width * 0.12)) / (width * 0.15)) ** 2
        loop = loop + ((y - bow_y) / (height * 0.12)) ** 2
        bow = np.maximum(bow, _smoothstep(1.14, 0.88, loop))
    _over(image, bow, ribbon, reveal)
    lid = (np.abs(y - top) < 0.0015) & (x >= left) & (x <= right + width * 0.2)
    _over(image, lid, np.asarray(color) * 1.32, reveal)


def _draw_sprout(image, x, y, center, visibility, base_y=0.009):
    if visibility <= 0.005:
        return
    top_y = base_y + 0.064
    region = _crop_region(
        image, x, y, center - 0.03, center + 0.03, base_y - 0.01, top_y + 0.012
    )
    if region is None:
        return
    image, x, y = region
    stem = _capsule_mask(x, y, (center, base_y), (center, top_y), 0.0018)
    _over(image, stem, np.array([0.34, 0.76, 0.31], dtype=np.float32), visibility)
    for side, leaf_offset in ((-1, 0.037), (1, 0.051), (-1, 0.061)):
        leaf_y = base_y + leaf_offset
        leaf_x = center + side * (0.009 if leaf_offset < 0.05 else 0.006)
        dx, dy = x - leaf_x, y - leaf_y
        angle = side * 0.72
        rx = dx * np.cos(angle) - dy * np.sin(angle)
        ry = dx * np.sin(angle) + dy * np.cos(angle)
        leaf = _smoothstep(1.12, 0.90, np.sqrt((rx / 0.010) ** 2 + (ry / 0.0045) ** 2))
        _over(image, leaf, np.array([0.24, 0.70, 0.28], dtype=np.float32), visibility)


def _draw_person(
    image,
    x,
    y,
    center,
    ground_y,
    coat,
    hair,
    reaching_to=None,
    reach=0.0,
    female=False,
    facing=1.0,
    scale=1.0,
    jump=0.0,
):
    jump = float(np.clip(jump, 0.0, 1.0))
    idle_x = center + facing * 0.036
    target_x = (
        idle_x + (reaching_to[0] - idle_x) * reach
        if reaching_to is not None
        else idle_x
    )
    x_min = min(center - 0.055 * scale, target_x - 0.02 * scale)
    x_max = max(center + 0.055 * scale, target_x + 0.02 * scale)
    region = _crop_region(
        image,
        x,
        y,
        x_min,
        x_max,
        ground_y - 0.035 * scale,
        ground_y + (0.19 + 0.052 * jump) * scale,
    )
    if region is None:
        return
    image, x, y = region
    x = center + (x - center) / scale
    y = ground_y + (y - ground_y) / scale
    shadow = np.exp(
        -(((x - center) / (0.040 + 0.012 * jump)) ** 2
          + ((y - ground_y + 0.002) / 0.010) ** 2)
    )
    image *= 1.0 - (0.38 - 0.19 * jump) * shadow[..., None]
    y = y - 0.052 * jump

    leg_color = np.asarray(coat, dtype=np.float32) * 0.48
    left_leg = _capsule_mask(
        x, y, (center - 0.010, ground_y + 0.047),
        (center - 0.014 - 0.007 * jump, ground_y + 0.008 + 0.012 * jump), 0.008,
    )
    right_leg = _capsule_mask(
        x, y, (center + 0.010, ground_y + 0.047),
        (center + 0.014 + 0.007 * jump, ground_y + 0.008 + 0.012 * jump), 0.008,
    )
    _over(image, left_leg, leg_color)
    _over(image, right_leg, leg_color)

    boots = _capsule_mask(
        x, y, (center - 0.020 - 0.007 * jump, ground_y + 0.006 + 0.012 * jump),
        (center - 0.008 - 0.007 * jump, ground_y + 0.005 + 0.012 * jump), 0.006,
    )
    boots = np.maximum(
        boots,
        _capsule_mask(
            x, y, (center + 0.008 + 0.007 * jump, ground_y + 0.006 + 0.012 * jump),
            (center + 0.022 + 0.007 * jump, ground_y + 0.005 + 0.012 * jump), 0.006,
        ),
    )
    _over(image, boots, np.array([0.12, 0.10, 0.12], dtype=np.float32))

    torso_t = np.clip((y - (ground_y + 0.048)) / 0.076, 0.0, 1.0)
    torso_width = 0.020 + 0.013 * torso_t
    torso = (y >= ground_y + 0.047) & (y <= ground_y + 0.125) & (np.abs(x - center) <= torso_width)
    cloth_noise = 0.90 + 0.10 * np.sin(x * 360.0 + y * 250.0)
    cloth = np.stack([coat[channel] * cloth_noise for channel in range(3)], axis=-1)
    _over(image, torso, cloth)
    if female:
        skirt_top = ground_y + 0.084
        skirt_bottom = ground_y + 0.041
        skirt_width = 0.014 + 0.026 * np.clip(
            (skirt_top - y) / (skirt_top - skirt_bottom), 0.0, 1.0
        )
        skirt = (
            (y >= skirt_bottom)
            & (y <= skirt_top)
            & (np.abs(x - center) <= skirt_width)
        )
        _over(image, skirt, np.asarray(coat) * 0.88)

    free_arm = _capsule_mask(
        x,
        y,
        (center - facing * 0.023, ground_y + 0.112),
        (center - facing * (0.038 + 0.010 * jump), ground_y + 0.064 + 0.050 * jump),
        0.0085,
    )
    _over(image, free_arm, np.asarray(coat) * 0.90)
    idle_hand = (center + facing * 0.036, ground_y + 0.060)
    if reaching_to is None:
        reaching_to = idle_hand
    target_world = (
        idle_hand[0] + (reaching_to[0] - idle_hand[0]) * reach,
        idle_hand[1] + (reaching_to[1] - idle_hand[1]) * reach,
    )
    target_world = (
        target_world[0] + facing * 0.012 * jump,
        target_world[1] + 0.052 * jump,
    )
    target = (
        center + (target_world[0] - center) / scale,
        ground_y + (target_world[1] - ground_y) / scale,
    )
    reaching_shoulder = center + (0.023 if target[0] >= center else -0.023)
    reaching_arm = _capsule_mask(x, y, (reaching_shoulder, ground_y + 0.112), target, 0.0085)
    _over(image, reaching_arm, np.asarray(coat) * 0.94)

    hand = np.sqrt((x - target[0]) ** 2 + (y - target[1]) ** 2)
    _over(image, _smoothstep(0.0065, 0.0045, hand), np.array([0.88, 0.56, 0.40], dtype=np.float32))

    neck = (np.abs(x - center) < 0.010) & (y >= ground_y + 0.116) & (y <= ground_y + 0.136)
    _over(image, neck, np.array([0.72, 0.39, 0.28], dtype=np.float32))

    head_y = ground_y + 0.147
    if female:
        ponytail = ((x - (center - facing * 0.033)) / 0.014) ** 2
        ponytail = ponytail + ((y - (head_y + 0.002)) / 0.025) ** 2
        _over(image, _smoothstep(1.08, 0.91, ponytail), np.asarray(hair))
    head_outer = ((x - center) / 0.030) ** 2 + ((y - head_y) / 0.033) ** 2
    _over(image, _smoothstep(1.06, 0.93, head_outer), np.asarray(hair))
    face_distance = ((x - center) / 0.0235) ** 2 + ((y - head_y) / 0.027) ** 2
    face = _smoothstep(1.04, 0.92, face_distance)
    face_light = 0.82 + 0.22 * np.clip((x - center + 0.025) / 0.05, 0.0, 1.0)
    face_color = np.stack((0.91 * face_light, 0.64 * face_light, 0.48 * face_light), axis=-1)
    _over(image, face, face_color)

    fringe = (y > head_y + 0.006) & (y < head_y + 0.021) & (np.abs(x - center) < 0.023)
    _over(image, fringe, np.asarray(hair) * 0.82)
    if female:
        side_hair = (y > ground_y + 0.090) & (y < head_y + 0.004) & (np.abs(x - center) > 0.020) & (np.abs(x - center) < 0.031)
        _over(image, side_hair, np.asarray(hair) * 0.88)

    eye_y = head_y + 0.002
    for eye_x in (center - 0.008, center + 0.008):
        eye = ((x - eye_x) / 0.0022) ** 2 + ((y - eye_y) / 0.0023) ** 2
        _over(image, _smoothstep(1.1, 0.85, eye), np.array([0.12, 0.075, 0.06], dtype=np.float32))
    mouth = _capsule_mask(x, y, (center - 0.003, head_y - 0.009), (center + 0.003, head_y - 0.009), 0.0011)
    _over(image, mouth, np.array([0.46, 0.15, 0.14], dtype=np.float32))

    scarf = (y > ground_y + 0.112) & (y < ground_y + 0.120) & (np.abs(x - center) < 0.022)
    _over(image, scarf, np.array([0.91, 0.70, 0.34], dtype=np.float32))


def build_scene(width, height, cell_width, cell_height, elapsed, state):
    """Create one supersampled RGB scene as normalized float colors."""
    columns = max(1, width // cell_width)
    rows = max(1, height // cell_height)
    raster_width = columns * SUPERSAMPLE
    raster_height = rows * SUPERSAMPLE
    px = (np.arange(raster_width, dtype=np.float32) + 0.5) * cell_width / SUPERSAMPLE
    py = (np.arange(raster_height, dtype=np.float32) + 0.5) * cell_height / SUPERSAMPLE
    x = ((px - width * 0.5) / height)[None, :]
    ground_pixel = height * 0.84
    y = ((ground_pixel - py) / height)[:, None]
    texture = _texture(raster_height, raster_width)

    sky = (py / height)[:, None]
    vignette = np.clip(1.0 - 0.32 * ((x / 0.31) ** 2 + ((sky - 0.44) / 0.68) ** 2), 0.48, 1.0)
    image = np.empty((raster_height, raster_width, 3), dtype=np.float32)
    image[..., 0] = (0.006 + 0.012 * (1.0 - sky)) * vignette
    image[..., 1] = (0.010 + 0.020 * (1.0 - sky)) * vignette
    image[..., 2] = (0.020 + 0.042 * (1.0 - sky)) * vignette

    horizon_haze = np.exp(-((y - 0.035) / 0.09) ** 2)
    horizon_haze = horizon_haze * np.exp(-((x / 0.48) ** 2))
    image += horizon_haze[..., None] * np.array(
        [0.008, 0.024, 0.035], dtype=np.float32
    )

    stars, snow, ornaments = _particles()
    star_x, star_y, star_brightness, star_phase = stars
    twinkle = star_brightness * (0.42 + 0.58 * (0.5 + 0.5 * np.sin(elapsed * 2.8 + star_phase)))
    star_colors = np.broadcast_to(np.array([0.78, 0.87, 1.0], dtype=np.float32), (len(twinkle), 3))
    aspect = width / height
    _stamp_stars(
        image, width, height, columns, rows, star_x * aspect, star_y,
        star_colors, twinkle,
    )

    floor_shadow = np.exp(-((x / 0.19) ** 4 + ((y + 0.002) / 0.019) ** 2))
    image *= 1.0 - 0.28 * floor_shadow[..., None]
    _draw_ground(image, x, y, texture)

    # Gentle snow mounds behind the central subjects.
    mound = _smoothstep(1.02, 0.92, np.sqrt((x / 0.48) ** 2 + ((y + 0.015) / 0.040) ** 2))
    _over(image, mound * 0.34, np.array([0.42, 0.58, 0.75], dtype=np.float32))

    _draw_tree(image, x, y, texture, state.tree_growth)
    _draw_ornaments(image, x, y, state.tree_growth, state.star, ornaments)

    snow_x, snow_y, snow_speed, snow_phase = snow
    fall = (snow_y + elapsed * snow_speed / max(height / 700.0, 0.5)) % 0.94
    drift = (snow_x + 0.012 * np.sin(elapsed * 0.75 + snow_phase)) * aspect
    amount = state.snowfall
    snow_color = np.stack(
        (0.56 + 0.26 * np.sin(snow_phase),
         0.69 + 0.22 * np.sin(snow_phase),
         np.ones_like(snow_phase)),
        axis=-1,
    ) * (0.34 + 0.66 * amount)
    visible_snow = fall < (ground_pixel / height - 0.015)
    _stamp_particles(
        image, width, height, columns, rows, drift[visible_snow], fall[visible_snow],
        snow_color[visible_snow], amount,
    )

    if state.progress < 0.30:
        transfer = _smoothstep(0.18, 0.29, state.progress)
        sprout_x = 0.116 * (1.0 - transfer)
        sprout_base_y = 0.055 * (1.0 - transfer) + 0.009 * transfer
        _draw_sprout(
            image,
            x,
            y,
            sprout_x,
            1.0 - state.tree_growth,
            base_y=sprout_base_y,
        )

    if state.decoration > 0.02:
        gifts = (
            (-0.270, 0.050, 0.045, [0.76, 0.12, 0.16]),
            (-0.205, 0.043, 0.037, [0.12, 0.31, 0.76]),
            (-0.135, 0.052, 0.046, [0.84, 0.49, 0.13]),
            (-0.065, 0.044, 0.039, [0.42, 0.16, 0.64]),
            (-0.390, 0.040, 0.035, [0.96, 0.55, 0.12]),
            (-0.330, 0.035, 0.031, [0.18, 0.54, 0.42]),
            (0.065, 0.050, 0.044, [0.76, 0.12, 0.16]),
            (0.135, 0.045, 0.037, [0.12, 0.31, 0.76]),
            (0.205, 0.052, 0.046, [0.10, 0.55, 0.31]),
            (0.270, 0.045, 0.039, [0.12, 0.52, 0.58]),
            (0.330, 0.035, 0.031, [0.88, 0.70, 0.28]),
            (0.390, 0.040, 0.035, [0.68, 0.18, 0.34]),
        )
        for center, gift_width, gift_height, color in gifts:
            _draw_gift(
                image,
                x,
                y,
                center,
                gift_width,
                gift_height,
                np.asarray(color, dtype=np.float32),
                state.decoration,
            )

    boy_center = 0.48 + 0.09 * state.step_back
    girl_center = -0.48 - 0.09 * state.step_back + 0.20 * state.girl_planting
    sprout_x = 0.116 * (1.0 - _smoothstep(0.18, 0.29, state.progress))
    boy_reach = 1.0 - _smoothstep(0.18, 0.36, state.progress)
    _draw_person(
        image, x, y, boy_center, -0.002, np.array([0.22, 0.42, 0.82], dtype=np.float32),
        np.array([0.10, 0.055, 0.034], dtype=np.float32),
        reaching_to=(sprout_x, 0.055), reach=boy_reach,
        facing=-1.0, scale=2.0, jump=state.boy_jump,
    )
    girl_target = (sprout_x, 0.022)
    _draw_person(
        image, x, y, girl_center, -0.002, np.array([0.82, 0.20, 0.27], dtype=np.float32),
        np.array([0.20, 0.075, 0.035], dtype=np.float32),
        reaching_to=girl_target, reach=state.girl_planting, female=True,
        facing=1.0, scale=2.0, jump=state.girl_jump,
    )

    return np.clip(image, 0.0, 1.0)
