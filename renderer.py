import math
from functools import lru_cache

import numpy as np

from drawing import CharacterGrid
from procedural_scene import SUPERSAMPLE, build_scene, tree_radius_at


RAMP = " .'`^,:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
COLOR_LEVELS = 24
_DITHER = None
LARGE_GIFT = (
    " .-----. ",
    "/   *   /|",
    "+-------+ |",
    "|   |   | +",
    "+-------+/",
)
SMALL_GIFT = (
    " .----. ",
    "/  *  /|",
    "+-----+ |",
    "|  |  | +",
    "+-----+/",
)
STAR_GLYPH = (
    "   *   ",
    "  ***  ",
    "*******",
    " ***** ",
    "  ***  ",
)
TREE_LIGHT_COLORS = (
    (255, 202, 105),
    (255, 104, 112),
    (108, 244, 154),
    (112, 176, 255),
    (255, 142, 222),
)


@lru_cache(maxsize=16000)
def _glyph(font, char, color):
    return font.render(char, True, color)


def _dither(rows, columns):
    global _DITHER
    if _DITHER is None or _DITHER.shape != (rows, columns):
        rng = np.random.default_rng(5)
        _DITHER = rng.random((rows, columns), dtype=np.float32) - 0.5
    return _DITHER


def _draw_ascii(screen, font, image):
    cell_width, cell_height = font.size("M")
    columns = max(1, screen.get_width() // cell_width)
    rows = max(1, screen.get_height() // cell_height)
    cells = image.reshape(rows, SUPERSAMPLE, columns, SUPERSAMPLE, 3).mean(axis=(1, 3))
    luminance = 0.30 * cells[..., 0] + 0.59 * cells[..., 1] + 0.11 * cells[..., 2]
    ramp_index = np.clip(
        (np.power(luminance, 0.78) * (len(RAMP) - 1) + _dither(rows, columns) * 0.32)
        .astype(np.int32),
        0,
        len(RAMP) - 1,
    )
    characters = np.asarray(list(RAMP))[ramp_index]
    color_levels = np.clip((cells * (COLOR_LEVELS - 0.01)).astype(np.int32), 0, COLOR_LEVELS - 1)
    mask = luminance > 0.06
    row_indices, column_indices = np.nonzero(mask)
    blits = []
    for row, column in zip(row_indices.tolist(), column_indices.tolist()):
        char = str(characters[row, column])
        if char == " ":
            continue
        color = tuple((color_levels[row, column] * 255 // (COLOR_LEVELS - 1)).tolist())
        blits.append((_glyph(font, char, color), (column * cell_width, row * cell_height)))
    screen.blits(blits, doreturn=False)
    return columns, rows


def _bloom(image):
    bright = np.clip(image - 0.46, 0.0, None)
    glow = np.zeros_like(bright)
    for distance, weight in ((1, 0.18), (3, 0.14), (7, 0.08)):
        blur = (
            np.roll(bright, distance, axis=0)
            + np.roll(bright, -distance, axis=0)
            + np.roll(bright, distance, axis=1)
            + np.roll(bright, -distance, axis=1)
        ) * 0.25
        glow += blur * weight
    return np.clip(image + glow, 0.0, 1.0)


def _draw_tree_lights(overlay, height, elapsed, intensity):
    if intensity <= 0.01:
        return
    tree_height = 0.68
    center = overlay.columns // 2
    for index in range(72):
        fraction = (index / 72.0 * 0.76) + 0.12
        world_y = 0.006 + tree_height * fraction
        local_y = (world_y - 0.006) / tree_height
        radius = tree_radius_at(local_y) * 0.90
        angle = index * 2.39996 + elapsed * 0.015
        column = round(center + math.sin(angle) * radius * height / overlay.cell_width)
        row = round((0.84 - world_y) * height / overlay.cell_height)
        pulse = (0.58 + 0.42 * math.sin(elapsed * 4.5 - index * 0.72)) * intensity
        base_color = TREE_LIGHT_COLORS[index % len(TREE_LIGHT_COLORS)]
        brightness = 0.72 + 0.28 * pulse
        color = tuple(round(channel * brightness) for channel in base_color)
        overlay.put(column, row, "*" if index % 4 == 0 or pulse > 0.84 else "o", color)


def render_frame(screen, font, elapsed, state):
    screen.fill((2, 4, 9))
    image = build_scene(
        screen.get_width(),
        screen.get_height(),
        *font.size("M"),
        elapsed,
        state,
    )
    columns, rows = _draw_ascii(screen, font, _bloom(image))

    overlay = CharacterGrid(screen.get_width(), screen.get_height(), font)
    _draw_tree_lights(overlay, screen.get_height(), elapsed, state.lights)
    if state.decoration > 0.02:
        gift_colors = (
            (255, 112, 122),
            (125, 182, 255),
            (255, 214, 132),
            (195, 139, 255),
            (128, 231, 173),
        )
        gift_shapes = (LARGE_GIFT, SMALL_GIFT, LARGE_GIFT, SMALL_GIFT, LARGE_GIFT)
        gift_x = (
            columns // 2 - 27,
            columns // 2 - 16,
            columns // 2 - 5,
            columns // 2 + 6,
            columns // 2 + 17,
        )
        gift_y = max(0, rows - 10)
        for x, shape, color in zip(gift_x, gift_shapes, gift_colors):
            tint = tuple(round(channel * state.decoration) for channel in color)
            overlay.lines(x, gift_y, shape, tint)
        lower_gift_x = (
            columns // 2 - 24,
            columns // 2 - 12,
            columns // 2,
            columns // 2 + 12,
        )
        lower_gift_colors = (
            (255, 178, 92),
            (141, 231, 183),
            (205, 150, 255),
            (255, 128, 151),
        )
        for x, color in zip(lower_gift_x, lower_gift_colors):
            tint = tuple(round(channel * state.decoration) for channel in color)
            overlay.lines(x, min(rows - 5, gift_y + 5), SMALL_GIFT, tint)
    if state.star > 0.02:
        pulse = 0.88 + 0.12 * (0.5 + 0.5 * math.sin(elapsed * 3.4))
        gold = (
            round((110 + 145 * state.star) * pulse),
            round((65 + 165 * state.star) * pulse),
            round((24 + 46 * state.star) * pulse),
        )
        star_y = max(0, round(rows * 0.045))
        overlay.lines(columns // 2 - 2, star_y, STAR_GLYPH, gold)
        sparkle = (round(255 * pulse), round(218 * pulse), round(128 * pulse))
        overlay.put(columns // 2 - 4, star_y + 2, ".", sparkle)
        overlay.put(columns // 2 + 4, star_y + 2, ".", sparkle)
    overlay.blits(screen)
