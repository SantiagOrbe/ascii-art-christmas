import os
import unittest

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame

from procedural_scene import SUPERSAMPLE, build_scene
from renderer import render_frame
from timeline import story_state


WINDOW_SIZE = (960, 540)
CELL_SIZE = (8, 16)


class ProceduralSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    def test_scene_is_supersampled_finite_and_colored(self):
        state = story_state(8.5, 10.0)
        image = build_scene(*WINDOW_SIZE, *CELL_SIZE, 8.5, state)
        rows = WINDOW_SIZE[1] // CELL_SIZE[1]
        columns = WINDOW_SIZE[0] // CELL_SIZE[0]
        self.assertEqual(
            image.shape,
            (rows * SUPERSAMPLE, columns * SUPERSAMPLE, 3),
        )
        self.assertTrue(np.isfinite(image).all())
        self.assertGreater(float(image.max()), 0.5)
        self.assertGreater(float(image.std()), 0.03)
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)

    def test_growth_changes_scene_from_intro_to_finale(self):
        intro = build_scene(*WINDOW_SIZE, *CELL_SIZE, 0.0, story_state(0.0, 10.0))
        finale = build_scene(*WINDOW_SIZE, *CELL_SIZE, 9.5, story_state(9.5, 10.0))
        self.assertGreater(float(np.abs(finale - intro).mean()), 0.01)

    def test_ascii_renderer_draws_scene_to_pygame_surface(self):
        surface = pygame.Surface(WINDOW_SIZE)
        font = pygame.font.SysFont("consolas", 10, bold=True)
        render_frame(surface, font, 8.5, story_state(8.5, 10.0))
        self.assertGreater(surface.get_bounding_rect().width, 900)
        pixels = pygame.surfarray.array3d(surface)
        self.assertGreater(int(np.count_nonzero(np.any(pixels > 45, axis=2))), 100)

    def test_intro_shows_sprout_at_boy_handoff_height(self):
        surface = pygame.Surface(WINDOW_SIZE)
        font = pygame.font.SysFont("consolas", 10, bold=True)
        render_frame(surface, font, 0.0, story_state(0.0, 10.0))
        pixels = pygame.surfarray.array3d(surface).transpose(1, 0, 2)

        sprout = pixels[370:440, 500:580]
        green_pixels = (
            (sprout[..., 1] > 70)
            & (sprout[..., 1] > sprout[..., 0] * 1.35)
            & (sprout[..., 1] > sprout[..., 2] * 1.1)
        )
        self.assertGreater(int(np.count_nonzero(green_pixels)), 8)

    def test_finale_has_visible_star_gifts_and_characters_on_both_sides(self):
        surface = pygame.Surface(WINDOW_SIZE)
        font = pygame.font.SysFont("consolas", 10, bold=True)
        render_frame(surface, font, 10.0, story_state(10.0, 10.0))
        pixels = pygame.surfarray.array3d(surface).transpose(1, 0, 2)

        star = pixels[0:140, 420:540]
        gold_pixels = (star[..., 0] > 170) & (star[..., 1] > 120) & (star[..., 2] < 120)
        self.assertGreater(int(np.count_nonzero(gold_pixels)), 20)

        gifts = pixels[380:520, 290:670]
        red_pixels = (gifts[..., 0] > 190) & (gifts[..., 1] < 170)
        blue_pixels = (gifts[..., 2] > 190) & (gifts[..., 0] > 80)
        self.assertGreater(int(np.count_nonzero(red_pixels)), 15)
        self.assertGreater(int(np.count_nonzero(blue_pixels)), 15)

        girl = pixels[270:500, 140:360]
        boy = pixels[270:500, 600:820]
        girl_red = (girl[..., 0] > 80) & (girl[..., 0] > girl[..., 1] * 1.5)
        boy_blue = (boy[..., 2] > 90) & (boy[..., 2] > boy[..., 0] * 1.4)
        self.assertGreater(int(np.count_nonzero(girl_red)), 20)
        self.assertGreater(int(np.count_nonzero(boy_blue)), 20)

if __name__ == "__main__":
    unittest.main()
