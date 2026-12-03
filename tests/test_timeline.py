import unittest

from timeline import Phase, smoothstep, story_state


class StoryTimelineTests(unittest.TestCase):
    def test_story_phases_follow_the_narrative(self):
        duration = 20.0
        self.assertEqual(story_state(0, duration).phase, Phase.GIFTING)
        self.assertEqual(story_state(5, duration).phase, Phase.PLANTING)
        self.assertEqual(story_state(8, duration).phase, Phase.GROWING)
        self.assertEqual(story_state(14, duration).phase, Phase.DECORATING)
        self.assertEqual(story_state(18, duration).phase, Phase.FINALE)

    def test_animation_progress_is_clamped_and_finishes_decorated(self):
        before = story_state(-1, 10)
        final = story_state(20, 10)
        self.assertEqual(before.progress, 0.0)
        self.assertEqual(before.tree_growth, 0.0)
        self.assertEqual(final.progress, 1.0)
        self.assertEqual(final.tree_growth, 1.0)
        self.assertEqual(final.decoration, 1.0)
        self.assertEqual(final.lights, 1.0)
        self.assertEqual(final.star, 1.0)

    def test_finale_hold_staggers_and_settles_character_jumps(self):
        boy_first = story_state(18.4, 18.0, 30.0)
        girl_joins = story_state(18.9, 18.0, 30.0)
        settled = story_state(48.0, 18.0, 30.0)
        no_hold = story_state(18.4, 18.0, 0.0)

        self.assertGreater(boy_first.boy_jump, 0.0)
        self.assertEqual(boy_first.girl_jump, 0.0)
        self.assertGreater(girl_joins.girl_jump, 0.0)
        self.assertEqual(settled.boy_jump, 0.0)
        self.assertEqual(settled.girl_jump, 0.0)
        self.assertEqual(no_hold.boy_jump, 0.0)

    def test_smoothstep_has_stable_endpoints(self):
        self.assertEqual(smoothstep(1, 2, 1), 0.0)
        self.assertEqual(smoothstep(1, 2, 2), 1.0)


if __name__ == "__main__":
    unittest.main()
