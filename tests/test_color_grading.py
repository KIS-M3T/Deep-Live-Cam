"""Unit tests for real-time color grading and LAB lighting match."""

from __future__ import annotations

import unittest

import numpy as np

from modules.processors.frame.color_grading import (
    ColorGradingParams,
    apply_color_grading,
    blend_lab_color_match,
)


class ColorGradingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((100, 100, 3), 100, dtype=np.uint8)

    def test_identity_returns_same_object_without_copy(self) -> None:
        params = ColorGradingParams()
        self.assertTrue(params.is_identity())
        result = apply_color_grading(self.frame, params)
        self.assertIs(result, self.frame)

    def test_brightness_contrast_and_gamma_modify_pixels(self) -> None:
        bright = apply_color_grading(self.frame, ColorGradingParams(brightness=0.5))
        self.assertGreater(bright.mean(), self.frame.mean())

        dark = apply_color_grading(self.frame, ColorGradingParams(brightness=-0.5))
        self.assertLess(dark.mean(), self.frame.mean())

        high_gamma = apply_color_grading(self.frame, ColorGradingParams(gamma=2.0))
        self.assertGreater(high_gamma.mean(), self.frame.mean())

    def test_temperature_shifts_red_and_blue_channels(self) -> None:
        warm = apply_color_grading(self.frame, ColorGradingParams(temperature=1.0))
        self.assertGreater(warm[50, 50, 2], warm[50, 50, 0])

        cool = apply_color_grading(self.frame, ColorGradingParams(temperature=-1.0))
        self.assertGreater(cool[50, 50, 0], cool[50, 50, 2])

    def test_roi_grading_preserves_background(self) -> None:
        result = apply_color_grading(
            self.frame,
            ColorGradingParams(brightness=0.8),
            roi_bboxes=[(30, 30, 70, 70)],
        )
        self.assertGreater(result[50, 50, 0], 140)
        self.assertEqual(result[5, 5, 0], 100)

    def test_lab_color_match_strength(self) -> None:
        swapped = np.full((64, 64, 3), 80, dtype=np.uint8)
        target = np.full((64, 64, 3), (40, 120, 200), dtype=np.uint8)

        self.assertIs(blend_lab_color_match(swapped, target, 0.0), swapped)
        matched = blend_lab_color_match(swapped, target, 1.0)
        self.assertNotEqual(int(matched[32, 32, 2]), int(swapped[32, 32, 2]))


if __name__ == "__main__":
    unittest.main()
