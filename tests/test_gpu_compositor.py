"""Unit tests for the fused GPU/CPU crop compositor."""

from __future__ import annotations

import unittest

import numpy as np

from modules.gpu_compositor import composite_crop, sharpen_crop


class GpuCompositorTests(unittest.TestCase):
    def test_composite_crop_full_zero_and_half_alpha(self) -> None:
        target = np.full((32, 32, 3), 20, dtype=np.uint8)
        fake = np.full((32, 32, 3), 220, dtype=np.uint8)

        np.testing.assert_array_equal(
            composite_crop(target, fake, np.zeros((32, 32), dtype=np.uint8), use_cuda=False),
            target,
        )
        full = composite_crop(target, fake, np.full((32, 32), 255, dtype=np.uint8), use_cuda=False)
        np.testing.assert_allclose(full, fake, atol=1)

        half = composite_crop(target, fake, np.full((32, 32), 128, dtype=np.uint8), use_cuda=False)
        self.assertTrue(110 <= int(half[16, 16, 0]) <= 130)

    def test_sharpen_crop_identity_at_zero(self) -> None:
        crop = np.full((32, 32, 3), 100, dtype=np.uint8)
        self.assertIs(sharpen_crop(crop, 0.0), crop)
        sharpened = sharpen_crop(crop, 0.5)
        self.assertEqual(sharpened.shape, crop.shape)


if __name__ == "__main__":
    unittest.main()
