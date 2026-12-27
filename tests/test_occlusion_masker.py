"""Unit tests for ONNX occlusion / BiSeNet face-parsing masker."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from modules.processors.frame.occlusion import (
    CELEBA_GLASSES_CLASS,
    OcclusionMaskConfig,
    OnnxOcclusionMasker,
    combine_alpha_with_occlusion,
)


class _StubOccluderSession:
    def __init__(self, output: np.ndarray, shape=(1, 3, 64, 64)) -> None:
        self._output = output
        self._shape = shape

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=list(self._shape))]

    def run(self, _outputs, _feed):
        return [self._output]


class OcclusionMaskerTests(unittest.TestCase):
    def test_single_channel_occluder_with_logits(self) -> None:
        logits = np.full((1, 1, 64, 64), 10.0, dtype=np.float32)
        logits[:, :, :32, :] = -10.0  # occluded top half
        masker = OnnxOcclusionMasker(session=_StubOccluderSession(logits))
        crop = np.zeros((128, 128, 3), dtype=np.uint8)

        mask = masker.predict_mask(crop, config=OcclusionMaskConfig(blur_radius=0, erode_px=0))
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertEqual(mask.shape, (128, 128))
        self.assertLess(float(mask[10, 64]), 0.05)
        self.assertGreater(float(mask[100, 64]), 0.95)

    def test_bisenet_excludes_glasses_unless_enabled(self) -> None:
        seg = np.zeros((1, 19, 64, 64), dtype=np.float32)
        seg[0, 1, :, :] = 1.0  # skin everywhere
        seg[0, CELEBA_GLASSES_CLASS, 16:32, 16:48] = 5.0  # glasses region
        masker = OnnxOcclusionMasker(session=_StubOccluderSession(seg))
        crop = np.zeros((64, 64, 3), dtype=np.uint8)

        excl = masker.predict_mask(
            crop, config=OcclusionMaskConfig(blur_radius=0, erode_px=0, include_glasses=False)
        )
        incl = masker.predict_mask(
            crop, config=OcclusionMaskConfig(blur_radius=0, erode_px=0, include_glasses=True)
        )
        assert excl is not None and incl is not None
        self.assertEqual(float(excl[24, 32]), 0.0)
        self.assertEqual(float(incl[24, 32]), 1.0)
        self.assertEqual(float(excl[50, 32]), 1.0)

    def test_combine_alpha_with_occlusion(self) -> None:
        alpha = np.full((128, 128), 200, dtype=np.uint8)
        self.assertIs(combine_alpha_with_occlusion(alpha, None), alpha)

        occ = np.ones((64, 64), dtype=np.float32)
        occ[:, :32] = 0.0
        combined = combine_alpha_with_occlusion(alpha, occ)
        self.assertEqual(int(combined[64, 10]), 0)
        self.assertEqual(int(combined[64, 100]), 200)


if __name__ == "__main__":
    unittest.main()
