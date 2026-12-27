"""Unit tests for enhancer blend control and CodeFormer ONNX enhancer."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import modules.globals as settings
from modules.processors.frame import face_enhancer_codeformer as cf
from modules.processors.frame._face_blend import paste_face


def _make_face(offset_x: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(
        bbox=np.float32([100 + offset_x, 60, 260 + offset_x, 260]),
        kps=np.float32([
            [143 + offset_x, 130],
            [217 + offset_x, 130],
            [180 + offset_x, 167],
            [152 + offset_x, 209],
            [208 + offset_x, 209],
        ]),
    )


class EnhancerBlendAndCodeFormerTests(unittest.TestCase):
    def test_paste_face_blend_scales_and_skips_zero(self) -> None:
        base = np.full((200, 200, 3), 20, dtype=np.uint8)
        crop = np.full((128, 128, 3), 220, dtype=np.uint8)
        inv = np.float32([[1, 0, 36], [0, 1, 36]])

        zero = paste_face(base.copy(), crop, inv, blend=0.0)
        np.testing.assert_array_equal(zero, base)

        half = paste_face(base.copy(), crop, inv, blend=0.5)
        full = paste_face(base.copy(), crop, inv, blend=1.0)
        self.assertGreater(int(full[100, 100, 0]), int(half[100, 100, 0]))
        self.assertGreater(int(half[100, 100, 0]), int(base[100, 100, 0]))

    def test_codeformer_passes_fidelity_weight_and_supports_many_faces(self) -> None:
        captured_feeds: list[dict] = []

        class _FakeSession:
            def get_inputs(self):
                return [
                    SimpleNamespace(name="input", shape=[1, 3, 512, 512]),
                    SimpleNamespace(name="weight", shape=[1]),
                ]

            def run(self, _outputs, feed):
                captured_feeds.append(feed)
                return [np.ones((1, 3, 512, 512), dtype=np.float32)]

        cf._impl.reset_cache()
        frame = np.full((320, 520, 3), 24, dtype=np.uint8)
        face_a = _make_face(0)
        face_b = _make_face(160)

        patcher = patch.multiple(
            settings, many_faces=True, map_faces=False, codeformer_fidelity=0.73, enhancer_blend=0.8
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        with patch.object(cf._impl, "get_enhancer", return_value=_FakeSession()):
            out = cf.process_frame(None, frame, [face_a, face_b])

        self.assertEqual(len(captured_feeds), 2)
        self.assertAlmostEqual(float(captured_feeds[0]["weight"][0]), 0.73, places=5)
        self.assertEqual(captured_feeds[0]["weight"].dtype, np.float64)
        self.assertGreater(int(out[167, 180, 0]), 120)
        self.assertGreater(int(out[167, 340, 0]), 120)


if __name__ == "__main__":
    unittest.main()
