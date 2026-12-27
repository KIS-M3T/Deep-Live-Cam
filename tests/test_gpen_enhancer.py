"""Unit tests for the unified GPEN enhancer base and wrappers."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import modules.globals as settings
from modules.processors.frame import (
    _gpen_base,
    face_enhancer_gpen256,
    face_enhancer_gpen512,
)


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


class GpenEnhancerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((320, 520, 3), 24, np.uint8)
        self.face_a = _make_face(0)
        self.face_b = _make_face(160)
        face_enhancer_gpen256._impl.reset_cache()
        face_enhancer_gpen512._impl.reset_cache()
        settings_patch = patch.multiple(settings, many_faces=False, map_faces=False)
        settings_patch.start()
        self.addCleanup(settings_patch.stop)

    def test_wrappers_preserve_expected_metadata(self) -> None:
        self.assertEqual(face_enhancer_gpen256.INPUT_SIZE, 256)
        self.assertEqual(face_enhancer_gpen256.MODEL_FILE, "GPEN-BFR-256.onnx")
        self.assertEqual(face_enhancer_gpen512.INPUT_SIZE, 512)
        self.assertEqual(face_enhancer_gpen512.MODEL_FILE, "GPEN-BFR-512.onnx")

    def test_many_faces_enhances_all_detected_faces(self) -> None:
        settings.many_faces = True
        for mod in (face_enhancer_gpen256, face_enhancer_gpen512):
            size = mod.INPUT_SIZE
            session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
            with self.subTest(size=size), \
                 patch.object(mod._impl, "get_enhancer", return_value=session), \
                 patch.object(_gpen_base, "run_inference",
                              return_value=np.ones((1, 3, size, size), np.float32)) as run:
                result = mod.process_frame(None, self.frame.copy(), [self.face_a, self.face_b])
                self.assertEqual(run.call_count, 2)
                self.assertGreater(result[167, 180, 0], 170)
                self.assertGreater(result[167, 340, 0], 170)

    def test_single_face_mode_processes_only_first_face(self) -> None:
        settings.many_faces = False
        size = face_enhancer_gpen256.INPUT_SIZE
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
        with patch.object(face_enhancer_gpen256._impl, "get_enhancer", return_value=session), \
             patch.object(_gpen_base, "run_inference",
                          return_value=np.ones((1, 3, size, size), np.float32)) as run:
            result = face_enhancer_gpen256.process_frame(
                None, self.frame.copy(), [self.face_a, self.face_b]
            )
            run.assert_called_once()
            self.assertGreater(result[167, 180, 0], 170)
            self.assertEqual(result[167, 340, 0], 24)

    def test_live_cache_reuses_crop_and_realigns_to_current_face(self) -> None:
        size = face_enhancer_gpen256.INPUT_SIZE
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
        with patch.object(face_enhancer_gpen256._impl, "get_enhancer", return_value=session), \
             patch.object(_gpen_base, "run_inference",
                          return_value=np.ones((1, 3, size, size), np.float32)) as run:
            first = face_enhancer_gpen256.process_frame(None, self.frame.copy(), [self.face_a])
            self.assertEqual(run.call_count, 1)
            # With enhanced_bgr cached and frame_count reset to 0, the next call
            # increments to 1 (odd) and must reuse the cached crop without inference.
            face_enhancer_gpen256._impl.live_cache["frame_count"] = 0
            shifted = _make_face(30)
            second = face_enhancer_gpen256.process_frame(None, self.frame.copy(), [shifted])
            self.assertEqual(run.call_count, 1)
            np.testing.assert_allclose(second, np.roll(first, 30, axis=1), atol=1)


if __name__ == "__main__":
    unittest.main()
