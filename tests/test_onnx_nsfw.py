"""Unit tests for lightweight ONNX-first NSFW classifier."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from modules import predicter


class _FakeNsfwSession:
    def __init__(self, output: np.ndarray, layout: str = "NHWC") -> None:
        self._output = output
        self._shape = [1, 224, 224, 3] if layout == "NHWC" else [1, 3, 224, 224]

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=self._shape)]

    def run(self, _outputs, _feed):
        return [self._output]


class OnnxNsfwTests(unittest.TestCase):
    def test_preprocess_layouts_and_yahoo_mean_subtraction(self) -> None:
        frame = np.full((100, 120, 3), (104, 117, 123), dtype=np.uint8)
        nhwc = predicter.preprocess_nsfw_frame(frame, layout="NHWC")
        nchw = predicter.preprocess_nsfw_frame(frame, layout="NCHW")
        self.assertEqual(nhwc.shape, (1, 224, 224, 3))
        self.assertEqual(nchw.shape, (1, 3, 224, 224))
        np.testing.assert_allclose(nhwc, 0.0, atol=1e-4)
        np.testing.assert_allclose(nchw, 0.0, atol=1e-4)

    def test_onnx_classifier_threshold_probabilities_and_logits(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        safe_clf = predicter.OnnxNsfwClassifier(
            session=_FakeNsfwSession(np.array([[0.95, 0.05]], dtype=np.float32))
        )
        self.assertFalse(safe_clf.predict_frame(frame))

        nsfw_clf = predicter.OnnxNsfwClassifier(
            session=_FakeNsfwSession(np.array([[0.05, 0.95]], dtype=np.float32), layout="NCHW")
        )
        self.assertTrue(nsfw_clf.predict_frame(frame))

        logit_clf = predicter.OnnxNsfwClassifier(
            session=_FakeNsfwSession(np.array([[-5.0, 5.0]], dtype=np.float32))
        )
        self.assertGreater(logit_clf.predict_probability(frame), 0.99)

    def test_graceful_false_when_no_backend_installed(self) -> None:
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        with patch.object(predicter, "_get_onnx_classifier", return_value=None), \
             patch.object(predicter, "_import_legacy_opennsfw2", return_value=None):
            self.assertFalse(predicter.predict_frame(frame))
            self.assertFalse(predicter.predict_image("missing.png"))
            self.assertFalse(predicter.predict_video("missing.mp4"))


if __name__ == "__main__":
    unittest.main()
