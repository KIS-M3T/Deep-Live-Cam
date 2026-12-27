"""Lightweight ONNX-first NSFW classifier with optional legacy opennsfw2 fallback."""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Any, Optional

import cv2
import numpy as np

import modules.globals
from modules.gpu_processing import gpu_cvt_color
from modules.logging_config import get_logger
from modules.paths import MODELS_DIR
from modules.typing import Frame

logger = get_logger("predicter")

MAX_PROBABILITY: float = 0.85
ONNX_NSFW_MODEL_FILE = "opennsfw2.onnx"
_YAHOO_BGR_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)

_legacy_model: Any = None
_onnx_classifier: Optional[OnnxNsfwClassifier] = None
_lock = threading.Lock()
_warned_unavailable = False


def preprocess_nsfw_frame(
    frame: np.ndarray[Any, Any],
    *,
    layout: str = "NHWC",
    size: int = 224,
) -> np.ndarray[Any, Any]:
    """Resize a BGR frame and subtract OpenNSFW2 Yahoo channel means."""
    resized = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    centered = resized - _YAHOO_BGR_MEAN
    if layout.upper() == "NCHW":
        return np.transpose(centered, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    return centered[np.newaxis, ...].astype(np.float32)


def _nsfw_prob_from_output(output: np.ndarray[Any, Any]) -> float:
    vec = np.asarray(output, dtype=np.float32).reshape(-1)
    if vec.size == 1:
        val = float(vec[0])
        if 0.0 <= val <= 1.0:
            return val
        return float(1.0 / (1.0 + np.exp(-max(-40.0, min(40.0, val)))))
    if vec.size >= 2:
        if float(vec.min()) < 0.0 or float(vec.max()) > 1.0 or abs(float(vec.sum()) - 1.0) > 0.05:
            shifted = vec - float(vec.max())
            exps = np.exp(shifted)
            probs = exps / float(exps.sum())
            return float(probs[1])
        return float(vec[1])
    return 0.0


class OnnxNsfwClassifier:
    """Self-contained ONNX Runtime NSFW classifier (no TensorFlow/Keras)."""

    def __init__(
        self,
        session: Optional[Any] = None,
        model_path: Optional[str] = None,
        *,
        threshold: float = MAX_PROBABILITY,
    ) -> None:
        self._session = session
        self._model_path = model_path or os.path.join(MODELS_DIR, ONNX_NSFW_MODEL_FILE)
        self.threshold = float(threshold)

    def _ensure_session(self) -> Optional[Any]:
        if self._session is not None:
            return self._session
        if not os.path.isfile(self._model_path):
            return None
        from modules.processors.frame._onnx_enhancer import create_onnx_session

        self._session = create_onnx_session(self._model_path)
        return self._session

    def _input_layout_and_size(self, session: Any) -> tuple[str, int]:
        shape = session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[1], int) and shape[1] == 3:
            size = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 224
            return "NCHW", size
        size = int(shape[1]) if len(shape) == 4 and isinstance(shape[1], int) and shape[1] > 0 else 224
        return "NHWC", size

    def predict_probability(self, target_frame: Frame) -> float:
        session = self._ensure_session()
        if session is None:
            raise FileNotFoundError(f"ONNX NSFW model not found: {self._model_path}")
        layout, size = self._input_layout_and_size(session)
        blob = preprocess_nsfw_frame(target_frame, layout=layout, size=size)
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: blob})[0]
        return _nsfw_prob_from_output(output)

    def predict_frame(self, target_frame: Frame) -> bool:
        return self.predict_probability(target_frame) > self.threshold

    def predict_image(self, target_path: str) -> bool:
        from modules import imread_unicode

        frame = imread_unicode(target_path)
        if frame is None:
            return False
        return self.predict_frame(frame)

    def predict_video(self, target_path: str, frame_interval: int = 100) -> bool:
        cap = cv2.VideoCapture(target_path)
        try:
            index = 0
            step = max(1, int(frame_interval))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % step == 0 and self.predict_frame(frame):
                    return True
                index += 1
            return False
        finally:
            cap.release()


def _get_onnx_classifier() -> Optional[OnnxNsfwClassifier]:
    global _onnx_classifier
    with _lock:
        if _onnx_classifier is not None:
            return _onnx_classifier
        path = os.path.join(MODELS_DIR, ONNX_NSFW_MODEL_FILE)
        if os.path.isfile(path):
            _onnx_classifier = OnnxNsfwClassifier(model_path=path)
            return _onnx_classifier
    return None


def _import_legacy_opennsfw2() -> Optional[Any]:
    if importlib.util.find_spec("opennsfw2") is None:
        return None
    if "KERAS_BACKEND" not in os.environ:
        for backend in ("torch", "tensorflow", "jax"):
            if importlib.util.find_spec(backend) is not None:
                os.environ["KERAS_BACKEND"] = backend
                break
    import opennsfw2

    return opennsfw2


def _warn_missing_backend() -> None:
    global _warned_unavailable
    if not _warned_unavailable:
        logger.warning(
            "NSFW filter requested, but neither %s nor optional opennsfw2 is available.",
            os.path.join(MODELS_DIR, ONNX_NSFW_MODEL_FILE),
        )
        _warned_unavailable = True


def predict_frame(target_frame: Frame) -> bool:
    """Return True when ``target_frame`` exceeds the NSFW threshold."""
    frame = target_frame
    if getattr(modules.globals, "color_correction", False):
        frame = gpu_cvt_color(frame, cv2.COLOR_BGR2RGB)

    onnx_clf = _get_onnx_classifier()
    if onnx_clf is not None:
        return onnx_clf.predict_frame(frame)

    opennsfw2 = _import_legacy_opennsfw2()
    if opennsfw2 is None:
        _warn_missing_backend()
        return False

    from PIL import Image

    image = Image.fromarray(frame)
    preprocessed = opennsfw2.preprocess_image(image, opennsfw2.Preprocessing.YAHOO)
    global _legacy_model
    if _legacy_model is None:
        _legacy_model = opennsfw2.make_open_nsfw_model()
    _, probability = _legacy_model.predict(np.expand_dims(preprocessed, axis=0))[0]
    return bool(probability > MAX_PROBABILITY)


def predict_image(target_path: str) -> bool:
    """Return True when the image at ``target_path`` exceeds the NSFW threshold."""
    onnx_clf = _get_onnx_classifier()
    if onnx_clf is not None:
        return onnx_clf.predict_image(target_path)

    opennsfw2 = _import_legacy_opennsfw2()
    if opennsfw2 is None:
        _warn_missing_backend()
        return False
    return bool(opennsfw2.predict_image(target_path) > MAX_PROBABILITY)


def predict_video(target_path: str) -> bool:
    """Return True when any sampled frame in ``target_path`` exceeds the threshold."""
    onnx_clf = _get_onnx_classifier()
    if onnx_clf is not None:
        return onnx_clf.predict_video(target_path, frame_interval=100)

    opennsfw2 = _import_legacy_opennsfw2()
    if opennsfw2 is None:
        _warn_missing_backend()
        return False
    _, probabilities = opennsfw2.predict_video_frames(video_path=target_path, frame_interval=100)
    return any(float(p) > MAX_PROBABILITY for p in probabilities)
