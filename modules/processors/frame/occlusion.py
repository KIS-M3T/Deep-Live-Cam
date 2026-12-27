"""ONNX occlusion and face-parsing masker (XSeg / Occluder / BiSeNet)."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from modules.logging_config import get_logger
from modules.paths import MODELS_DIR

logger = get_logger("occlusion")

# CelebAMask-HQ 19-class indices for BiSeNet face parsing models.
CELEBA_CORE_FACE_CLASSES = frozenset({1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13})
CELEBA_GLASSES_CLASS = 6
CELEBA_HAIR_CLASS = 17

DEFAULT_OCCLUSION_MODELS: Tuple[str, ...] = (
    "xseg.onnx",
    "occluder.onnx",
    "xseg_1.onnx",
    "face_parsing_resnet18.onnx",
    "face_parser.onnx",
    "bisenet_resnet_34.onnx",
)


@dataclass
class OcclusionMaskConfig:
    """Parameters governing occlusion mask inference and feathering."""

    model_type: str = "auto"  # "auto" | "occluder" | "bisenet"
    blur_radius: int = 11
    erode_px: int = 2
    include_glasses: bool = False
    include_hair: bool = False


def _sigmoid(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _infer_input_spec(session: Any) -> Tuple[Tuple[int, int], bool]:
    """Infer ``((height, width), is_nchw)`` from an ONNX session's input shape."""
    shape = session.get_inputs()[0].shape
    if len(shape) == 4:
        c_first = isinstance(shape[1], int) and shape[1] == 3
        if c_first:
            h = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 256
            w = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else 256
            return (h, w), True
        h = int(shape[1]) if isinstance(shape[1], int) and shape[1] > 0 else 256
        w = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 256
        return (h, w), False
    return (256, 256), True


class OnnxOcclusionMasker:
    """Produces [0, 1] float32 foreground-preserving face masks via ONNX."""

    def __init__(
        self,
        session: Optional[Any] = None,
        models_dir: str = MODELS_DIR,
    ) -> None:
        self._session = session
        self._models_dir = models_dir
        self._lock = threading.Lock()
        self._missing_logged = False

    def _find_model_path(self) -> Optional[str]:
        for filename in DEFAULT_OCCLUSION_MODELS:
            candidate = os.path.join(self._models_dir, filename)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _ensure_session(self) -> Optional[Any]:
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            model_path = self._find_model_path()
            if model_path is None:
                if not self._missing_logged:
                    logger.info(
                        "No occlusion/parsing ONNX model found in %s; skipping occlusion mask.",
                        self._models_dir,
                    )
                    self._missing_logged = True
                return None
            try:
                from modules.processors.frame._onnx_enhancer import create_onnx_session

                self._session = create_onnx_session(model_path)
            except Exception as exc:
                logger.warning("Failed to load occlusion model %s: %s", model_path, exc)
                self._session = None
            return self._session

    def _decode_output(
        self, output: np.ndarray[Any, Any], cfg: OcclusionMaskConfig
    ) -> np.ndarray[Any, Any]:
        # Multi-class BiSeNet segmentation: [1, C, H, W] with C >= 10
        if (
            cfg.model_type == "bisenet"
            or (cfg.model_type == "auto" and output.ndim == 4 and output.shape[1] >= 10)
        ):
            class_map = np.argmax(output[0], axis=0)
            allowed = set(CELEBA_CORE_FACE_CLASSES)
            if cfg.include_glasses:
                allowed.add(CELEBA_GLASSES_CLASS)
            if cfg.include_hair:
                allowed.add(CELEBA_HAIR_CLASS)
            return np.isin(class_map, list(allowed)).astype(np.float32)

        # Binary / soft occluder mask: [1, 1, H, W], [1, H, W, 1], or [1, H, W]
        if output.ndim == 4:
            raw = output[0, 0] if output.shape[1] == 1 else output[0, :, :, 0]
        elif output.ndim == 3:
            raw = output[0]
        else:
            raw = output
        raw_f = raw.astype(np.float32)
        if float(raw_f.min()) < 0.0 or float(raw_f.max()) > 1.0:
            raw_f = _sigmoid(raw_f)
        return np.clip(raw_f, 0.0, 1.0)

    def predict_mask(
        self,
        aligned_crop: np.ndarray[Any, Any],
        *,
        config: Optional[OcclusionMaskConfig] = None,
    ) -> Optional[np.ndarray[Any, Any]]:
        """Return a float32 mask in [0, 1] aligned to ``aligned_crop`` or ``None``."""
        session = self._ensure_session()
        if session is None or aligned_crop is None or aligned_crop.size == 0:
            return None

        cfg = OcclusionMaskConfig() if config is None else config
        (in_h, in_w), is_nchw = _infer_input_spec(session)
        resized = cv2.resize(aligned_crop, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...] if is_nchw else rgb[np.newaxis, ...]
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: blob})[0]
        mask = self._decode_output(output, cfg)

        target_h, target_w = aligned_crop.shape[:2]
        if mask.shape[:2] != (target_h, target_w):
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        if cfg.erode_px > 0:
            k_e = 2 * int(cfg.erode_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_e, k_e))
            mask = cv2.erode(mask, kernel)

        if cfg.blur_radius > 0:
            k_b = max(1, int(cfg.blur_radius) // 2 * 2 + 1)
            mask = cv2.GaussianBlur(mask, (k_b, k_b), 0)

        return np.clip(mask.astype(np.float32), 0.0, 1.0)


def combine_alpha_with_occlusion(
    alpha_uint8: np.ndarray[Any, Any],
    occlusion_mask: Optional[np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Multiply a uint8 swap alpha template by a float32 [0, 1] occlusion mask."""
    if occlusion_mask is None:
        return alpha_uint8
    h, w = alpha_uint8.shape[:2]
    occ: np.ndarray[Any, Any] = occlusion_mask.astype(np.float32)
    if occ.shape[:2] != (h, w):
        occ = cv2.resize(occ, (w, h), interpolation=cv2.INTER_LINEAR)
    combined = alpha_uint8.astype(np.float32) * np.clip(occ, 0.0, 1.0)
    return np.clip(np.rint(combined), 0, 255).astype(np.uint8)


_MASKER_LOCK = threading.Lock()
_MASKER: Optional[OnnxOcclusionMasker] = None


def get_occlusion_masker() -> OnnxOcclusionMasker:
    """Return the singleton ``OnnxOcclusionMasker``."""
    global _MASKER
    if _MASKER is None:
        with _MASKER_LOCK:
            if _MASKER is None:
                _MASKER = OnnxOcclusionMasker()
    return _MASKER
