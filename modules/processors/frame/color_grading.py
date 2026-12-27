"""Real-time color grading and LAB lighting match utilities."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List, Optional

import cv2
import numpy as np

import modules.globals
from modules.processors.frame.swapper.masking import apply_color_transfer


@dataclass
class ColorGradingParams:
    """Per-frame color adjustment controls."""

    brightness: float = 0.0  # [-1.0, 1.0]
    contrast: float = 1.0  # [0.5, 2.0]
    gamma: float = 1.0  # [0.4, 2.5]
    saturation: float = 1.0  # [0.0, 2.0]
    temperature: float = 0.0  # [-1.0 cool, +1.0 warm]
    color_match_strength: float = 0.0  # [0.0, 1.0]

    def is_identity(self) -> bool:
        """Return True when all pixel-grading adjustments are neutral."""
        return (
            abs(self.brightness) < 1e-4
            and abs(self.contrast - 1.0) < 1e-4
            and abs(self.gamma - 1.0) < 1e-4
            and abs(self.saturation - 1.0) < 1e-4
            and abs(self.temperature) < 1e-4
        )

    @classmethod
    def from_globals(cls) -> ColorGradingParams:
        return cls(
            brightness=float(getattr(modules.globals, "color_brightness", 0.0)),
            contrast=float(getattr(modules.globals, "color_contrast", 1.0)),
            gamma=float(getattr(modules.globals, "color_gamma", 1.0)),
            saturation=float(getattr(modules.globals, "color_saturation", 1.0)),
            temperature=float(getattr(modules.globals, "color_temperature", 0.0)),
            color_match_strength=float(getattr(modules.globals, "color_match_strength", 0.0)),
        )


@lru_cache(maxsize=64)
def _gamma_lut(gamma_key: float) -> np.ndarray[Any, Any]:
    inv_gamma = 1.0 / max(0.01, gamma_key)
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.float32)
    return np.clip(table, 0, 255).astype(np.uint8)


def _grade_region(region: np.ndarray[Any, Any], params: ColorGradingParams) -> np.ndarray[Any, Any]:
    out = region
    if abs(params.contrast - 1.0) >= 1e-4 or abs(params.brightness) >= 1e-4:
        beta = params.brightness * 100.0
        out = cv2.convertScaleAbs(out, alpha=params.contrast, beta=beta)

    if abs(params.gamma - 1.0) >= 1e-4:
        out = cv2.LUT(out, _gamma_lut(round(params.gamma, 3)))

    if abs(params.temperature) >= 1e-4:
        temp = max(-1.0, min(1.0, params.temperature))
        shift = temp * 30.0
        arr = out.astype(np.float32)
        arr[:, :, 2] = arr[:, :, 2] + shift  # R channel
        arr[:, :, 0] = arr[:, :, 0] - shift  # B channel
        out = np.clip(arr, 0, 255).astype(np.uint8)

    if abs(params.saturation - 1.0) >= 1e-4:
        sat = max(0.0, min(2.0, params.saturation))
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out


def apply_color_grading(
    frame: np.ndarray[Any, Any],
    params: ColorGradingParams,
    *,
    roi_bboxes: Optional[List[Any]] = None,
) -> np.ndarray[Any, Any]:
    """Apply real-time color grading to the full frame or feathered face ROIs."""
    if frame is None or frame.size == 0 or params.is_identity():
        return frame

    if not roi_bboxes:
        return _grade_region(frame, params)

    height, width = frame.shape[:2]
    result = frame.copy()
    for bbox in roi_bboxes:
        if bbox is None or len(bbox) < 4:
            continue
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(width, int(bbox[2]))
        y2 = min(height, int(bbox[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = result[y1:y2, x1:x2]
        graded = _grade_region(roi, params)
        rh, rw = roi.shape[:2]
        mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 1.0, -1)
        k = max(3, (min(rw, rh) // 6) | 1)
        mask_3c = cv2.GaussianBlur(mask, (k, k), 0)[:, :, np.newaxis]
        blended = graded.astype(np.float32) * mask_3c + roi.astype(np.float32) * (1.0 - mask_3c)
        result[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return result


def blend_lab_color_match(
    swapped: np.ndarray[Any, Any],
    original: np.ndarray[Any, Any],
    strength: float,
) -> np.ndarray[Any, Any]:
    """Blend ``swapped`` toward LAB color-transferred lighting of ``original``."""
    alpha = max(0.0, min(1.0, float(strength)))
    if alpha <= 1e-4 or swapped is None or original is None:
        return swapped
    transferred = apply_color_transfer(swapped, original)
    return cv2.addWeighted(transferred, alpha, swapped, 1.0 - alpha, 0.0)
