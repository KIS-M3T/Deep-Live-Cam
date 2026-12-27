"""Real-time live pipeline telemetry collector and HUD renderer."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Optional

import cv2
import numpy as np
import psutil

from modules.platform_info import SUPPORTS_FP16_TENSOR_CORES, accelerator_label


@dataclass
class TelemetrySnapshot:
    """Point-in-time live pipeline performance metrics."""

    fps: float
    detect_ms: float
    swap_ms: float
    enhance_ms: float
    total_ms: float
    frame_width: int
    frame_height: int
    accelerator: str
    precision: str
    virtual_cam_active: bool
    ram_mb: float
    vram_mb: Optional[float]


def _query_memory_mb() -> tuple[float, Optional[float]]:
    ram_mb = 0.0
    try:
        ram_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        pass

    vram_mb: Optional[float] = None
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = float(torch.cuda.memory_allocated(0)) / (1024.0 * 1024.0)
    except Exception:
        pass
    return ram_mb, vram_mb


class PipelineTelemetry:
    """Tracks rolling stage timings, FPS, and cached RAM/VRAM usage."""

    def __init__(self, window: int = 30, mem_refresh_s: float = 1.0) -> None:
        self._window = max(1, int(window))
        self._mem_refresh_s = max(0.1, float(mem_refresh_s))
        self._detect_ms: Deque[float] = deque(maxlen=self._window)
        self._swap_ms: Deque[float] = deque(maxlen=self._window)
        self._enhance_ms: Deque[float] = deque(maxlen=self._window)
        self._total_ms: Deque[float] = deque(maxlen=self._window)
        self._timestamps: Deque[float] = deque(maxlen=self._window)
        self._last_mem_time = 0.0
        self._cached_ram_mb = 0.0
        self._cached_vram_mb: Optional[float] = None
        self._last_width = 0
        self._last_height = 0
        self._last_vcam = False
        self._accelerator = accelerator_label()
        self._precision = "FP16" if SUPPORTS_FP16_TENSOR_CORES else "FP32"

    def reset(self) -> None:
        self._detect_ms.clear()
        self._swap_ms.clear()
        self._enhance_ms.clear()
        self._total_ms.clear()
        self._timestamps.clear()

    def record_frame(
        self,
        *,
        detect_ms: float = 0.0,
        swap_ms: float = 0.0,
        enhance_ms: float = 0.0,
        total_ms: float = 0.0,
        width: int = 0,
        height: int = 0,
        virtual_cam_active: bool = False,
    ) -> TelemetrySnapshot:
        now = time.monotonic()
        self._timestamps.append(now)
        self._detect_ms.append(float(detect_ms))
        self._swap_ms.append(float(swap_ms))
        self._enhance_ms.append(float(enhance_ms))
        self._total_ms.append(float(total_ms))
        self._last_width = int(width)
        self._last_height = int(height)
        self._last_vcam = bool(virtual_cam_active)
        return self.snapshot()

    def _refresh_memory(self) -> None:
        now = time.monotonic()
        if now - self._last_mem_time >= self._mem_refresh_s:
            self._cached_ram_mb, self._cached_vram_mb = _query_memory_mb()
            self._last_mem_time = now

    @staticmethod
    def _mean(values: Deque[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def snapshot(self) -> TelemetrySnapshot:
        self._refresh_memory()
        if len(self._timestamps) >= 2:
            span = self._timestamps[-1] - self._timestamps[0]
            fps = (len(self._timestamps) - 1) / span if span > 1e-6 else 0.0
        else:
            fps = 0.0
        return TelemetrySnapshot(
            fps=fps,
            detect_ms=self._mean(self._detect_ms),
            swap_ms=self._mean(self._swap_ms),
            enhance_ms=self._mean(self._enhance_ms),
            total_ms=self._mean(self._total_ms),
            frame_width=self._last_width,
            frame_height=self._last_height,
            accelerator=self._accelerator,
            precision=self._precision,
            virtual_cam_active=self._last_vcam,
            ram_mb=self._cached_ram_mb,
            vram_mb=self._cached_vram_mb,
        )


def draw_telemetry_hud(
    frame: np.ndarray[Any, Any], snapshot: TelemetrySnapshot
) -> np.ndarray[Any, Any]:
    """Draw a compact semi-transparent telemetry panel on the top-left corner."""
    if frame is None or frame.ndim != 3:
        return frame
    h, w = frame.shape[:2]
    if h < 70 or w < 220:
        return frame

    lines = [
        f"FPS: {snapshot.fps:.1f} | {snapshot.total_ms:.1f}ms | "
        f"{snapshot.frame_width}x{snapshot.frame_height}",
        f"Det {snapshot.detect_ms:.1f} | Swap {snapshot.swap_ms:.1f} | "
        f"Enh {snapshot.enhance_ms:.1f} ms",
    ]
    mem = f"RAM {snapshot.ram_mb:.0f}MB"
    if snapshot.vram_mb is not None:
        mem += f" | VRAM {snapshot.vram_mb:.0f}MB"
    vcam = " | VCAM ON" if snapshot.virtual_cam_active else ""
    lines.append(f"{snapshot.accelerator} ({snapshot.precision}) | {mem}{vcam}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    pad = 8
    line_h = 18
    panel_w = min(w - 16, max(cv2.getTextSize(line, font, scale, thickness)[0][0] for line in lines) + pad * 2)
    panel_h = min(h - 16, len(lines) * line_h + pad * 2 - 4)

    x1, y1 = 8, 8
    x2, y2 = x1 + panel_w, y1 + panel_h
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, (18, 18, 28), dtype=np.uint8)
    cv2.addWeighted(overlay, 0.72, roi, 0.28, 0.0, dst=roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (122, 159, 255), 1)

    for idx, line in enumerate(lines):
        color = (120, 240, 140) if idx == 0 else (230, 232, 242)
        y = y1 + pad + 11 + idx * line_h
        cv2.putText(frame, line, (x1 + pad, y), font, scale, color, thickness, cv2.LINE_AA)
    return frame
