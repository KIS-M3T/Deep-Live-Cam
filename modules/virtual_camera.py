"""Optional native virtual camera output via ``pyvirtualcam``."""

from __future__ import annotations

import importlib.util
from typing import Any, Optional

import cv2
import numpy as np

from modules.logging_config import get_logger

logger = get_logger("virtual_camera")


def is_virtual_camera_available() -> bool:
    """Return True when the optional ``pyvirtualcam`` package is importable."""
    return importlib.util.find_spec("pyvirtualcam") is not None


class VirtualCameraOutput:
    """Manages a virtual webcam stream backed by ``pyvirtualcam.Camera``."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float = 30.0,
        *,
        backend: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.fps = max(1.0, float(fps))
        self.backend = backend
        self.device = device
        self._cam: Any = None
        self._device_name: Optional[str] = None
        self._last_error: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self._cam is not None

    @property
    def device_name(self) -> Optional[str]:
        return self._device_name

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self) -> bool:
        """Open the virtual camera device using BGR pixel format."""
        if self._cam is not None:
            return True
        self._last_error = None
        try:
            import pyvirtualcam
            from pyvirtualcam import PixelFormat

            kwargs: dict[str, Any] = {
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "fmt": PixelFormat.BGR,
            }
            if self.backend is not None:
                kwargs["backend"] = self.backend
            if self.device is not None:
                kwargs["device"] = self.device

            cam = pyvirtualcam.Camera(**kwargs)
            self._cam = cam
            self._device_name = str(getattr(cam, "device", "")) or None
            logger.info(
                "Virtual camera started: %s (%dx%d @ %.1ffps)",
                self._device_name or "default",
                self.width,
                self.height,
                self.fps,
            )
            return True
        except ImportError:
            self._last_error = (
                "pyvirtualcam is not installed. Run: pip install pyvirtualcam"
            )
        except (KeyError, RuntimeError, OSError, ValueError) as exc:
            self._last_error = f"Failed to open virtual camera: {exc}"
        logger.warning("%s", self._last_error)
        self._cam = None
        self._device_name = None
        return False

    def send(self, frame: np.ndarray[Any, Any]) -> bool:
        """Send a single BGR uint8 frame to the active virtual camera."""
        if self._cam is None or frame is None or frame.size == 0:
            return False
        try:
            out = frame
            if out.shape[:2] != (self.height, self.width):
                out = cv2.resize(out, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            if out.dtype != np.uint8:
                out = np.clip(out, 0, 255).astype(np.uint8)
            if not out.flags["C_CONTIGUOUS"]:
                out = np.ascontiguousarray(out)
            self._cam.send(out)
            return True
        except Exception as exc:
            self._last_error = f"Failed to send frame to virtual camera: {exc}"
            logger.warning("%s", self._last_error)
            return False

    def close(self) -> None:
        """Close the virtual camera idempotently."""
        cam = self._cam
        self._cam = None
        self._device_name = None
        if cam is not None:
            try:
                cam.close()
            except Exception as exc:
                logger.debug("Ignoring virtual camera close error: %s", exc)

    def __enter__(self) -> VirtualCameraOutput:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
