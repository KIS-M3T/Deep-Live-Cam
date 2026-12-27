"""Unit tests for the optional pyvirtualcam output wrapper."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modules.virtual_camera import VirtualCameraOutput, is_virtual_camera_available


class VirtualCameraTests(unittest.TestCase):
    def test_start_reports_missing_pyvirtualcam_cleanly(self) -> None:
        vcam = VirtualCameraOutput(640, 480, 30.0)
        with patch.dict(sys.modules, {"pyvirtualcam": None}):
            self.assertFalse(vcam.start())
        self.assertFalse(vcam.is_active)
        self.assertIn("pyvirtualcam", vcam.last_error or "")

    def test_start_send_resize_and_close_with_mock_backend(self) -> None:
        fake_cam = Mock()
        fake_cam.device = "OBS Virtual Camera"
        captured_kwargs: dict = {}

        def _make_cam(**kwargs):
            captured_kwargs.update(kwargs)
            return fake_cam

        fake_mod = types.ModuleType("pyvirtualcam")
        fake_mod.PixelFormat = types.SimpleNamespace(BGR="BGR")
        fake_mod.Camera = _make_cam

        with patch.dict(sys.modules, {"pyvirtualcam": fake_mod}):
            vcam = VirtualCameraOutput(320, 240, 60.0, backend="obs", device="OBS Virtual Camera")
            self.assertTrue(vcam.start())
            self.assertTrue(vcam.is_active)
            self.assertEqual(vcam.device_name, "OBS Virtual Camera")
            self.assertEqual(captured_kwargs["fmt"], "BGR")
            self.assertEqual(captured_kwargs["backend"], "obs")

            # Larger frame gets resized cleanly before sending
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.assertTrue(vcam.send(frame))
            sent = fake_cam.send.call_args[0][0]
            self.assertEqual(sent.shape, (240, 320, 3))
            self.assertEqual(sent.dtype, np.uint8)

            vcam.close()
            self.assertFalse(vcam.is_active)
            fake_cam.close.assert_called_once()

    def test_start_catches_runtime_error(self) -> None:
        fake_mod = types.ModuleType("pyvirtualcam")
        fake_mod.PixelFormat = types.SimpleNamespace(BGR="BGR")

        def _fail(**_kwargs):
            raise RuntimeError("no virtual camera installed")

        fake_mod.Camera = _fail
        with patch.dict(sys.modules, {"pyvirtualcam": fake_mod}):
            vcam = VirtualCameraOutput(640, 480, 30.0)
            self.assertFalse(vcam.start())
        self.assertIn("no virtual camera installed", vcam.last_error or "")

    def test_availability_check_returns_bool(self) -> None:
        self.assertIsInstance(is_virtual_camera_available(), bool)


if __name__ == "__main__":
    unittest.main()
