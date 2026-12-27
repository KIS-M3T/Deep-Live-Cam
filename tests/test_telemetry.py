"""Unit tests for PipelineTelemetry and HUD rendering."""

from __future__ import annotations

import unittest

import numpy as np

from modules.telemetry import PipelineTelemetry, draw_telemetry_hud


class TelemetryTests(unittest.TestCase):
    def test_record_frame_computes_rolling_averages(self) -> None:
        tel = PipelineTelemetry(window=5)
        tel.record_frame(detect_ms=4.0, swap_ms=10.0, enhance_ms=6.0, total_ms=20.0, width=640, height=480)
        snap = tel.record_frame(
            detect_ms=6.0,
            swap_ms=14.0,
            enhance_ms=10.0,
            total_ms=30.0,
            width=640,
            height=480,
            virtual_cam_active=True,
        )
        self.assertAlmostEqual(snap.detect_ms, 5.0)
        self.assertAlmostEqual(snap.swap_ms, 12.0)
        self.assertAlmostEqual(snap.enhance_ms, 8.0)
        self.assertAlmostEqual(snap.total_ms, 25.0)
        self.assertTrue(snap.virtual_cam_active)
        self.assertGreaterEqual(snap.ram_mb, 0.0)

        tel.reset()
        empty = tel.snapshot()
        self.assertEqual(empty.total_ms, 0.0)

    def test_draw_telemetry_hud_handles_normal_and_tiny_frames(self) -> None:
        tel = PipelineTelemetry()
        snap = tel.record_frame(detect_ms=3.2, swap_ms=8.4, enhance_ms=5.1, total_ms=16.7, width=640, height=480)

        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        rendered = draw_telemetry_hud(frame.copy(), snap)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered[:70, :260], frame[:70, :260]))

        tiny = np.zeros((16, 16, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(draw_telemetry_hud(tiny.copy(), snap), tiny))


if __name__ == "__main__":
    unittest.main()
