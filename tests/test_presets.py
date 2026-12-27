"""Unit tests for built-in and custom performance/quality presets."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import modules.globals as settings
from modules.config import get_config_store
from modules.presets import (
    apply_preset,
    detect_matching_preset,
    get_preset,
    list_presets,
    load_custom_preset,
    save_custom_preset,
)


class PresetTests(unittest.TestCase):
    def test_builtin_presets_present(self) -> None:
        keys = [p.key for p in list_presets()]
        self.assertEqual(keys, ["low_latency", "balanced", "quality", "cinema_offline"])
        with self.assertRaises(KeyError):
            get_preset("does_not_exist")

    def test_apply_and_detect_presets(self) -> None:
        store = get_config_store()
        with patch.dict(vars(settings)):
            preset = apply_preset("low_latency", store=store)
            self.assertEqual(preset.key, "low_latency")
            self.assertEqual(settings.det_size, 320)
            self.assertTrue(settings.live_async_swap)
            self.assertEqual(detect_matching_preset(), "low_latency")

            apply_preset("quality", store=store)
            self.assertEqual(settings.capture_resolution, (1280, 720))
            self.assertTrue(settings.poisson_blend)
            self.assertTrue(settings.fp_ui["face_enhancer_gpen512"])
            self.assertIn("face_enhancer_gpen512", settings.frame_processors)
            self.assertNotIn("face_enhancer_gpen256", settings.frame_processors)
            self.assertEqual(detect_matching_preset(), "quality")

    def test_save_and_load_custom_preset_round_trip(self) -> None:
        with patch.dict(vars(settings)):
            settings.capture_resolution = (1280, 720)
            settings.det_size = 320
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "custom.json")
                save_custom_preset(path, "My Stream")
                loaded = load_custom_preset(path)
        self.assertEqual(loaded.key, "my_stream")
        self.assertEqual(loaded.settings["capture_resolution"], (1280, 720))
        self.assertEqual(loaded.settings["det_size"], 320)


if __name__ == "__main__":
    unittest.main()
