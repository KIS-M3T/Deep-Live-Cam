"""Unit tests for typed AppConfig, ConfigStore, and structured logging."""

from __future__ import annotations

import logging
import unittest
from unittest.mock import patch

import modules.globals as settings
from modules.config import AppConfig, ConfigStore, DEFAULT_DET_SIZE, get_config_store
from modules.logging_config import ROOT_LOGGER_NAME, configure_logging, get_logger


class AppConfigValidationTests(unittest.TestCase):
    def test_validate_clamps_and_normalizes_values(self) -> None:
        cfg = AppConfig(
            opacity=2.5,
            forehead_height=-0.2,
            det_size=999,
            capture_resolution=(0, -10),
        ).validate()
        self.assertEqual(cfg.opacity, 1.0)
        self.assertEqual(cfg.forehead_height, 0.0)
        self.assertEqual(cfg.det_size, DEFAULT_DET_SIZE)
        self.assertEqual(cfg.capture_resolution, (640, 480))

    def test_persisted_dict_round_trip_and_launch_resets(self) -> None:
        cfg = AppConfig(
            keep_fps=False,
            many_faces=True,
            forehead_height=0.4,
            mouth_mask=True,
            mouth_mask_size=75.0,
            capture_resolution=(1280, 720),
            det_size=320,
            live_resizable=True,
            fp_ui={"face_enhancer": True, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False},
        )
        saved = cfg.to_persisted_dict()

        restored = AppConfig()
        restored.apply_persisted_dict(saved)
        self.assertFalse(restored.keep_fps)
        self.assertTrue(restored.many_faces)
        self.assertEqual(restored.forehead_height, 0.4)
        self.assertEqual(restored.capture_resolution, (1280, 720))
        self.assertEqual(restored.det_size, 320)
        self.assertTrue(restored.fp_ui["face_enhancer"])
        # Mouth mask always resets to disabled on launch.
        self.assertFalse(restored.mouth_mask)
        self.assertEqual(restored.mouth_mask_size, 0.0)
        self.assertFalse(restored.show_mouth_mask_box)

    def test_apply_persisted_dict_ignores_invalid_values(self) -> None:
        cfg = AppConfig(capture_resolution=(960, 540), det_size=320)
        cfg.apply_persisted_dict(
            {
                "forehead_height": True,  # bool must not pass as numeric
                "capture_resolution": ["bad", "val"],
                "det_size": 123,
            }
        )
        self.assertEqual(cfg.forehead_height, 1.0)
        self.assertEqual(cfg.capture_resolution, (960, 540))
        self.assertEqual(cfg.det_size, 320)
        self.assertFalse(cfg.live_resizable)  # legacy default when missing


class ConfigStoreTests(unittest.TestCase):
    def test_store_syncs_bidirectionally_with_modules_globals(self) -> None:
        store = get_config_store()
        with patch.dict(vars(settings)):
            store.update(opacity=0.35, det_size=320, lang="it")
            self.assertAlmostEqual(settings.opacity, 0.35)
            self.assertEqual(settings.det_size, 320)
            self.assertEqual(settings.lang, "it")

            snap = store.snapshot()
            self.assertAlmostEqual(snap.opacity, 0.35)
            self.assertEqual(snap.det_size, 320)
            # Snapshot is detached from backing dicts/lists.
            snap.fp_ui["face_enhancer"] = True
            self.assertNotEqual(settings.fp_ui.get("face_enhancer"), True)

    def test_store_rejects_unknown_field(self) -> None:
        store = ConfigStore(settings)
        with self.assertRaises(KeyError):
            store.update(nonexistent_flag=True)


class LoggingConfigTests(unittest.TestCase):
    def test_configure_logging_is_idempotent_and_maps_levels(self) -> None:
        logger = configure_logging("debug")
        self.assertEqual(logger.name, ROOT_LOGGER_NAME)
        self.assertEqual(logger.level, logging.DEBUG)
        handler_count = len(logger.handlers)

        configure_logging("unknown-level")
        self.assertEqual(logger.level, logging.ERROR)
        self.assertEqual(len(logger.handlers), handler_count)

        child = get_logger("swapper.test")
        self.assertEqual(child.name, f"{ROOT_LOGGER_NAME}.swapper.test")


if __name__ == "__main__":
    unittest.main()
