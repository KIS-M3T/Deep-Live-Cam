"""Named performance and quality presets for live and offline workflows."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from modules.config import AppConfig, ConfigStore, get_config_store


@dataclass(frozen=True)
class Preset:
    """Reusable bundle of configuration settings."""

    key: str
    label: str
    description: str
    settings: Dict[str, Any]


BUILTIN_PRESETS: Dict[str, Preset] = {
    "low_latency": Preset(
        key="low_latency",
        label="Low Latency 60fps",
        description="Fastest live response: 480p, 320px detector, async swap, no enhancer.",
        settings={
            "capture_resolution": (640, 480),
            "det_size": 320,
            "live_async_swap": True,
            "poisson_blend": False,
            "fp_ui": {
                "face_enhancer": False,
                "face_enhancer_gpen256": False,
                "face_enhancer_gpen512": False,
            },
            "sharpness": 0.0,
            "enable_interpolation": False,
            "show_fps": True,
        },
    ),
    "balanced": Preset(
        key="balanced",
        label="Balanced Stream",
        description="Balanced streaming profile: qHD, GPEN-256 enhancement, light sharpening.",
        settings={
            "capture_resolution": (960, 540),
            "det_size": 640,
            "live_async_swap": False,
            "poisson_blend": False,
            "fp_ui": {
                "face_enhancer": False,
                "face_enhancer_gpen256": True,
                "face_enhancer_gpen512": False,
            },
            "sharpness": 0.2,
            "enable_interpolation": True,
        },
    ),
    "quality": Preset(
        key="quality",
        label="High Quality Live",
        description="Studio webcam quality: 720p, GPEN-512, Poisson blend.",
        settings={
            "capture_resolution": (1280, 720),
            "det_size": 640,
            "live_async_swap": False,
            "poisson_blend": True,
            "fp_ui": {
                "face_enhancer": False,
                "face_enhancer_gpen256": False,
                "face_enhancer_gpen512": True,
            },
            "sharpness": 0.3,
            "enable_interpolation": True,
        },
    ),
    "cinema_offline": Preset(
        key="cinema_offline",
        label="Cinema Offline",
        description="Offline export quality: GFPGAN, Poisson blend, high-bitrate CRF 16.",
        settings={
            "keep_fps": True,
            "keep_audio": True,
            "det_size": 640,
            "poisson_blend": True,
            "fp_ui": {
                "face_enhancer": True,
                "face_enhancer_gpen256": False,
                "face_enhancer_gpen512": False,
            },
            "sharpness": 0.2,
            "video_quality": 16,
        },
    ),
}


def list_presets() -> List[Preset]:
    """Return built-in presets in display order."""
    return list(BUILTIN_PRESETS.values())


def get_preset(key: str) -> Preset:
    """Look up a built-in preset by key."""
    if key not in BUILTIN_PRESETS:
        raise KeyError(f"Unknown preset: {key!r}")
    return BUILTIN_PRESETS[key]


def apply_preset(key: str, store: Optional[ConfigStore] = None) -> Preset:
    """Apply a built-in preset to ``store`` (defaults to global ``ConfigStore``)."""
    preset = get_preset(key)
    target_store = get_config_store() if store is None else store
    updates: Dict[str, Any] = copy.deepcopy(preset.settings)

    if "fp_ui" in updates:
        fp_ui = updates["fp_ui"]
        current = target_store.snapshot()
        processors = [p for p in current.frame_processors if p not in fp_ui]
        if not processors:
            processors = ["face_swapper"]
        for enh_name, enabled in fp_ui.items():
            if enabled and enh_name not in processors:
                processors.append(enh_name)
        updates["frame_processors"] = processors

    target_store.update(**updates)
    return preset


def detect_matching_preset(config: Optional[AppConfig] = None) -> Optional[str]:
    """Return the key of the first built-in preset matching ``config``."""
    cfg = get_config_store().snapshot() if config is None else config
    for key, preset in BUILTIN_PRESETS.items():
        if all(getattr(cfg, field) == value for field, value in preset.settings.items()):
            return key
    return None


def save_custom_preset(path: str, name: str, config: Optional[AppConfig] = None) -> None:
    """Save the current config as a reusable JSON preset file."""
    cfg = get_config_store().snapshot() if config is None else config
    payload = {
        "key": name.lower().replace(" ", "_"),
        "label": name,
        "description": f"Custom preset: {name}",
        "settings": cfg.to_persisted_dict(),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_custom_preset(path: str) -> Preset:
    """Load a custom JSON preset file from disk."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("settings"), dict):
        raise ValueError("Invalid preset file: expected JSON object with 'settings' dict")
    settings: Dict[str, Any] = dict(data["settings"])
    res = settings.get("capture_resolution")
    if isinstance(res, list) and len(res) == 2:
        settings["capture_resolution"] = (int(res[0]), int(res[1]))
    label = str(data.get("label", "Custom Preset"))
    key = str(data.get("key", label.lower().replace(" ", "_")))
    description = str(data.get("description", ""))
    return Preset(key=key, label=label, description=description, settings=settings)
