"""Typed, thread-safe application configuration backed by ``modules.globals``.

``ConfigStore`` reads and writes ``modules.globals.__dict__`` under a re-entrant
lock so legacy callers and tests (including ``unittest.mock.patch.dict(vars(settings))``)
always share the exact same single source of truth.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DET_SIZE: int = 640
VALID_DET_SIZES: Tuple[int, ...] = (160, 320, 640)
DEFAULT_CAPTURE_RESOLUTION: Tuple[int, int] = (640, 480)
DEFAULT_FP_UI: Dict[str, bool] = {
    "face_enhancer": False,
    "face_enhancer_gpen256": False,
    "face_enhancer_gpen512": False,
    "face_enhancer_codeformer": False,
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clamp_range(value: Any, low: float, high: float, fallback: float) -> float:
    if not _is_number(value):
        return fallback
    return max(low, min(high, float(value)))


def _clamp_unit(value: Any, fallback: float) -> float:
    return _clamp_range(value, 0.0, 1.0, fallback)


def _validate_resolution(value: Any) -> Tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            w, h = int(value[0]), int(value[1])
            if w > 0 and h > 0:
                return (w, h)
        except (TypeError, ValueError):
            pass
    return DEFAULT_CAPTURE_RESOLUTION


@dataclass
class AppConfig:
    """Typed snapshot of Deep-Live-Cam runtime configuration."""

    # Paths
    source_path: Optional[str] = None
    target_path: Optional[str] = None
    output_path: Optional[str] = None

    # Processing options
    frame_processors: List[str] = field(default_factory=list)
    keep_fps: bool = True
    keep_audio: bool = True
    keep_frames: bool = False
    many_faces: bool = False
    map_faces: bool = False
    poisson_blend: bool = False
    color_correction: bool = False
    nsfw_filter: bool = False

    # Video output options
    video_encoder: Optional[str] = None
    video_quality: Optional[int] = None

    # Live mode options
    live_mirror: bool = False
    live_resizable: bool = True
    webcam_preview_running: bool = False
    show_fps: bool = False
    live_async_swap: bool = False
    capture_resolution: Tuple[int, int] = DEFAULT_CAPTURE_RESOLUTION
    det_size: int = DEFAULT_DET_SIZE
    virtual_camera: bool = False
    virtual_camera_backend: Optional[str] = None
    virtual_camera_device: Optional[str] = None
    show_telemetry_hud: bool = False

    # Color grading & lighting match
    color_brightness: float = 0.0
    color_contrast: float = 1.0
    color_gamma: float = 1.0
    color_saturation: float = 1.0
    color_temperature: float = 0.0
    color_match_strength: float = 0.0

    # System configuration
    max_memory: Optional[int] = None
    execution_providers: List[str] = field(default_factory=list)
    execution_threads: Optional[int] = None
    tensorrt_enabled: bool = False
    headless: Optional[bool] = None
    log_level: str = "error"
    lang: str = "en"

    # Face processor UI toggles & swapper/masking options
    fp_ui: Dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_FP_UI))
    face_swapper_enabled: bool = True
    swapper_model: str = "auto"
    opacity: float = 1.0
    sharpness: float = 0.0
    forehead_height: float = 1.0
    occlusion_mask: bool = False
    occlusion_mask_blur: int = 11
    enhancer_blend: float = 1.0
    codeformer_fidelity: float = 0.5
    mouth_mask: bool = False
    show_mouth_mask_box: bool = False
    mask_feather_ratio: int = 12
    mask_down_size: float = 0.1
    mask_size: float = 1.0
    mouth_mask_size: float = 0.0
    mask_blur_kernel: int = 15
    enable_interpolation: bool = True
    interpolation_weight: float = 0.0

    def validate(self) -> AppConfig:
        """Clamp and normalize numeric/enum configuration fields in place."""
        self.opacity = _clamp_unit(self.opacity, 1.0)
        self.forehead_height = _clamp_unit(self.forehead_height, 1.0)
        self.enhancer_blend = _clamp_unit(self.enhancer_blend, 1.0)
        self.codeformer_fidelity = _clamp_unit(self.codeformer_fidelity, 0.5)
        self.occlusion_mask_blur = max(1, int(self.occlusion_mask_blur))
        self.color_brightness = _clamp_range(self.color_brightness, -1.0, 1.0, 0.0)
        self.color_contrast = _clamp_range(self.color_contrast, 0.5, 2.0, 1.0)
        self.color_gamma = _clamp_range(self.color_gamma, 0.4, 2.5, 1.0)
        self.color_saturation = _clamp_range(self.color_saturation, 0.0, 2.0, 1.0)
        self.color_temperature = _clamp_range(self.color_temperature, -1.0, 1.0, 0.0)
        self.color_match_strength = _clamp_unit(self.color_match_strength, 0.0)
        if self.det_size not in VALID_DET_SIZES:
            self.det_size = DEFAULT_DET_SIZE
        self.capture_resolution = _validate_resolution(self.capture_resolution)
        return self

    def to_persisted_dict(self) -> Dict[str, Any]:
        """Serialize user-facing switches to the ``switch_states.json`` schema."""
        return {
            "keep_fps": self.keep_fps,
            "keep_audio": self.keep_audio,
            "keep_frames": self.keep_frames,
            "many_faces": self.many_faces,
            "map_faces": self.map_faces,
            "poisson_blend": self.poisson_blend,
            "color_correction": self.color_correction,
            "nsfw_filter": self.nsfw_filter,
            "live_mirror": self.live_mirror,
            "live_resizable": self.live_resizable,
            "fp_ui": dict(self.fp_ui),
            "show_fps": self.show_fps,
            "live_async_swap": self.live_async_swap,
            "mouth_mask": self.mouth_mask,
            "show_mouth_mask_box": self.show_mouth_mask_box,
            "mouth_mask_size": self.mouth_mask_size,
            "forehead_height": self.forehead_height,
            "capture_resolution": list(self.capture_resolution),
            "det_size": self.det_size,
            "virtual_camera": self.virtual_camera,
            "show_telemetry_hud": self.show_telemetry_hud,
            "color_brightness": self.color_brightness,
            "color_contrast": self.color_contrast,
            "color_gamma": self.color_gamma,
            "color_saturation": self.color_saturation,
            "color_temperature": self.color_temperature,
            "color_match_strength": self.color_match_strength,
            "swapper_model": self.swapper_model,
            "occlusion_mask": self.occlusion_mask,
            "occlusion_mask_blur": self.occlusion_mask_blur,
            "enhancer_blend": self.enhancer_blend,
            "codeformer_fidelity": self.codeformer_fidelity,
            "tensorrt_enabled": self.tensorrt_enabled,
        }

    def apply_persisted_dict(self, state: Dict[str, Any]) -> None:
        """Apply validated persisted switch state matching legacy launch semantics."""
        self.keep_fps = bool(state.get("keep_fps", True))
        self.keep_audio = bool(state.get("keep_audio", True))
        self.keep_frames = bool(state.get("keep_frames", False))
        self.many_faces = bool(state.get("many_faces", False))
        self.map_faces = bool(state.get("map_faces", False))
        self.poisson_blend = bool(state.get("poisson_blend", False))
        self.color_correction = bool(state.get("color_correction", False))
        self.nsfw_filter = bool(state.get("nsfw_filter", False))
        self.live_mirror = bool(state.get("live_mirror", False))
        # Preserve legacy default when absent in saved state JSON.
        self.live_resizable = bool(state.get("live_resizable", False))
        raw_fp_ui = state.get("fp_ui", {"face_enhancer": False})
        if isinstance(raw_fp_ui, dict):
            self.fp_ui = {str(k): bool(v) for k, v in raw_fp_ui.items()}
        self.show_fps = bool(state.get("show_fps", False))
        self.live_async_swap = bool(state.get("live_async_swap", False))

        # Mouth mask always starts disabled on launch regardless of saved value.
        self.mouth_mask_size = 0.0
        self.mouth_mask = False
        self.show_mouth_mask_box = False

        height = state.get("forehead_height", 1.0)
        self.forehead_height = (
            float(height) if _is_number(height) and 0 <= float(height) <= 1 else 1.0
        )

        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    self.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass

        det = state.get("det_size")
        if det in VALID_DET_SIZES and not isinstance(det, bool):
            self.det_size = int(det)

        self.virtual_camera = bool(state.get("virtual_camera", False))
        self.show_telemetry_hud = bool(state.get("show_telemetry_hud", False))
        self.color_brightness = _clamp_range(state.get("color_brightness", 0.0), -1.0, 1.0, 0.0)
        self.color_contrast = _clamp_range(state.get("color_contrast", 1.0), 0.5, 2.0, 1.0)
        self.color_gamma = _clamp_range(state.get("color_gamma", 1.0), 0.4, 2.5, 1.0)
        self.color_saturation = _clamp_range(state.get("color_saturation", 1.0), 0.0, 2.0, 1.0)
        self.color_temperature = _clamp_range(state.get("color_temperature", 0.0), -1.0, 1.0, 0.0)
        self.color_match_strength = _clamp_unit(state.get("color_match_strength", 0.0), 0.0)
        self.swapper_model = str(state.get("swapper_model", "auto") or "auto")
        self.occlusion_mask = bool(state.get("occlusion_mask", False))
        blur = state.get("occlusion_mask_blur", 11)
        self.occlusion_mask_blur = int(blur) if _is_number(blur) and int(blur) >= 1 else 11
        self.enhancer_blend = _clamp_unit(state.get("enhancer_blend", 1.0), 1.0)
        self.codeformer_fidelity = _clamp_unit(state.get("codeformer_fidelity", 0.5), 0.5)
        self.tensorrt_enabled = bool(state.get("tensorrt_enabled", False))


_CONFIG_FIELD_NAMES: Tuple[str, ...] = tuple(f.name for f in fields(AppConfig))
_CONFIG_FIELD_SET = frozenset(_CONFIG_FIELD_NAMES)


class ConfigStore:
    """Thread-safe view over ``modules.globals.__dict__``."""

    def __init__(self, target_module: Any) -> None:
        self._module = target_module
        self._lock = threading.RLock()

    def snapshot(self) -> AppConfig:
        """Return a validated, detached ``AppConfig`` snapshot."""
        with self._lock:
            defaults = AppConfig()
            kwargs: Dict[str, Any] = {}
            backing: Dict[str, Any] = vars(self._module)
            for name in _CONFIG_FIELD_NAMES:
                raw = backing.get(name, getattr(defaults, name))
                kwargs[name] = copy.deepcopy(raw)
        return AppConfig(**kwargs).validate()

    def apply(self, config: AppConfig) -> None:
        """Write every field of ``config`` back into ``modules.globals``."""
        with self._lock:
            backing: Dict[str, Any] = vars(self._module)
            for name in _CONFIG_FIELD_NAMES:
                backing[name] = copy.deepcopy(getattr(config, name))

    def update(self, **kwargs: Any) -> None:
        """Atomically update one or more config attributes."""
        unknown = set(kwargs) - _CONFIG_FIELD_SET
        if unknown:
            raise KeyError(f"Unknown configuration fields: {sorted(unknown)}")
        with self._lock:
            backing: Dict[str, Any] = vars(self._module)
            for key, value in kwargs.items():
                backing[key] = value

    def to_persisted_dict(self) -> Dict[str, Any]:
        return self.snapshot().to_persisted_dict()

    def apply_persisted_dict(self, state: Dict[str, Any]) -> None:
        with self._lock:
            cfg = self.snapshot()
            cfg.apply_persisted_dict(state)
            self.apply(cfg)

    def reset(self) -> None:
        """Restore all typed config fields to their defaults."""
        self.apply(AppConfig())


_STORE_LOCK = threading.Lock()
_STORE: Optional[ConfigStore] = None


def get_config_store() -> ConfigStore:
    """Return the singleton ``ConfigStore`` bound to ``modules.globals``."""
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                import modules.globals

                _STORE = ConfigStore(modules.globals)
    return _STORE


def get_config() -> AppConfig:
    """Return a validated snapshot of the current global configuration."""
    return get_config_store().snapshot()
