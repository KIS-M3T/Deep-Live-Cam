# --- START OF FILE globals.py ---
"""Backwards-compatible runtime state module.

New code should prefer ``modules.config.get_config()`` / ``get_config_store()``,
which wrap this module's namespace under a re-entrant lock so legacy callers
and ``unittest.mock.patch.dict(vars(modules.globals))`` stay synchronized.
"""

import os
import threading
from typing import Any, Dict, List

from modules.config import (
    DEFAULT_CAPTURE_RESOLUTION,
    DEFAULT_DET_SIZE,
    DEFAULT_FP_UI,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, "workflow")

# Canonical media extensions, defined once so the file dialogs and
# has_image_extension never drift. GIF is intentionally excluded: OpenCV's
# cv2.imread/imwrite (the only image I/O this app uses) cannot decode or
# encode GIF on 4.10 or 4.11, so offering it would silently fail. WEBP works
# via the libwebp bundled with opencv-python.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mkv")

# Face Mapping Data
source_target_map: List[Dict[str, Any]] = []  # Stores detailed map for image/video processing
simple_map: Dict[str, Any] = {}  # Stores simplified map (embeddings/faces) for live/simple mode

# Paths
source_path: str | None = None
target_path: str | None = None
output_path: str | None = None

# Processing Options
frame_processors: List[str] = []
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
many_faces: bool = False  # Process all detected faces with default source
map_faces: bool = False  # Use source_target_map or simple_map for specific swaps
poisson_blend: bool = False  # Enable Poisson Blending for smoother face swaps
color_correction: bool = False  # Enable color correction (implementation specific)
nsfw_filter: bool = False

# Video Output Options
video_encoder: str | None = None
video_quality: int | None = None  # Typically a CRF value or bitrate

# Live Mode Options
live_mirror: bool = False
live_resizable: bool = True
camera_input_combobox: Any | None = None  # Placeholder for UI element if needed
webcam_preview_running: bool = False
show_fps: bool = False
live_async_swap: bool = False  # Run the swap model off the live loop (see AsyncLiveSwapper)
virtual_camera: bool = False
virtual_camera_backend: str | None = None
virtual_camera_device: str | None = None
show_telemetry_hud: bool = False

# Real-time color grading & lighting match
color_brightness: float = 0.0
color_contrast: float = 1.0
color_gamma: float = 1.0
color_saturation: float = 1.0
color_temperature: float = 0.0
color_match_strength: float = 0.0

# System Configuration
max_memory: int | None = None  # Memory limit in GB
execution_providers: List[str] = []  # e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider']
execution_threads: int | None = None  # Number of threads for CPU execution
tensorrt_enabled: bool = False  # Enable TensorRT EP with persistent cache when available
headless: bool | None = None  # Run without UI?
log_level: str = "error"  # Logging level (e.g., 'debug', 'info', 'warning', 'error')
lang: str = "en"

# Face Processor UI Toggles
fp_ui: Dict[str, bool] = dict(DEFAULT_FP_UI)

# Face Swapper Specific Options
face_swapper_enabled: bool = True  # General toggle for the swapper processor
swapper_model: str = "auto"  # Registry key: auto | inswapper_128 | inswapper_128_fp16 | hyperswap_256 | simswap_512
opacity: float = 1.0  # Blend factor for the swapped face (0.0-1.0)
sharpness: float = 0.0  # Sharpness enhancement for swapped face (0.0-1.0+)
forehead_height: float = 1.0  # Fraction of forehead to swap (1 = adjustment off)
occlusion_mask: bool = False  # Preserve foreground occlusions (hands, glasses, hair) via ONNX parser
occlusion_mask_blur: int = 11
enhancer_blend: float = 1.0  # Blend strength for face enhancers (0.0-1.0)
codeformer_fidelity: float = 0.5  # CodeFormer fidelity weight w (0=restore, 1=faithful)

# Mouth Mask Options
mouth_mask: bool = False  # Enable mouth area masking/pasting
show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)
mask_feather_ratio: int = 12  # Denominator for feathering calculation (higher = smaller feather)
mask_down_size: float = 0.1  # Expansion factor for lower lip mask (relative)
mask_size: float = 1.0  # Expansion factor for upper lip mask (relative)
mouth_mask_size: float = 0.0  # Mouth mask size (0-100; 0=off, 100=mouth to chin)
mask_blur_kernel: int = 15

# --- START: Added for Frame Interpolation ---
enable_interpolation: bool = True  # Toggle temporal smoothing
interpolation_weight: float = 0  # Blend weight for current frame (0.0-1.0). Lower=smoother.
# --- END: Added for Frame Interpolation ---

# Face detection resolution (160, 320, or 640).
det_size: int = DEFAULT_DET_SIZE

# Webcam capture resolution requested via cv2.CAP_PROP_FRAME_WIDTH/HEIGHT.
capture_resolution: tuple = DEFAULT_CAPTURE_RESOLUTION

# --- END OF FILE globals.py ---

dml_lock = threading.Lock()
