"""GPEN-BFR-512 face enhancer — ONNX-based face restoration at 512x512."""

import os
from typing import Any, List

from modules.processors.frame._gpen_base import GpenEnhancer
from modules.typing import Face, Frame

NAME = "DLC.FACE-ENHANCER-GPEN512"
INPUT_SIZE = 512
MODEL_MIRROR_URL = "https://github.com/harisreedhar/Face-Upscalers-ONNX/releases/download/GPEN-BFR/GPEN-BFR-512.onnx"
MODEL_FILE = "GPEN-BFR-512.onnx"

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models"
)

_impl = GpenEnhancer(NAME, INPUT_SIZE, MODEL_FILE, MODEL_MIRROR_URL, models_dir)
ENHANCER = _impl.session
THREAD_LOCK = _impl.lock


def _obtain_model():
    return _impl.obtain_model()


def pre_check() -> bool:
    return _impl.pre_check()


def pre_start() -> bool:
    return _impl.pre_start()


def get_enhancer() -> Any:
    global ENHANCER
    ENHANCER = _impl.get_enhancer()
    return ENHANCER


def enhance_face(temp_frame: Frame, face: Face) -> Frame:
    return _impl.enhance_face(temp_frame, face)


def process_frame(source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
    return _impl.process_frame(source_face, temp_frame, detected_faces=detected_faces)


def process_frame_v2(temp_frame: Frame, detected_faces=None) -> Frame:
    return _impl.process_frame_v2(temp_frame, detected_faces=detected_faces)


def process_frames(
    source_path: str | None, temp_frame_paths: List[str], progress: Any = None
) -> None:
    _impl.process_frames(source_path, temp_frame_paths, progress=progress)


def process_image(source_path: str | None, target_path: str, output_path: str) -> None:
    _impl.process_image(source_path, target_path, output_path)


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    _impl.process_video(source_path, temp_frame_paths)
