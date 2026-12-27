"""Compatibility facade for the modular ``modules.processors.frame.swapper`` package."""

from __future__ import annotations

import os
import platform
import threading
from collections import deque
from typing import Any, Optional, Tuple

import insightface
import numpy as np

import modules.globals
from modules.core import update_status
from modules.logging_config import get_logger
from modules.platform_info import OPENVINO_PROVIDER_CONFIG, SUPPORTS_FP16_TENSOR_CORES
from modules.processors.frame.swapper.async_worker import AsyncLiveSwapper, _put_latest
from modules.processors.frame.swapper.blending import (
    _ELLIPTICAL_MASK_CACHE,
    _apply_poisson_blend,
    _create_elliptical_mask,
    _fade_forehead,
    _forehead_gradient,
    _get_soft_alpha,
    _paste_cache,
    fast_paste_back as _fast_paste_back_impl,
    paste_swapped_face as _paste_swapped_face_impl,
)
from modules.processors.frame.swapper.masking import (
    apply_color_transfer,
    apply_mouth_area,
    create_face_mask,
    create_lower_mouth_mask,
    draw_mouth_mask_visualization,
)
from modules.processors.frame.swapper.pipeline import (
    FACE_DETECTION_CACHE,
    apply_post_processing,
    get_faces_optimized,
    process_frame,
    process_frame_v2,
    process_frames,
    process_image,
    process_video,
)
from modules.processors.frame.swapper.session import (
    _CudaGraphSessionAdapter,
    _cuda_graph_lock,
    _cuda_graph_session,
    _cuda_graph_swap_inference,
    build_swapper_providers,
    init_cuda_graph_session as _init_cuda_graph_session,
    resolve_swapper_model_path,
    swap_aligned_face as _swap_aligned_face,
)
from modules.typing import Face, Frame

logger = get_logger("face_swapper")

FACE_SWAPPER = None
THREAD_LOCK = threading.Lock()
NAME = "DLC.FACE-SWAPPER"
PREVIOUS_FRAME_RESULT = None

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
FRAME_CACHE: deque = deque(maxlen=3)
ADAPTIVE_QUALITY = True

abs_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(abs_dir))), "models")

_HAS_TORCH_CUDA = False
try:
    import torch

    if torch.cuda.is_available():
        _HAS_TORCH_CUDA = True
except ImportError:
    pass


def pre_check() -> bool:
    try:
        os.makedirs(models_dir, exist_ok=True)
    except OSError as exc:
        logger.error("Failed to create directory %s: %s", models_dir, exc)
        return False

    from modules.model_downloader import ensure_any

    variants = ["inswapper_128.onnx", "inswapper_128_fp16.onnx"]
    if _HAS_TORCH_CUDA and SUPPORTS_FP16_TENSOR_CORES:
        variants.reverse()
    if ensure_any(variants) is None:
        update_status(
            "Could not obtain the inswapper model. Place inswapper_128.onnx in "
            "the models folder manually or check your internet connection.",
            NAME,
        )
        return False
    return True


def pre_start() -> bool:
    fp16_path = os.path.join(models_dir, "inswapper_128_fp16.onnx")
    fp32_path = os.path.join(models_dir, "inswapper_128.onnx")
    if not os.path.exists(fp16_path) and not os.path.exists(fp32_path):
        update_status(f"Model not found in {models_dir}. Please download inswapper_128.onnx.", NAME)
        return False
    return get_face_swapper() is not None


def reset_face_swapper() -> None:
    """Clear the cached face swapper so the next call reloads the selected model."""
    global FACE_SWAPPER
    with THREAD_LOCK:
        FACE_SWAPPER = None


def get_face_swapper() -> Any:
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            from modules.processors.frame.swapper.registry import (
                DEFAULT_SWAPPER_REGISTRY,
                OnnxFaceSwapper,
            )

            use_fp16 = bool(_HAS_TORCH_CUDA and SUPPORTS_FP16_TENSOR_CORES)
            requested_model = str(getattr(modules.globals, "swapper_model", "auto") or "auto")
            spec, model_path = DEFAULT_SWAPPER_REGISTRY.resolve_active_spec(
                requested_model, models_dir, use_fp16=use_fp16
            )
            if model_path is None:
                model_path = resolve_swapper_model_path(
                    models_dir, use_fp16, ensure_available=pre_check
                )
            if model_path is None:
                update_status(f"No inswapper model found in {models_dir}.", NAME)
                return None

            if IS_APPLE_SILICON:
                from modules.onnx_optimize import optimize_for_coreml

                model_path = optimize_for_coreml(model_path)

            update_status(f"Loading face swapper model from: {model_path}", NAME)
            try:
                providers_config = build_swapper_providers(
                    modules.globals.execution_providers,
                    IS_APPLE_SILICON,
                    OPENVINO_PROVIDER_CONFIG,
                )
                if spec.key.startswith("inswapper_128"):
                    FACE_SWAPPER = insightface.model_zoo.get_model(
                        model_path, providers=providers_config
                    )
                    if _HAS_TORCH_CUDA and any(
                        p == "CUDAExecutionProvider"
                        or (isinstance(p, tuple) and p[0] == "CUDAExecutionProvider")
                        for p in providers_config
                    ):
                        _init_cuda_graph_session(model_path, FACE_SWAPPER, scope=NAME)
                else:
                    FACE_SWAPPER = OnnxFaceSwapper.from_file(
                        spec, model_path, providers=providers_config
                    )
                update_status("Face swapper model loaded successfully.", NAME)
            except Exception as exc:
                update_status(f"Error loading face swapper model: {exc}", NAME)
                FACE_SWAPPER = None
                return None
    return FACE_SWAPPER


def _fast_paste_back(
    target_img: Frame,
    bgr_fake: np.ndarray,
    aimg: np.ndarray,
    M: np.ndarray,
    forehead: Optional[Tuple[int, int]] = None,
) -> Frame:
    return _fast_paste_back_impl(
        target_img, bgr_fake, aimg, M, forehead, use_torch_cuda=_HAS_TORCH_CUDA
    )


def paste_swapped_face(
    temp_frame: Frame, bgr_fake: np.ndarray, M: np.ndarray, target_face: Face
) -> Frame:
    return _paste_swapped_face_impl(
        temp_frame, bgr_fake, M, target_face, use_torch_cuda=_HAS_TORCH_CUDA
    )


def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    """Swap ``source_face`` onto ``target_face`` inside ``temp_frame``."""
    face_swapper = get_face_swapper()
    if face_swapper is None:
        update_status("Face swapper model not loaded or failed to load. Skipping swap.", NAME)
        return temp_frame
    if source_face is None or target_face is None:
        return temp_frame
    if not hasattr(source_face, "normed_embedding") or source_face.normed_embedding is None:
        return temp_frame

    frame = temp_frame
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    try:
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        if any("DmlExecutionProvider" in p for p in modules.globals.execution_providers):
            with modules.globals.dml_lock:
                bgr_fake, M = face_swapper.get(frame, target_face, source_face, paste_back=False)
        else:
            bgr_fake, M = face_swapper.get(frame, target_face, source_face, paste_back=False)
    except Exception as exc:
        logger.warning("Error during face swap: %s", exc)
        print(f"Error during face swap: {exc}")
        return temp_frame

    if not isinstance(bgr_fake, np.ndarray):
        return temp_frame
    return paste_swapped_face(temp_frame, bgr_fake, M, target_face)


__all__ = [
    "ADAPTIVE_QUALITY",
    "AsyncLiveSwapper",
    "FACE_DETECTION_CACHE",
    "FACE_SWAPPER",
    "FRAME_CACHE",
    "IS_APPLE_SILICON",
    "NAME",
    "PREVIOUS_FRAME_RESULT",
    "THREAD_LOCK",
    "_CudaGraphSessionAdapter",
    "_ELLIPTICAL_MASK_CACHE",
    "_HAS_TORCH_CUDA",
    "_apply_poisson_blend",
    "_create_elliptical_mask",
    "_cuda_graph_lock",
    "_cuda_graph_session",
    "_cuda_graph_swap_inference",
    "_fade_forehead",
    "_fast_paste_back",
    "_forehead_gradient",
    "_get_soft_alpha",
    "_init_cuda_graph_session",
    "_paste_cache",
    "_put_latest",
    "_swap_aligned_face",
    "apply_color_transfer",
    "apply_mouth_area",
    "apply_post_processing",
    "create_face_mask",
    "create_lower_mouth_mask",
    "draw_mouth_mask_visualization",
    "get_face_swapper",
    "get_faces_optimized",
    "models_dir",
    "paste_swapped_face",
    "pre_check",
    "pre_start",
    "process_frame",
    "process_frame_v2",
    "process_frames",
    "process_image",
    "process_video",
    "reset_face_swapper",
    "swap_face",
]
