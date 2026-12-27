"""TensorRT Execution Provider configuration with persistent engine caching."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from modules.paths import MODELS_DIR
from modules.platform_info import ONNX_PROVIDERS, SUPPORTS_FP16_TENSOR_CORES

TRT_PROVIDER_NAME = "TensorrtExecutionProvider"
CUDA_PROVIDER_NAME = "CUDAExecutionProvider"
TRT_CACHE_DIR = os.path.join(MODELS_DIR, ".trt_cache")


def is_tensorrt_available(available_providers: Optional[List[str]] = None) -> bool:
    """Return True when ONNX Runtime exposes ``TensorrtExecutionProvider``."""
    providers = ONNX_PROVIDERS if available_providers is None else available_providers
    return TRT_PROVIDER_NAME in providers


def build_tensorrt_provider_options(
    *,
    cache_dir: str = TRT_CACHE_DIR,
    fp16: Optional[bool] = None,
    max_workspace_mb: int = 2048,
    timing_cache: bool = True,
    device_id: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    """Return a configured ``(provider_name, options_dict)`` tuple for TensorRT."""
    use_fp16 = SUPPORTS_FP16_TENSOR_CORES if fp16 is None else bool(fp16)
    os.makedirs(cache_dir, exist_ok=True)
    options: Dict[str, Any] = {
        "device_id": int(device_id),
        "trt_max_workspace_size": int(max_workspace_mb) * 1024 * 1024,
        "trt_fp16_enable": use_fp16,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": cache_dir,
        "trt_timing_cache_enable": bool(timing_cache),
        "trt_timing_cache_path": cache_dir,
    }
    return (TRT_PROVIDER_NAME, options)


def _provider_name(entry: Any) -> str:
    return str(entry[0]) if isinstance(entry, tuple) else str(entry)


def build_providers_with_tensorrt(
    providers: List[Any],
    *,
    enable_tensorrt: bool = False,
    fp16: Optional[bool] = None,
    cache_dir: str = TRT_CACHE_DIR,
    available_providers: Optional[List[str]] = None,
) -> List[Any]:
    """Prepend/upgrade TensorRT EP with engine caching and safe CUDA fallback.

    When TensorRT is disabled or unavailable, returns a shallow copy of
    ``providers`` untouched so callers seamlessly fall back to CUDA / CPU.
    """
    available = ONNX_PROVIDERS if available_providers is None else available_providers
    has_trt_in_list = any(_provider_name(p) == TRT_PROVIDER_NAME for p in providers)

    if has_trt_in_list:
        upgraded: List[Any] = []
        for entry in providers:
            if _provider_name(entry) == TRT_PROVIDER_NAME and not isinstance(entry, tuple):
                upgraded.append(build_tensorrt_provider_options(cache_dir=cache_dir, fp16=fp16))
            else:
                upgraded.append(entry)
        if CUDA_PROVIDER_NAME in available and not any(
            _provider_name(p) == CUDA_PROVIDER_NAME for p in upgraded
        ):
            upgraded.insert(1, CUDA_PROVIDER_NAME)
        return upgraded

    if enable_tensorrt and is_tensorrt_available(available):
        result: List[Any] = [build_tensorrt_provider_options(cache_dir=cache_dir, fp16=fp16)]
        if CUDA_PROVIDER_NAME in available and not any(
            _provider_name(p) == CUDA_PROVIDER_NAME for p in providers
        ):
            result.append(CUDA_PROVIDER_NAME)
        result.extend(providers)
        return result

    return list(providers)
