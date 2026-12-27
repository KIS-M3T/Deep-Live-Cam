"""Centralized platform + accelerator detection.

Imported once at startup to expose typed flags the rest of the codebase
can branch on without re-querying `platform`, `torch.cuda`, or
`onnxruntime.get_available_providers()` repeatedly.

The banner printed by :func:`print_banner` is the single user-facing
report of which code path the app will take.
"""
from __future__ import annotations

import platform as _platform
import sys
from typing import List, Tuple

IS_WINDOWS: bool = _platform.system() == "Windows"
IS_MACOS: bool = _platform.system() == "Darwin"
IS_LINUX: bool = _platform.system() == "Linux"
IS_APPLE_SILICON: bool = IS_MACOS and _platform.machine() == "arm64"


def _detect_torch_cuda() -> bool:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_cuda_compute_capability() -> Tuple[int, int] | None:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return (int(major), int(minor))
    except Exception:
        return None


def _detect_cuda_device_name() -> str | None:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        if not torch.cuda.is_available():
            return None
        return str(torch.cuda.get_device_name(0))
    except Exception:
        return None


_UNSET = object()


def supports_fp16_tensor_cores(
    capability: Tuple[int, int] | None | object = _UNSET,
    device_name: str | None | object = _UNSET,
) -> bool:
    """Return True when the GPU supports stable FP16 Tensor Core inference.

    Ampere and newer (compute capability >= 8.0) and Turing RTX / data-center
    GPUs (7.5, excluding GTX 16xx which lack Tensor Cores) can safely run
    ``inswapper_128_fp16.onnx``. Older Pascal/Maxwell cards and GTX 16xx fall
    back to FP32 to avoid NaN artifacts.
    """
    cap = CUDA_COMPUTE_CAPABILITY if capability is _UNSET else capability
    name = CUDA_DEVICE_NAME if device_name is _UNSET else device_name
    if not isinstance(cap, tuple):
        return False
    if cap >= (8, 0):
        return True
    if cap == (7, 5):
        return not (isinstance(name, str) and "GTX 16" in name.upper())
    return False


def _detect_onnx_providers() -> List[str]:
    try:
        import onnxruntime
        return list(onnxruntime.get_available_providers())
    except Exception:
        return []


HAS_TORCH_CUDA: bool = _detect_torch_cuda()
CUDA_COMPUTE_CAPABILITY: Tuple[int, int] | None = _detect_cuda_compute_capability()
CUDA_DEVICE_NAME: str | None = _detect_cuda_device_name()
SUPPORTS_FP16_TENSOR_CORES: bool = supports_fp16_tensor_cores(
    CUDA_COMPUTE_CAPABILITY, CUDA_DEVICE_NAME
)
ONNX_PROVIDERS: List[str] = _detect_onnx_providers()
HAS_TENSORRT_PROVIDER: bool = "TensorrtExecutionProvider" in ONNX_PROVIDERS
HAS_CUDA_PROVIDER: bool = "CUDAExecutionProvider" in ONNX_PROVIDERS
HAS_COREML_PROVIDER: bool = "CoreMLExecutionProvider" in ONNX_PROVIDERS
HAS_DML_PROVIDER: bool = "DmlExecutionProvider" in ONNX_PROVIDERS
HAS_OPENVINO_PROVIDER: bool = "OpenVINOExecutionProvider" in ONNX_PROVIDERS

# OpenVINO execution-provider config shared by every ONNX session builder.
# AUTO:GPU,NPU,CPU lets OpenVINO pick the best available device in priority
# order (Intel GPU → NPU → CPU).
OPENVINO_PROVIDER_CONFIG = (
    "OpenVINOExecutionProvider",
    {"device_type": "AUTO:GPU,NPU,CPU"},
)


def camera_backends() -> List[Tuple[int, int]]:
    """Return an ordered list of ``(device_index, cv2_backend)`` attempts.

    Windows prefers MSMF (60fps capable) with DirectShow as fallback.
    macOS/Linux use the default backend (AVFoundation / V4L2).
    """
    import cv2
    if IS_WINDOWS:
        return [
            (0, cv2.CAP_MSMF),
            (0, cv2.CAP_DSHOW),
            (0, cv2.CAP_ANY),
        ]
    return [(0, cv2.CAP_ANY)]


def accelerator_label() -> str:
    if HAS_TENSORRT_PROVIDER:
        return "TensorRT / CUDA (NVIDIA)"
    if HAS_CUDA_PROVIDER:
        return "CUDA (NVIDIA)"
    if IS_APPLE_SILICON and HAS_COREML_PROVIDER:
        return "CoreML (Apple Neural Engine)"
    if HAS_COREML_PROVIDER:
        return "CoreML"
    if HAS_OPENVINO_PROVIDER:
        return "OpenVINO (Intel)"
    if HAS_DML_PROVIDER:
        return "DirectML"
    return "CPU"


def print_banner() -> None:
    """Print a one-line summary of the platform + accelerator selection."""
    os_label = f"{_platform.system()} {_platform.machine()}"
    print(
        f"[platform] {os_label} | python {sys.version.split()[0]} | "
        f"accelerator: {accelerator_label()} | providers: {ONNX_PROVIDERS}",
        flush=True,
    )
