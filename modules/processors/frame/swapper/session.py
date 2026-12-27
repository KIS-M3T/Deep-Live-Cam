"""ONNX / CUDA-graph session management for INSwapper models."""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Callable, List, Optional

import cv2
import numpy as np

import modules.globals
from modules.logging_config import get_logger
from modules.typing import Face

logger = get_logger("swapper.session")

# CUDA graph swap session cache
_cuda_graph_session: dict[str, Any] = {
    "session": None,
    "io_binding": None,
    "ort_input": None,
    "ort_latent": None,
    "recorded": False,
}
# Serializes CUDA-graph replay. Shared io_binding/OrtValue buffers are mutated in place.
_cuda_graph_lock = threading.Lock()


class _CudaGraphSessionAdapter:
    """Drop-in wrapper around an ONNX Runtime session using CUDA graph replay."""

    def __init__(self, underlying: Any) -> None:
        object.__setattr__(self, "_underlying", underlying)

    def run(self, output_names: Any, input_dict: dict[str, Any], **kwargs: Any) -> Any:
        if _cuda_graph_session["recorded"]:
            try:
                keys = list(input_dict.keys())
                blob = input_dict[keys[0]]
                latent = input_dict[keys[1]]
                return [_cuda_graph_swap_inference(blob, latent)]
            except Exception:
                pass
        return self._underlying.run(output_names, input_dict, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._underlying, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._underlying, name, value)


def init_cuda_graph_session(model_path: str, swapper: Any, scope: str = "DLC.FACE-SWAPPER") -> None:
    """Create a CUDA-graph-enabled ONNX session for static-shape INSwapper models."""
    import onnxruntime as ort

    try:
        providers = [("CUDAExecutionProvider", {"enable_cuda_graph": "1"})]
        sess = ort.InferenceSession(model_path, providers=providers)

        inp_shape = (1, 3, swapper.input_size[1], swapper.input_size[0])
        latent_shape = (1, 512)
        dummy_inp = np.zeros(inp_shape, dtype=np.float32)
        dummy_lat = np.zeros(latent_shape, dtype=np.float32)

        ort_input = ort.OrtValue.ortvalue_from_numpy(dummy_inp, "cuda", 0)
        ort_latent = ort.OrtValue.ortvalue_from_numpy(dummy_lat, "cuda", 0)

        io = sess.io_binding()
        io.bind_ortvalue_input(swapper.input_names[0], ort_input)
        io.bind_ortvalue_input(swapper.input_names[1], ort_latent)
        io.bind_output(swapper.output_names[0], "cuda", 0)

        sess.run_with_iobinding(io)

        _cuda_graph_session["session"] = sess
        _cuda_graph_session["io_binding"] = io
        _cuda_graph_session["ort_input"] = ort_input
        _cuda_graph_session["ort_latent"] = ort_latent
        _cuda_graph_session["recorded"] = True

        if not isinstance(swapper.session, _CudaGraphSessionAdapter):
            swapper.session = _CudaGraphSessionAdapter(swapper.session)

        print(f"[{scope}] CUDA graph session initialized (swap model)")
        sys.stdout.flush()
    except Exception as exc:
        logger.warning("CUDA graph init failed, using standard session: %s", exc)
        print(f"[{scope}] CUDA graph init failed, using standard session: {exc}")
        _cuda_graph_session["recorded"] = False


def _cuda_graph_swap_inference(blob: np.ndarray, latent: np.ndarray) -> np.ndarray:
    """Run swap model via CUDA graph replay with minimal CPU overhead."""
    cg = _cuda_graph_session
    with _cuda_graph_lock:
        cg["ort_input"].update_inplace(blob)
        cg["ort_latent"].update_inplace(latent)
        cg["session"].run_with_iobinding(cg["io_binding"])
        return cg["io_binding"].get_outputs()[0].numpy()


def resolve_swapper_model_path(
    models_dir: str,
    use_fp16: bool,
    ensure_available: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """Select the best available INSwapper ONNX model file."""
    fp32_path = os.path.join(models_dir, "inswapper_128.onnx")
    fp16_path = os.path.join(models_dir, "inswapper_128_fp16.onnx")
    if use_fp16 and os.path.exists(fp16_path):
        return fp16_path
    if os.path.exists(fp32_path):
        return fp32_path
    if ensure_available is not None and not ensure_available():
        return None
    if os.path.exists(fp16_path):
        return fp16_path
    if os.path.exists(fp32_path):
        return fp32_path
    return None


def build_swapper_providers(
    execution_providers: List[str],
    is_apple_silicon: bool,
    openvino_config: Any,
) -> List[Any]:
    """Build ONNX Runtime provider configs tuned for the active accelerator."""
    providers_config: List[Any] = []
    for p in execution_providers:
        if p == "CoreMLExecutionProvider" and is_apple_silicon:
            providers_config.append(
                (
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "MLProgram",
                        "MLComputeUnits": "ALL",
                        "SpecializationStrategy": "FastPrediction",
                        "AllowLowPrecisionAccumulationOnGPU": 1,
                        "EnableOnSubgraphs": 1,
                    },
                )
            )
        elif p == "CUDAExecutionProvider":
            providers_config.append(p)
        elif p == "OpenVINOExecutionProvider":
            providers_config.append(openvino_config)
        else:
            providers_config.append(p)
    if getattr(modules.globals, "tensorrt_enabled", False) or any(
        (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
        for p in providers_config
    ):
        from modules.tensorrt_provider import build_providers_with_tensorrt

        providers_config = build_providers_with_tensorrt(
            providers_config,
            enable_tensorrt=bool(getattr(modules.globals, "tensorrt_enabled", False)),
        )
    return providers_config


def swap_aligned_face(face_swapper: Any, source_face: Face, aimg: np.ndarray) -> np.ndarray:
    """Run the swap model on an already aligned crop, bypassing CUDA graph replay.

    Replaying a captured CUDA graph from a background thread races the detector's
    CUDA work on the default stream (ORT CUDA failure 900).
    """
    blob = cv2.dnn.blobFromImage(
        aimg,
        1.0 / face_swapper.input_std,
        face_swapper.input_size,
        (face_swapper.input_mean,) * 3,
        swapRB=True,
    )
    latent = source_face.normed_embedding.reshape((1, -1))
    latent = np.dot(latent, face_swapper.emap)
    latent /= np.linalg.norm(latent)
    inputs = {face_swapper.input_names[0]: blob, face_swapper.input_names[1]: latent}
    session = face_swapper.session
    if isinstance(session, _CudaGraphSessionAdapter):
        session = session._underlying
    if any("DmlExecutionProvider" in p for p in modules.globals.execution_providers):
        with modules.globals.dml_lock:
            pred = session.run(face_swapper.output_names, inputs)[0]
    else:
        pred = session.run(face_swapper.output_names, inputs)[0]
    bgr_fake = np.clip(255 * pred.transpose((0, 2, 3, 1))[0], 0, 255).astype(np.uint8)
    return np.ascontiguousarray(bgr_fake[:, :, ::-1])
