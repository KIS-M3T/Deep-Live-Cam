"""Pluggable multi-model face swapper registry (INSwapper / HyperSwap / SimSwap)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np
from insightface.utils import face_align

from modules.logging_config import get_logger

logger = get_logger("swapper.registry")


@dataclass(frozen=True)
class SwapperModelSpec:
    """Declarative metadata describing an ONNX face swapper model."""

    key: str
    label: str
    filename: str
    input_size: int
    input_mean: float = 0.0
    input_std: float = 255.0
    requires_emap: bool = True
    requires_fp16_tensor_cores: bool = False
    swap_rb: bool = True
    description: str = ""


BUILTIN_SWAPPERS: Tuple[SwapperModelSpec, ...] = (
    SwapperModelSpec(
        key="inswapper_128",
        label="INSwapper 128 (FP32)",
        filename="inswapper_128.onnx",
        input_size=128,
        input_mean=0.0,
        input_std=255.0,
        requires_emap=True,
        description="Universal baseline 128x128 FP32 face swapper.",
    ),
    SwapperModelSpec(
        key="inswapper_128_fp16",
        label="INSwapper 128 (FP16)",
        filename="inswapper_128_fp16.onnx",
        input_size=128,
        input_mean=0.0,
        input_std=255.0,
        requires_emap=True,
        requires_fp16_tensor_cores=True,
        description="Half-precision 128x128 swapper for Tensor Core GPUs.",
    ),
    SwapperModelSpec(
        key="hyperswap_256",
        label="HyperSwap 256",
        filename="hyperswap_256.onnx",
        input_size=256,
        input_mean=127.5,
        input_std=127.5,
        requires_emap=False,
        description="High-resolution 256x256 swapper with normalized [-1, 1] IO.",
    ),
    SwapperModelSpec(
        key="simswap_512",
        label="SimSwap 512",
        filename="simswap_512.onnx",
        input_size=512,
        input_mean=0.0,
        input_std=255.0,
        requires_emap=False,
        description="Ultra-high-resolution 512x512 swapper.",
    ),
)


class BaseFaceSwapper(Protocol):
    """Common interface implemented by INSwapper and custom ONNX swappers."""

    input_size: Tuple[int, int]

    def get(
        self,
        img: np.ndarray[Any, Any],
        target_face: Any,
        source_face: Any,
        paste_back: bool = False,
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        ...

    def swap_aligned(
        self, source_face: Any, aligned_crop: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        ...


class OnnxFaceSwapper:
    """Generic ONNX Runtime wrapper for pluggable high-res face swapper models."""

    def __init__(
        self,
        spec: SwapperModelSpec,
        session: Any,
        emap: Optional[np.ndarray[Any, Any]] = None,
    ) -> None:
        self.spec = spec
        self.session = session
        self.emap = emap
        self.input_size: Tuple[int, int] = (spec.input_size, spec.input_size)
        self.input_mean: float = spec.input_mean
        self.input_std: float = spec.input_std
        self.input_names: List[str] = [inp.name for inp in session.get_inputs()]
        self.output_names: List[str] = [out.name for out in session.get_outputs()]

    @classmethod
    def from_file(
        cls,
        spec: SwapperModelSpec,
        model_path: str,
        providers: Optional[List[Any]] = None,
    ) -> OnnxFaceSwapper:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = onnxruntime.InferenceSession(
            model_path,
            sess_options=options,
            providers=providers or onnxruntime.get_available_providers(),
        )
        return cls(spec=spec, session=session, emap=None)

    def _prepare_latent(self, source_face: Any) -> np.ndarray[Any, Any]:
        embedding: np.ndarray[Any, Any] = np.asarray(
            source_face.normed_embedding, dtype=np.float32
        ).reshape((1, -1))
        if self.spec.requires_emap and self.emap is not None:
            embedding = np.dot(embedding, self.emap)
        norm = float(np.linalg.norm(embedding))
        if norm > 1e-12:
            embedding = embedding / norm
        return embedding.astype(np.float32)

    def swap_aligned(
        self, source_face: Any, aligned_crop: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        blob = cv2.dnn.blobFromImage(
            aligned_crop,
            1.0 / self.input_std,
            self.input_size,
            (self.input_mean,) * 3,
            swapRB=self.spec.swap_rb,
        )
        latent = self._prepare_latent(source_face)
        inputs: Dict[str, np.ndarray[Any, Any]] = {}
        if len(self.input_names) >= 2:
            inputs[self.input_names[0]] = blob
            inputs[self.input_names[1]] = latent
        else:
            inputs[self.input_names[0]] = blob
        pred = self.session.run(self.output_names, inputs)[0]
        hwc = pred[0].transpose((1, 2, 0))
        if self.input_mean > 0.0:
            hwc = (hwc + 1.0) * 127.5
        else:
            hwc = hwc * 255.0
        out = np.clip(hwc, 0, 255).astype(np.uint8)
        if self.spec.swap_rb:
            out = out[:, :, ::-1]
        return np.ascontiguousarray(out)

    def get(
        self,
        img: np.ndarray[Any, Any],
        target_face: Any,
        source_face: Any,
        paste_back: bool = False,
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        kps = np.asarray(target_face.kps, dtype=np.float32)
        aimg, matrix = face_align.norm_crop2(img, kps, self.spec.input_size)
        bgr_fake = self.swap_aligned(source_face, aimg)
        if paste_back:
            inv = cv2.invertAffineTransform(matrix)
            warped = cv2.warpAffine(bgr_fake, inv, (img.shape[1], img.shape[0]))
            return warped, matrix
        return bgr_fake, matrix


class SwapperRegistry:
    """Registry holding built-in and user-registered swapper model specs."""

    def __init__(self, specs: Tuple[SwapperModelSpec, ...] = BUILTIN_SWAPPERS) -> None:
        self._specs: Dict[str, SwapperModelSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: SwapperModelSpec) -> None:
        self._specs[spec.key] = spec

    def get(self, key: str) -> SwapperModelSpec:
        if key not in self._specs:
            raise KeyError(f"Unknown swapper model key: {key!r}")
        return self._specs[key]

    def list_specs(self) -> List[SwapperModelSpec]:
        return list(self._specs.values())

    def available_specs(self, models_dir: str) -> List[SwapperModelSpec]:
        return [
            spec
            for spec in self._specs.values()
            if os.path.isfile(os.path.join(models_dir, spec.filename))
        ]

    def resolve_active_spec(
        self,
        requested_key: str,
        models_dir: str,
        *,
        use_fp16: bool = False,
    ) -> Tuple[SwapperModelSpec, Optional[str]]:
        """Resolve the best spec and on-disk model path for ``requested_key``."""
        key = (requested_key or "auto").strip().lower()
        if key == "auto":
            order = ("inswapper_128_fp16", "inswapper_128") if use_fp16 else ("inswapper_128",)
            for candidate_key in order:
                if candidate_key in self._specs:
                    spec = self._specs[candidate_key]
                    path = os.path.join(models_dir, spec.filename)
                    if os.path.isfile(path):
                        return spec, path
            fallback = self._specs["inswapper_128"]
            return fallback, None

        spec = self.get(key)
        path = os.path.join(models_dir, spec.filename)
        if os.path.isfile(path):
            if spec.requires_fp16_tensor_cores and not use_fp16:
                logger.warning(
                    "Model %s prefers FP16 Tensor Cores; using FP32 fallback if available.",
                    spec.key,
                )
            return spec, path

        logger.warning(
            "Requested swapper model %s (%s) not found in %s; falling back to inswapper_128.",
            spec.key,
            spec.filename,
            models_dir,
        )
        default_spec = self._specs["inswapper_128"]
        default_path = os.path.join(models_dir, default_spec.filename)
        return default_spec, default_path if os.path.isfile(default_path) else None


DEFAULT_SWAPPER_REGISTRY = SwapperRegistry()
