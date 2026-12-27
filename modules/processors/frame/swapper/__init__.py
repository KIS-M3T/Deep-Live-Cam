"""Modular face-swapper implementation package.

Public entry points are re-exported from ``modules.processors.frame.face_swapper``
to preserve full backwards compatibility with callers and tests.
"""

from modules.processors.frame.swapper.async_worker import AsyncLiveSwapper
from modules.processors.frame.swapper.blending import (
    _apply_poisson_blend,
    _create_elliptical_mask,
    _fade_forehead,
    _forehead_gradient,
    _get_soft_alpha,
    fast_paste_back,
    paste_swapped_face,
)
from modules.processors.frame.swapper.masking import (
    apply_color_transfer,
    apply_mouth_area,
    create_face_mask,
    create_lower_mouth_mask,
    draw_mouth_mask_visualization,
)
from modules.processors.frame.swapper.session import (
    _CudaGraphSessionAdapter,
    build_swapper_providers,
    resolve_swapper_model_path,
    swap_aligned_face,
)

__all__ = [
    "AsyncLiveSwapper",
    "_CudaGraphSessionAdapter",
    "_apply_poisson_blend",
    "_create_elliptical_mask",
    "_fade_forehead",
    "_forehead_gradient",
    "_get_soft_alpha",
    "apply_color_transfer",
    "apply_mouth_area",
    "build_swapper_providers",
    "create_face_mask",
    "create_lower_mouth_mask",
    "draw_mouth_mask_visualization",
    "fast_paste_back",
    "paste_swapped_face",
    "resolve_swapper_model_path",
    "swap_aligned_face",
]
