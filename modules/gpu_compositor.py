"""Fused GPU/CPU crop compositing and sharpening helpers."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from modules.gpu_processing import gpu_sharpen

_TORCH_CUDA_CHECKED = False
_TORCH_CUDA_AVAILABLE = False


def is_torch_cuda_available() -> bool:
    """Return True when PyTorch CUDA is installed and sees an active GPU."""
    global _TORCH_CUDA_CHECKED, _TORCH_CUDA_AVAILABLE
    if not _TORCH_CUDA_CHECKED:
        _TORCH_CUDA_CHECKED = True
        try:
            import torch

            _TORCH_CUDA_AVAILABLE = bool(torch.cuda.is_available())
        except Exception:
            _TORCH_CUDA_AVAILABLE = False
    return _TORCH_CUDA_AVAILABLE


def composite_crop(
    target_crop: np.ndarray[Any, Any],
    fake_crop: np.ndarray[Any, Any],
    alpha_u8: np.ndarray[Any, Any],
    *,
    use_cuda: bool = False,
) -> np.ndarray[Any, Any]:
    """Alpha-blend ``fake_crop`` onto ``target_crop`` using uint8 ``alpha_u8`` [0..255].

    Uses fused PyTorch CUDA tensors when ``use_cuda=True`` and falls back to
    OpenCV SIMD uint8 arithmetic otherwise (no float32 round-trip).
    """
    if use_cuda:
        import torch

        mask_t = torch.from_numpy(alpha_u8).cuda().float().mul_(1.0 / 255.0).unsqueeze(2)
        fake_t = torch.from_numpy(fake_crop).float().cuda()
        tgt_t = torch.from_numpy(target_crop).float().cuda()
        return (mask_t * fake_t + (1.0 - mask_t) * tgt_t).to(torch.uint8).cpu().numpy()

    alpha_3c = cv2.merge([alpha_u8, alpha_u8, alpha_u8])
    inv_alpha = 255 - alpha_3c
    a_fake = cv2.multiply(fake_crop, alpha_3c, scale=1.0 / 255.0)
    a_tgt = cv2.multiply(target_crop, inv_alpha, scale=1.0 / 255.0)
    return cv2.add(a_fake, a_tgt)


def sharpen_crop(
    crop: np.ndarray[Any, Any],
    strength: float,
    *,
    sigma: float = 3.0,
) -> np.ndarray[Any, Any]:
    """Apply unsharp-mask sharpening to a face crop when ``strength > 0``."""
    if strength <= 0.0:
        return crop
    return gpu_sharpen(crop, strength=strength, sigma=sigma)
