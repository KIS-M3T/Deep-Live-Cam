"""Paste-back, feathering, forehead fade, and Poisson blending for face swaps."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

import modules.globals
from modules.gpu_processing import gpu_add_weighted, gpu_gaussian_blur
from modules.logging_config import get_logger
from modules.processors.frame.swapper.masking import (
    apply_mouth_area,
    create_face_mask,
    create_lower_mouth_mask,
    draw_mouth_mask_visualization,
)
from modules.typing import Face, Frame

logger = get_logger("swapper.blending")

_ELLIPTICAL_MASK_CACHE: dict[Tuple[int, int], np.ndarray] = {}
_poisson_cached_mask: Optional[np.ndarray] = None
_poisson_cached_key: Optional[tuple] = None

_paste_cache: dict = {
    "soft_alpha": None,
    "alpha_size": 0,
}


def _create_elliptical_mask(size: Tuple[int, int]) -> np.ndarray:
    """Fixed, heavily-blurred elliptical mask in aligned-face space."""
    if size in _ELLIPTICAL_MASK_CACHE:
        return _ELLIPTICAL_MASK_CACHE[size]
    h, w = size
    center = (w // 2, h // 2)
    axes = (int(w * 0.44), int(h * 0.44))
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
    if h * w < 65536:
        mask = cv2.GaussianBlur(mask, (31, 31), 12)
    else:
        mask = gpu_gaussian_blur(mask, (31, 31), 12)
    _ELLIPTICAL_MASK_CACHE[size] = mask
    return mask


def _get_soft_alpha(size: int) -> np.ndarray:
    """Feathered uint8 alpha template in aligned-face space, cached by size."""
    if _paste_cache["alpha_size"] != size:
        center = (size // 2, size // 2)
        axes = (int(size * 0.44), int(size * 0.44))
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 12)

        # Fade to zero over the outer 8 px (at 128x128) so inverse warp has no seam.
        coords = np.arange(size, dtype=np.float32)
        distance = np.minimum(coords, coords[::-1])
        t = np.minimum(np.minimum.outer(distance, distance) / (size / 16), 1.0)
        mask = np.rint(mask * (t * t * (3 - 2 * t))).astype(np.uint8)
        _paste_cache["soft_alpha"] = mask
        _paste_cache["alpha_size"] = size
    return _paste_cache["soft_alpha"]


def _forehead_gradient(face: Face, height: float) -> Optional[Tuple[int, int]]:
    """Return the forehead fade's start and end rows in target-frame coordinates."""
    if height >= 1.0:
        return None
    bbox = getattr(face, "bbox", None)
    if bbox is None or len(bbox) < 4 or not np.isfinite(bbox[1]):
        return None
    top = max(0, int(bbox[1]))
    for field, indices in (
        ("landmark_2d_106", [*range(43, 52), *range(97, 106)]),
        ("landmark_2d_68", range(17, 27)),
        ("landmark_3d_68", range(17, 27)),
        ("kps", [0, 1]),
    ):
        points = getattr(face, field, None)
        if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] < 2:
            continue
        if len(points) <= indices[-1]:
            continue
        brow = np.min(points[indices, 1])
        if not np.isfinite(brow) or brow <= top:
            continue
        end = int(top + (1.0 - max(0.0, height)) * (brow - top))
        return max(0, end - (10 if height <= 0 else 20)), end
    return None


def _fade_forehead(alpha: np.ndarray, origin_y: int, gradient: Tuple[int, int]) -> None:
    """Multiply only the affected rows of a warped face mask, never its cached template."""
    start, end = gradient
    first = max(0, start - origin_y)
    stop = min(len(alpha), end - origin_y)
    alpha[:first] = 0
    if first < stop:
        rows = np.arange(first, stop, dtype=np.float32) + origin_y
        weights = (rows - start) / (end - start)
        alpha[first:stop] = alpha[first:stop] * weights[:, None]


def _apply_poisson_blend(
    swapped_frame: Frame,
    original_frame: Frame,
    target_face: Face,
    affine_matrix: Optional[np.ndarray] = None,
    bgr_fake: Optional[np.ndarray] = None,
    forehead: Optional[Tuple[int, int]] = None,
) -> Frame:
    """Poisson-blend the swapped face onto the original frame using an affine-locked mask."""
    global _poisson_cached_mask, _poisson_cached_key
    try:
        if affine_matrix is not None and bgr_fake is not None:
            try:
                h, w = swapped_frame.shape[:2]
                fh, fw = bgr_fake.shape[:2]
                inv = cv2.invertAffineTransform(affine_matrix)
                corners = np.array(
                    [[0, 0, 1], [fw, 0, 1], [fw, fh, 1], [0, fh, 1]], dtype=np.float32
                )
                t = corners @ inv.T
                px1 = max(0, int(np.floor(t[:, 0].min())))
                py1 = max(0, int(np.floor(t[:, 1].min())))
                px2 = min(w, int(np.ceil(t[:, 0].max())))
                py2 = min(h, int(np.ceil(t[:, 1].max())))
                rw, rh = px2 - px1, py2 - py1
                if rw > 8 and rh > 8:
                    roi_aff = inv.copy()
                    roi_aff[0, 2] -= px1
                    roi_aff[1, 2] -= py1
                    fm = _create_elliptical_mask((fh, fw))
                    mroi = cv2.warpAffine(
                        fm,
                        roi_aff,
                        (rw, rh),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    if forehead is not None:
                        _fade_forehead(mroi, py1, forehead)
                    bin_roi = np.where(mroi > 0.5, np.uint8(255), np.uint8(0))
                    k = max(3, (min(rw, rh) // 20) | 1)
                    bin_roi = cv2.erode(
                        bin_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                    )
                    bx, by, bw, bh = cv2.boundingRect(bin_roi)
                    if bw > 0 and bh > 0:
                        mx1, my1 = px1 + bx, py1 + by
                        mx2, my2 = mx1 + bw - 1, my1 + bh - 1
                        if mx1 > 0 and my1 > 0 and mx2 < w - 1 and my2 < h - 1:
                            mask = np.zeros((h, w), dtype=np.uint8)
                            mask[py1:py2, px1:px2] = bin_roi
                            center = (mx1 + bw // 2, my1 + bh // 2)
                            blended = cv2.seamlessClone(
                                swapped_frame, original_frame, mask, center, cv2.NORMAL_CLONE
                            )
                            np.copyto(
                                swapped_frame[my1 : my2 + 1, mx1 : mx2 + 1],
                                blended[my1 : my2 + 1, mx1 : mx2 + 1],
                                where=mask[my1 : my2 + 1, mx1 : mx2 + 1, None].astype(bool),
                            )
                            return swapped_frame
            except Exception:
                pass
        if forehead is not None:
            return swapped_frame
        if not hasattr(target_face, "bbox") or target_face.bbox is None:
            return swapped_frame
        x1, y1, x2, y2 = target_face.bbox.astype(int)
        h, w = swapped_frame.shape[:2]
        x1, y1 = (max(0, x1), max(0, y1))
        x2, y2 = (min(w, x2), min(h, y2))
        if x2 <= x1 or y2 <= y1 or x2 - x1 <= 10 or (y2 - y1 <= 10):
            return swapped_frame
        padding = int(min(x2 - x1, y2 - y1) * 0.1)
        x1_p, y1_p = max(0, x1 - padding), max(0, y1 - padding)
        x2_p, y2_p = min(w, x2 + padding), min(h, y2 + padding)
        center_x = int(round((x1 + x2) / 2.0))
        center_y = int(round((y1 + y2) / 2.0))
        radius_x = max(1, int(round((x2_p - x1_p) / 2.0)))
        radius_y = max(1, int(round((y2_p - y1_p) / 2.0)))
        if (
            not (0 <= center_x < w and 0 <= center_y < h)
            or center_x - radius_x < 0
            or center_x + radius_x >= w
            or center_y - radius_y < 0
            or center_y + radius_y >= h
        ):
            return swapped_frame
        center = (center_x, center_y)
        mask_key = (center_x, center_y, radius_x, radius_y, h, w)
        if _poisson_cached_key == mask_key and _poisson_cached_mask is not None:
            mask = _poisson_cached_mask
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, center, (radius_x, radius_y), 0, 0, 360, 255, -1)
            if np.sum(mask) == 0:
                return swapped_frame
            _poisson_cached_mask = mask
            _poisson_cached_key = mask_key
        blended = cv2.seamlessClone(
            swapped_frame, original_frame, mask, center, cv2.NORMAL_CLONE
        )
        rx0, rx1 = max(0, center_x - radius_x), min(w, center_x + radius_x + 1)
        ry0, ry1 = max(0, center_y - radius_y), min(h, center_y + radius_y + 1)
        roi_mask = mask[ry0:ry1, rx0:rx1]
        np.copyto(
            swapped_frame[ry0:ry1, rx0:rx1],
            blended[ry0:ry1, rx0:rx1],
            where=roi_mask[:, :, None].astype(bool),
        )
        return swapped_frame
    except Exception:
        return swapped_frame


def fast_paste_back(
    target_img: Frame,
    bgr_fake: np.ndarray,
    aimg: np.ndarray,
    M: np.ndarray,
    forehead: Optional[Tuple[int, int]] = None,
    *,
    use_torch_cuda: bool = False,
    occlusion_mask: Optional[np.ndarray] = None,
) -> Frame:
    """Paste ``bgr_fake`` back onto ``target_img`` using the inverse affine of ``M``."""
    h, w = target_img.shape[:2]
    face_h, face_w = aimg.shape[:2]
    assert face_h == face_w, f"Expected square aligned face, got {face_h}x{face_w}"
    IM = cv2.invertAffineTransform(M)

    corners = np.array(
        [[0, 0], [face_w, 0], [face_w, face_h], [0, face_h]], dtype=np.float32
    )
    transformed = (IM[:, :2] @ corners.T).T + IM[:, 2]
    x1, x2 = int(np.floor(transformed[:, 0].min())), int(np.ceil(transformed[:, 0].max()))
    y1, y2 = int(np.floor(transformed[:, 1].min())), int(np.ceil(transformed[:, 1].max()))
    if x1 >= x2 or y1 >= y2:
        return target_img

    pad = 2
    y1p, y2p = max(0, y1 - pad), min(h, y2 + pad + 1)
    x1p, x2p = max(0, x1 - pad), min(w, x2 + pad + 1)

    IM_crop = IM.copy()
    IM_crop[0, 2] -= x1p
    IM_crop[1, 2] -= y1p
    crop_w, crop_h = x2p - x1p, y2p - y1p

    soft_alpha = _get_soft_alpha(face_h)
    if occlusion_mask is not None:
        from modules.processors.frame.occlusion import combine_alpha_with_occlusion

        soft_alpha = combine_alpha_with_occlusion(soft_alpha, occlusion_mask)
    bgr_fake_crop = cv2.warpAffine(
        bgr_fake, IM_crop, (crop_w, crop_h), borderMode=cv2.BORDER_REPLICATE
    )
    alpha_crop = cv2.warpAffine(soft_alpha, IM_crop, (crop_w, crop_h), borderValue=0)
    if forehead is not None:
        _fade_forehead(alpha_crop, y1p, forehead)

    target_crop = target_img[y1p:y2p, x1p:x2p]

    if use_torch_cuda:
        import torch

        mask_t = torch.from_numpy(alpha_crop).cuda().float().mul_(1.0 / 255.0).unsqueeze(2)
        fake_t = torch.from_numpy(bgr_fake_crop).float().cuda()
        tgt_t = torch.from_numpy(target_crop).float().cuda()
        blended = (mask_t * fake_t + (1.0 - mask_t) * tgt_t).to(torch.uint8).cpu().numpy()
        target_img[y1p:y2p, x1p:x2p] = blended
    else:
        alpha_3c = cv2.merge([alpha_crop, alpha_crop, alpha_crop])
        inv_alpha = 255 - alpha_3c
        a_fake = cv2.multiply(bgr_fake_crop, alpha_3c, scale=1.0 / 255.0)
        a_tgt = cv2.multiply(target_crop, inv_alpha, scale=1.0 / 255.0)
        target_img[y1p:y2p, x1p:x2p] = cv2.add(a_fake, a_tgt)

    return target_img


def paste_swapped_face(
    temp_frame: Frame,
    bgr_fake: np.ndarray,
    M: np.ndarray,
    target_face: Face,
    *,
    use_torch_cuda: bool = False,
) -> Frame:
    """Paste the swap model's aligned output back onto ``temp_frame`` with masking and blend."""
    opacity = max(0.0, min(1.0, getattr(modules.globals, "opacity", 1.0)))
    mouth_mask_enabled = getattr(modules.globals, "mouth_mask", False)
    poisson_blend_enabled = getattr(modules.globals, "poisson_blend", False)
    occlusion_enabled = getattr(modules.globals, "occlusion_mask", False)
    needs_original = opacity < 1.0 or mouth_mask_enabled or poisson_blend_enabled or occlusion_enabled
    original_frame = temp_frame.copy() if needs_original else temp_frame

    if temp_frame.dtype != np.uint8:
        temp_frame = np.clip(temp_frame, 0, 255).astype(np.uint8)

    try:
        if not temp_frame.flags["C_CONTIGUOUS"]:
            temp_frame = np.ascontiguousarray(temp_frame)

        face_size = bgr_fake.shape[0]
        aimg_dummy = np.empty((face_size, face_size, 3), dtype=np.uint8)
        forehead = _forehead_gradient(target_face, modules.globals.forehead_height)
        occ_mask: Optional[np.ndarray] = None
        if occlusion_enabled:
            from modules.processors.frame.occlusion import (
                OcclusionMaskConfig,
                get_occlusion_masker,
            )

            aligned_target = cv2.warpAffine(
                original_frame, M, (face_size, face_size), borderMode=cv2.BORDER_REPLICATE
            )
            occ_blur = int(getattr(modules.globals, "occlusion_mask_blur", 11))
            occ_mask = get_occlusion_masker().predict_mask(
                aligned_target, config=OcclusionMaskConfig(blur_radius=occ_blur)
            )
        swapped_frame = fast_paste_back(
            temp_frame,
            bgr_fake,
            aimg_dummy,
            M,
            forehead,
            use_torch_cuda=use_torch_cuda,
            occlusion_mask=occ_mask,
        )
    except Exception as exc:
        logger.warning("Error during face swap paste-back: %s", exc)
        print(f"Error during face swap: {exc}")
        return original_frame

    if mouth_mask_enabled:
        face_mask = create_face_mask(target_face, original_frame)
        mouth_mask, mouth_cutout, mouth_box, lower_lip_polygon = create_lower_mouth_mask(
            target_face, original_frame
        )
        if mouth_cutout is not None and mouth_box != (0, 0, 0, 0):
            swapped_frame = apply_mouth_area(
                swapped_frame, mouth_cutout, mouth_box, face_mask, lower_lip_polygon
            )
            if getattr(modules.globals, "show_mouth_mask_box", False):
                mouth_mask_data = (mouth_mask, mouth_cutout, mouth_box, lower_lip_polygon)
                swapped_frame = draw_mouth_mask_visualization(
                    swapped_frame, target_face, mouth_mask_data
                )

    if getattr(modules.globals, "poisson_blend", False):
        swapped_frame = _apply_poisson_blend(
            swapped_frame, original_frame, target_face, M, bgr_fake, forehead
        )

    match_strength = float(getattr(modules.globals, "color_match_strength", 0.0))
    if match_strength > 0.0:
        from modules.processors.frame.color_grading import blend_lab_color_match

        swapped_frame = blend_lab_color_match(swapped_frame, original_frame, match_strength)

    if opacity >= 1.0:
        return swapped_frame.astype(np.uint8)

    final_swapped_frame = gpu_add_weighted(
        original_frame.astype(np.uint8), 1 - opacity, swapped_frame.astype(np.uint8), opacity, 0
    )
    return final_swapped_frame.astype(np.uint8)
