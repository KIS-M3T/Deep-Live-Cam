"""Mouth masking, landmark face masking, and LAB color transfer utilities."""

from __future__ import annotations

import cv2
import numpy as np

import modules.globals
from modules.gpu_processing import gpu_gaussian_blur, gpu_resize
from modules.logging_config import get_logger
from modules.typing import Face, Frame

logger = get_logger("swapper.masking")


def create_lower_mouth_mask(face: Face, frame: Frame):
    """Build a feathered mask and cutout covering the outer mouth / chin region."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mouth_cutout = None
    lower_lip_polygon = None
    mouth_box = (0, 0, 0, 0)

    if face is None or not hasattr(face, "landmark_2d_106"):
        return mask, mouth_cutout, mouth_box, lower_lip_polygon

    landmarks = face.landmark_2d_106
    if landmarks is None or not isinstance(landmarks, np.ndarray) or landmarks.shape[0] < 106:
        return mask, mouth_cutout, mouth_box, lower_lip_polygon

    try:
        # Outer mouth/lip landmarks (52-63) form a simple closed polygon.
        lower_lip_order = list(range(52, 64))
        if max(lower_lip_order) >= landmarks.shape[0]:
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        lower_lip_landmarks = landmarks[lower_lip_order].astype(np.float32)
        if not np.all(np.isfinite(lower_lip_landmarks)):
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        center = np.mean(lower_lip_landmarks, axis=0)
        if not np.all(np.isfinite(center)):
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        mouth_mask_size = getattr(modules.globals, "mouth_mask_size", 0.0)
        s = max(0.0, min(1.0, mouth_mask_size / 100.0))

        expansion_factor = 1.0 + s * 2.0
        chin_bias = 1.0 + s * 2.0
        offsets = lower_lip_landmarks - center
        scale_y = np.where(offsets[:, 1] > 0, expansion_factor * chin_bias, expansion_factor)
        expanded_landmarks = lower_lip_landmarks.copy()
        expanded_landmarks[:, 0] = center[0] + offsets[:, 0] * expansion_factor
        expanded_landmarks[:, 1] = center[1] + offsets[:, 1] * scale_y

        if not np.all(np.isfinite(expanded_landmarks)):
            return mask, mouth_cutout, mouth_box, lower_lip_polygon

        expanded_landmarks = expanded_landmarks.astype(np.int32)
        min_x, min_y = np.min(expanded_landmarks, axis=0)
        max_x, max_y = np.max(expanded_landmarks, axis=0)

        padding_ratio = 0.1
        padding_x = int((max_x - min_x) * padding_ratio)
        padding_y = int((max_y - min_y) * padding_ratio)

        frame_h, frame_w = frame.shape[:2]
        min_x = max(0, min_x - padding_x)
        min_y = max(0, min_y - padding_y)
        max_x = min(frame_w, max_x + padding_x)
        max_y = min(frame_h, max_y + padding_y)

        if max_x > min_x and max_y > min_y:
            mask_roi = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
            polygon_relative_to_roi = expanded_landmarks - [min_x, min_y]
            cv2.fillPoly(mask_roi, [polygon_relative_to_roi], 255)

            blur_k_size = getattr(modules.globals, "mask_blur_kernel", 15)
            blur_k_size = max(1, blur_k_size // 2 * 2 + 1)
            mask_roi = gpu_gaussian_blur(mask_roi, (blur_k_size, blur_k_size), 0)

            mask[min_y:max_y, min_x:max_x] = mask_roi
            mouth_cutout = frame[min_y:max_y, min_x:max_x].copy()
            lower_lip_polygon = expanded_landmarks
            mouth_box = (min_x, min_y, max_x, max_y)
    except IndexError:
        pass
    except Exception as exc:
        logger.warning("Error in create_lower_mouth_mask: %s", exc)
        print(f"Error in create_lower_mouth_mask: {exc}")

    return mask, mouth_cutout, mouth_box, lower_lip_polygon


def draw_mouth_mask_visualization(frame: Frame, face: Face, mouth_mask_data: tuple) -> Frame:
    """Overlay the mouth-mask polygon and bounding box for interactive adjustment."""
    if frame is None or face is None or mouth_mask_data is None or len(mouth_mask_data) != 4:
        return frame

    _mask, _mouth_cutout, box, lower_lip_polygon = mouth_mask_data
    min_x, min_y, max_x, max_y = box

    if (
        lower_lip_polygon is None
        or not isinstance(lower_lip_polygon, np.ndarray)
        or len(lower_lip_polygon) < 3
    ):
        return frame

    vis_frame = frame.copy()
    height, width = vis_frame.shape[:2]

    try:
        min_x, min_y = max(0, int(min_x)), max(0, int(min_y))
        max_x, max_y = min(width, int(max_x)), min(height, int(max_y))
    except ValueError:
        return frame

    if max_x <= min_x or max_y <= min_y:
        return frame

    try:
        safe_polygon = lower_lip_polygon.copy()
        safe_polygon[:, 0] = np.clip(safe_polygon[:, 0], 0, width - 1)
        safe_polygon[:, 1] = np.clip(safe_polygon[:, 1], 0, height - 1)
        cv2.polylines(
            vis_frame, [safe_polygon.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2
        )
    except Exception as exc:
        logger.debug("Error drawing polygon for visualization: %s", exc)

    cv2.rectangle(vis_frame, (min_x, min_y), (max_x, max_y), (0, 0, 255), 2)
    label_pos_y = min_y - 10 if min_y > 20 else max_y + 15
    try:
        cv2.putText(
            vis_frame,
            "Mouth Mask",
            (min_x, label_pos_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    except Exception:
        pass

    return vis_frame


def apply_mouth_area(
    frame: np.ndarray,
    mouth_cutout: np.ndarray,
    mouth_box: tuple,
    face_mask: np.ndarray,
    mouth_polygon: np.ndarray,
) -> np.ndarray:
    """Composite the original mouth cutout onto the swapped frame using a feathered polygon."""
    if (
        frame is None
        or mouth_cutout is None
        or mouth_box is None
        or face_mask is None
        or mouth_polygon is None
    ):
        return frame
    if mouth_cutout.size == 0 or face_mask.size == 0 or len(mouth_polygon) < 3:
        return frame

    try:
        min_x, min_y, max_x, max_y = map(int, mouth_box)
        if max_x - min_x <= 0 or max_y - min_y <= 0:
            return frame

        frame_h, frame_w = frame.shape[:2]
        min_y, max_y = max(0, min_y), min(frame_h, max_y)
        min_x, max_x = max(0, min_x), min(frame_w, max_x)
        box_width, box_height = max_x - min_x, max_y - min_y
        if box_width <= 0 or box_height <= 0:
            return frame

        roi = frame[min_y:max_y, min_x:max_x]
        if roi.size == 0:
            return frame

        if roi.shape[:2] != mouth_cutout.shape[:2]:
            if mouth_cutout.shape[0] <= 0 or mouth_cutout.shape[1] <= 0:
                return frame
            resized_mouth_cutout = gpu_resize(
                mouth_cutout, (box_width, box_height), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized_mouth_cutout = mouth_cutout

        if resized_mouth_cutout is None or resized_mouth_cutout.size == 0:
            return frame

        polygon_mask_roi = np.zeros(roi.shape[:2], dtype=np.uint8)
        adjusted_polygon = mouth_polygon - [min_x, min_y]
        cv2.fillPoly(polygon_mask_roi, [adjusted_polygon.astype(np.int32)], 255)

        feather_amount = max(1, min(30, min(box_width, box_height) // 8))
        kernel_size = 2 * feather_amount + 1
        feathered_mask = cv2.GaussianBlur(
            polygon_mask_roi.astype(np.float32), (kernel_size, kernel_size), 0
        )
        max_val = feathered_mask.max()
        if max_val > 1e-6:
            feathered_mask = feathered_mask / max_val
        else:
            feathered_mask.fill(0.0)

        if len(frame.shape) == 3 and frame.shape[2] == 3:
            mask_3ch = feathered_mask[:, :, np.newaxis].astype(np.float32)
            blended_roi = (
                resized_mouth_cutout.astype(np.float32) * mask_3ch
                + roi.astype(np.float32) * (1.0 - mask_3ch)
            )
            frame[min_y:max_y, min_x:max_x] = np.clip(blended_roi, 0, 255).astype(np.uint8)
    except Exception as exc:
        logger.warning("Error applying mouth area: %s", exc)
        print(f"Error applying mouth area: {exc}")

    return frame


def create_face_mask(face: Face, frame: Frame) -> np.ndarray:
    """Create a feathered convex-hull mask covering the face and forehead."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return np.zeros((0, 0), dtype=np.uint8)

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if face is None or not hasattr(face, "landmark_2d_106"):
        return mask

    landmarks = face.landmark_2d_106
    if landmarks is None or not isinstance(landmarks, np.ndarray) or landmarks.shape[0] < 106:
        return mask

    try:
        if not np.all(np.isfinite(landmarks)):
            return mask

        landmarks_int = landmarks.astype(np.int32)
        face_outline = landmarks_int[0:33]

        eyebrows = landmarks_int[33:43]
        if eyebrows.shape[0] > 0:
            chin = landmarks_int[16]
            eyebrow_center = np.mean(eyebrows, axis=0)
            up_vector = eyebrow_center - chin
            norm = np.linalg.norm(up_vector)
            if norm > 0:
                up_vector /= norm
                forehead_points = eyebrows + up_vector * norm
                top_center = np.mean(forehead_points, axis=0)
                forehead_points = (forehead_points - top_center) * 1.2 + top_center
                face_outline = np.concatenate(
                    (face_outline, forehead_points.astype(np.int32)), axis=0
                )

        try:
            hull = cv2.convexHull(face_outline.astype(np.float32))
            if hull is None or len(hull) < 3:
                return mask
            cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
        except Exception as hull_exc:
            logger.warning("Error creating convex hull for face mask: %s", hull_exc)
            return mask

        blur_k_size = getattr(modules.globals, "face_mask_blur", 31)
        blur_k_size = max(1, blur_k_size // 2 * 2 + 1)
        mask = gpu_gaussian_blur(mask, (blur_k_size, blur_k_size), 0)
    except IndexError:
        pass
    except Exception as exc:
        logger.warning("Error creating face mask: %s", exc)

    return mask


def apply_color_transfer(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply color transfer from ``target`` to ``source`` in LAB color space."""
    if source is None or target is None or source.size == 0 or target.size == 0:
        return source

    if len(source.shape) != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        try:
            if len(source.shape) == 2:
                source = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
            source = np.clip(source, 0, 255).astype(np.uint8)
            if len(source.shape) != 3 or source.shape[2] != 3:
                raise ValueError("Conversion failed")
        except Exception:
            return source

    if len(target.shape) != 3 or target.shape[2] != 3 or target.dtype != np.uint8:
        try:
            if len(target.shape) == 2:
                target = cv2.cvtColor(target, cv2.COLOR_GRAY2BGR)
            target = np.clip(target, 0, 255).astype(np.uint8)
            if len(target.shape) != 3 or target.shape[2] != 3:
                raise ValueError("Conversion failed")
        except Exception:
            return source

    try:
        source_lab = cv2.cvtColor(source.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        target_lab = cv2.cvtColor(target.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

        source_mean, source_std = cv2.meanStdDev(source_lab)
        target_mean, target_std = cv2.meanStdDev(target_lab)

        # cv2.meanStdDev returns float64; keep float32 so cvtColor(LAB2BGR) succeeds.
        source_mean = source_mean.astype(np.float32).reshape((1, 1, 3))
        source_std = np.maximum(source_std.astype(np.float32).reshape((1, 1, 3)), 1e-6)
        target_mean = target_mean.astype(np.float32).reshape((1, 1, 3))
        target_std = target_std.astype(np.float32).reshape((1, 1, 3))

        result_lab = ((source_lab - source_mean) * (target_std / source_std) + target_mean).astype(
            np.float32
        )
        result_bgr_float = np.clip(cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
        return (result_bgr_float * 255.0).astype("uint8")
    except Exception:
        return source
