"""High-level frame, image, and video orchestration for face swapping."""

from __future__ import annotations

import os
import time
import traceback
from typing import Any, List, Optional

import cv2
import numpy as np

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.cluster_analysis import find_closest_centroid
from modules.core import update_status
from modules.face_analyser import default_source_face, get_many_faces, get_one_face
from modules.gpu_processing import gpu_add_weighted, gpu_sharpen
from modules.logging_config import get_logger
from modules.typing import Face, Frame
from modules.utilities import is_image, is_video

logger = get_logger("swapper.pipeline")

FACE_DETECTION_CACHE: dict[str, Any] = {}
LAST_DETECTION_TIME = 0.0
DETECTION_INTERVAL = 0.033  # ~30 FPS detection rate for live mode


def _facade() -> Any:
    import modules.processors.frame.face_swapper as face_swapper

    return face_swapper


def get_faces_optimized(frame: Frame, use_cache: bool = True) -> Optional[List[Face]]:
    """Optimized face detection for live mode on Apple Silicon."""
    global LAST_DETECTION_TIME

    if not use_cache or not _facade().IS_APPLE_SILICON:
        if modules.globals.many_faces:
            return get_many_faces(frame)
        face = get_one_face(frame)
        return [face] if face else None

    current_time = time.time()
    if current_time - LAST_DETECTION_TIME < DETECTION_INTERVAL and FACE_DETECTION_CACHE:
        return FACE_DETECTION_CACHE.get("faces")

    LAST_DETECTION_TIME = current_time
    if modules.globals.many_faces:
        faces = get_many_faces(frame)
    else:
        face = get_one_face(frame)
        faces = [face] if face else None

    FACE_DETECTION_CACHE["faces"] = faces
    FACE_DETECTION_CACHE["timestamp"] = current_time
    return faces


def apply_post_processing(
    current_frame: Frame, swapped_face_bboxes: List[np.ndarray]
) -> Frame:
    """Apply sharpening and temporal frame interpolation."""
    facade = _facade()
    sharpness_value = getattr(modules.globals, "sharpness", 0.0)
    enable_interpolation = getattr(modules.globals, "enable_interpolation", False)
    from modules.processors.frame.color_grading import ColorGradingParams, apply_color_grading

    grading_params = ColorGradingParams.from_globals()
    has_grading = not grading_params.is_identity()

    if sharpness_value <= 0.0 and not enable_interpolation and not has_grading:
        facade.PREVIOUS_FRAME_RESULT = None
        return current_frame

    processed_frame = current_frame.copy()

    if sharpness_value > 0.0 and swapped_face_bboxes:
        height, width = processed_frame.shape[:2]
        sigma = 2 if facade.IS_APPLE_SILICON else 3
        for bbox in swapped_face_bboxes:
            if not hasattr(bbox, "__iter__") or len(bbox) != 4:
                continue
            try:
                x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
                x2, y2 = min(width, int(bbox[2])), min(height, int(bbox[3]))
            except ValueError:
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            face_region = processed_frame[y1:y2, x1:x2]
            if face_region.size == 0:
                continue
            try:
                processed_frame[y1:y2, x1:x2] = gpu_sharpen(
                    face_region, strength=sharpness_value, sigma=sigma
                )
            except cv2.error:
                pass

    if has_grading:
        processed_frame = apply_color_grading(
            processed_frame, grading_params, roi_bboxes=swapped_face_bboxes or None
        )

    interpolation_weight = getattr(modules.globals, "interpolation_weight", 0.2)
    final_frame = processed_frame

    if enable_interpolation and 0 < interpolation_weight < 1:
        prev = facade.PREVIOUS_FRAME_RESULT
        if (
            prev is not None
            and prev.shape == processed_frame.shape
            and prev.dtype == processed_frame.dtype
        ):
            try:
                final_frame = gpu_add_weighted(
                    prev, 1.0 - interpolation_weight, processed_frame, interpolation_weight, 0
                )
                final_frame = np.clip(final_frame, 0, 255).astype(np.uint8)
            except cv2.error:
                final_frame = processed_frame
                facade.PREVIOUS_FRAME_RESULT = None
            facade.PREVIOUS_FRAME_RESULT = final_frame.copy()
        else:
            facade.PREVIOUS_FRAME_RESULT = processed_frame.copy()
    else:
        facade.PREVIOUS_FRAME_RESULT = None

    return final_frame


def process_frame(source_face: Face, temp_frame: Frame, target_face: Face = None) -> Frame:
    """Process a single frame, swapping ``source_face`` onto detected target(s)."""
    facade = _facade()
    if getattr(modules.globals, "opacity", 1.0) == 0:
        facade.PREVIOUS_FRAME_RESULT = None
        return temp_frame

    processed_frame = temp_frame
    swapped_face_bboxes: List[np.ndarray] = []

    if modules.globals.many_faces:
        many_faces = get_many_faces(processed_frame)
        if many_faces:
            current_swap_target = processed_frame.copy()
            for face in many_faces:
                current_swap_target = facade.swap_face(source_face, face, current_swap_target)
                if face is not None and hasattr(face, "bbox") and face.bbox is not None:
                    swapped_face_bboxes.append(face.bbox.astype(int))
            processed_frame = current_swap_target
    else:
        if target_face is None:
            target_face = get_one_face(processed_frame)
        if target_face:
            processed_frame = facade.swap_face(source_face, target_face, processed_frame)
            if hasattr(target_face, "bbox") and target_face.bbox is not None:
                swapped_face_bboxes.append(target_face.bbox.astype(int))

    return apply_post_processing(processed_frame, swapped_face_bboxes)


def _collect_file_pairs(
    source_target_map: list, target_path: str, temp_frame_path: str
) -> List[tuple]:
    pairs: List[tuple] = []
    if modules.globals.many_faces:
        source_face = default_source_face()
        if not source_face:
            return pairs
        for map_data in source_target_map:
            if is_image(target_path):
                target_face = map_data.get("target", {}).get("face")
                if target_face:
                    pairs.append((source_face, target_face))
            elif is_video(target_path):
                for frame_data in map_data.get("target_faces_in_frame", []):
                    if frame_data and frame_data.get("location") == temp_frame_path:
                        for target_face in frame_data.get("faces", []):
                            pairs.append((source_face, target_face))
    else:
        for map_data in source_target_map:
            source_face = map_data.get("source", {}).get("face")
            if not source_face:
                continue
            if is_image(target_path):
                target_face = map_data.get("target", {}).get("face")
                if target_face:
                    pairs.append((source_face, target_face))
            elif is_video(target_path):
                for frame_data in map_data.get("target_faces_in_frame", []):
                    if frame_data and frame_data.get("location") == temp_frame_path:
                        for target_face in frame_data.get("faces", []):
                            pairs.append((source_face, target_face))
    return pairs


def _collect_live_pairs(processed_frame: Frame, simple_map: Optional[dict]) -> List[tuple]:
    pairs: List[tuple] = []
    detected_faces = get_many_faces(processed_frame)
    if not detected_faces:
        return pairs
    if modules.globals.many_faces:
        source_face = default_source_face()
        if source_face:
            pairs.extend((source_face, tf) for tf in detected_faces)
    elif simple_map:
        source_faces = simple_map.get("source_faces", [])
        target_embeddings = simple_map.get("target_embeddings", [])
        if source_faces and target_embeddings and len(source_faces) == len(target_embeddings):
            if len(detected_faces) <= len(target_embeddings):
                for detected_face in detected_faces:
                    if detected_face.normed_embedding is None:
                        continue
                    idx, _ = find_closest_centroid(target_embeddings, detected_face.normed_embedding)
                    if 0 <= idx < len(source_faces):
                        pairs.append((source_faces[idx], detected_face))
            else:
                detected_with_emb = [f for f in detected_faces if f.normed_embedding is not None]
                detected_embeddings = [f.normed_embedding for f in detected_with_emb]
                if not detected_embeddings:
                    return pairs
                for i, target_embedding in enumerate(target_embeddings):
                    if 0 <= i < len(source_faces):
                        idx, _ = find_closest_centroid(detected_embeddings, target_embedding)
                        if 0 <= idx < len(detected_with_emb):
                            pairs.append((source_faces[i], detected_with_emb[idx]))
    else:
        source_face = default_source_face()
        target_face = get_one_face(processed_frame, detected_faces)
        if source_face and target_face:
            pairs.append((source_face, target_face))
    return pairs


def process_frame_v2(temp_frame: Frame, temp_frame_path: str = "") -> Frame:
    """Handle multi-face mapping (``map_faces=True``) and live streams."""
    facade = _facade()
    if getattr(modules.globals, "opacity", 1.0) == 0:
        facade.PREVIOUS_FRAME_RESULT = None
        return temp_frame

    source_target_map = getattr(modules.globals, "source_target_map", None)
    simple_map = getattr(modules.globals, "simple_map", None)
    target_path = modules.globals.target_path
    is_file_target = bool(target_path and (is_image(target_path) or is_video(target_path)))

    if is_file_target:
        pairs = _collect_file_pairs(source_target_map, target_path, temp_frame_path) if source_target_map else []
    else:
        pairs = _collect_live_pairs(temp_frame, simple_map)

    current_swap_target = temp_frame.copy()
    swapped_face_bboxes: List[np.ndarray] = []
    for source_face, target_face in pairs:
        if source_face and target_face:
            current_swap_target = facade.swap_face(source_face, target_face, current_swap_target)
            if hasattr(target_face, "bbox") and target_face.bbox is not None:
                swapped_face_bboxes.append(target_face.bbox.astype(int))

    return apply_post_processing(current_swap_target, swapped_face_bboxes)


def process_frames(
    source_path: str, temp_frame_paths: List[str], progress: Any = None
) -> None:
    """Process a batch of extracted frame paths on disk."""
    facade = _facade()
    name = facade.NAME
    use_v2 = getattr(modules.globals, "map_faces", False)
    source_face = None

    if not use_v2:
        if not source_path or not os.path.exists(source_path):
            update_status(f"Error: Source path invalid or not provided for simple mode: {source_path}", name)
        else:
            try:
                source_img = imread_unicode(source_path)
                if source_img is None:
                    update_status(f"Error reading source image file {source_path}.", name)
                else:
                    source_face = get_one_face(source_img)
                    if source_face is None:
                        update_status(f"Warning: No face detected in source image {source_path}.", name)
                    del source_img
            except Exception as exc:
                traceback.print_exc()
                update_status(f"Error during source image analysis {source_path}: {exc}", name)

    total_frames = len(temp_frame_paths)
    if not use_v2 and source_face is None:
        update_status("Halting video processing: Invalid or no face detected in source image.", name)
        if progress:
            remaining = total_frames - progress.n if hasattr(progress, "n") else total_frames
            if remaining > 0:
                progress.update(remaining)
        return

    for temp_frame_path in temp_frame_paths:
        try:
            temp_frame = imread_unicode(temp_frame_path)
            if temp_frame is None:
                if progress:
                    progress.update(1)
                continue
        except Exception as exc:
            logger.warning("Error reading frame %s: %s", temp_frame_path, exc)
            if progress:
                progress.update(1)
            continue

        try:
            result_frame = (
                process_frame_v2(temp_frame, temp_frame_path)
                if use_v2
                else process_frame(source_face, temp_frame)
            )
            if result_frame is None:
                result_frame = temp_frame
        except Exception as exc:
            logger.warning("Error processing frame %s: %s", temp_frame_path, exc)
            result_frame = temp_frame

        try:
            imwrite_unicode(temp_frame_path, result_frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        except Exception as exc:
            logger.warning("Error writing frame %s: %s", temp_frame_path, exc)

        if progress:
            progress.update(1)


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    """Process a single target image."""
    facade = _facade()
    name = facade.NAME
    facade.PREVIOUS_FRAME_RESULT = None
    use_v2 = getattr(modules.globals, "map_faces", False)

    try:
        target_frame = imread_unicode(target_path)
        if target_frame is None:
            update_status(f"Error: Could not read target image: {target_path}", name)
            return
    except Exception as exc:
        update_status(f"Error reading target image {target_path}: {exc}", name)
        return

    try:
        if use_v2:
            result = process_frame_v2(target_frame, target_path)
        else:
            source_img = imread_unicode(source_path)
            if source_img is None:
                update_status(f"Error: Could not read source image: {source_path}", name)
                return
            source_face = get_one_face(source_img)
            if not source_face:
                update_status(f"Error: No face found in source image: {source_path}", name)
                return
            result = process_frame(source_face, target_frame)

        if result is not None and imwrite_unicode(output_path, result):
            update_status(f"Output image saved to: {output_path}", name)
        elif result is None:
            update_status("Image processing failed (result was None).", name)
        else:
            update_status(f"Error: Failed to write output image to {output_path}", name)
    except Exception as exc:
        update_status(f"Error during image processing: {exc}", name)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    """Set up and run frame processing for an extracted video."""
    facade = _facade()
    facade.PREVIOUS_FRAME_RESULT = None
    mode_desc = "'map_faces'" if getattr(modules.globals, "map_faces", False) else "'simple'"
    if getattr(modules.globals, "map_faces", False) and getattr(modules.globals, "many_faces", False):
        mode_desc += " and 'many_faces'. Using pre-analysis map."
    update_status(f"Processing video with {mode_desc} mode.", facade.NAME)
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
