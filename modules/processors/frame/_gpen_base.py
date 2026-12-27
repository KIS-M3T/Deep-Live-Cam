"""Shared parameterized base class for GPEN-BFR ONNX face enhancers.

Eliminates boilerplate duplication between GPEN-256 and GPEN-512 while adding:
- Multi-face support when ``many_faces`` or ``map_faces`` is enabled.
- Single-face live temporal caching (re-aligned to the current frame's
  landmarks), matching the behavior of the GFPGAN enhancer.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import cv2

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.face_analyser import get_many_faces, get_one_face
from modules.processors.frame._face_blend import paste_face
from modules.processors.frame._onnx_enhancer import (
    GPEN_TEMPLATE,
    THREAD_SEMAPHORE,
    _get_face_affine,
    create_onnx_session,
    postprocess_face,
    preprocess_face,
    run_inference,
    warmup_session,
)
from modules.typing import Face, Frame
from modules.utilities import is_image, is_video

DEFAULT_CACHE_INTERVAL = 2


class GpenEnhancer:
    """Parameterized GPEN-BFR enhancer supporting arbitrary square resolutions."""

    def __init__(
        self,
        name: str,
        input_size: int,
        model_file: str,
        model_mirror_url: str,
        models_dir: str,
        *,
        cache_interval: int = DEFAULT_CACHE_INTERVAL,
    ) -> None:
        self.name = name
        self.input_size = input_size
        self.model_file = model_file
        self.model_mirror_url = model_mirror_url
        self.models_dir = models_dir
        self.cache_interval = max(1, cache_interval)
        self.session: Any = None
        self.lock = threading.Lock()
        self.live_cache: Dict[str, Any] = {
            "enhanced_bgr": None,
            "frame_count": 0,
        }

    def reset_cache(self) -> None:
        """Clear cached enhancement state between sessions or target switches."""
        self.live_cache["enhanced_bgr"] = None
        self.live_cache["frame_count"] = 0

    def obtain_model(self) -> Optional[str]:
        from modules.model_downloader import ensure_model

        model_path = ensure_model(self.model_file)
        if model_path is not None:
            return model_path

        update_status(f"Retrying {self.model_file} from the mirror...", self.name)
        from modules.utilities import conditional_download

        try:
            conditional_download(self.models_dir, [self.model_mirror_url])
        except Exception as error:
            update_status(f"Mirror download failed: {error}", self.name)
            return None
        fallback = os.path.join(self.models_dir, self.model_file)
        return fallback if os.path.exists(fallback) else None

    def pre_check(self) -> bool:
        if self.obtain_model() is None:
            update_status(
                f"Could not obtain {self.model_file}. Place it in the models folder "
                "manually or check your internet connection.",
                self.name,
            )
            return False
        return True

    def pre_start(self) -> bool:
        if not is_image(modules.globals.target_path) and not is_video(
            modules.globals.target_path
        ):
            update_status("Select an image or video for target path.", self.name)
            return False
        return True

    def get_enhancer(self) -> Any:
        with self.lock:
            if self.session is None:
                model_path = self.obtain_model()
                if model_path is None:
                    raise FileNotFoundError(
                        f"Model file not found: {os.path.join(self.models_dir, self.model_file)}"
                    )
                print(f"{self.name}: Loading ONNX model from {model_path}")
                self.session = create_onnx_session(model_path)
                warmup_session(self.session)
                print(f"{self.name}: Model loaded successfully.")
        return self.session

    def _run_model(self, session: Any, input_name: str, frame: Frame, matrix: Any) -> Any:
        face_crop = cv2.warpAffine(
            frame,
            matrix,
            (self.input_size, self.input_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        blob = preprocess_face(face_crop, self.input_size)
        with THREAD_SEMAPHORE:
            output = run_inference(session, input_name, blob)
        return postprocess_face(output)

    def enhance_face(self, temp_frame: Frame, face: Face) -> Frame:
        """Enhance a single explicit face crop (non-cached compatibility API)."""
        try:
            session = self.get_enhancer()
        except Exception as e:
            print(f"{self.name}: {e}")
            return temp_frame
        try:
            matrix, inverse = _get_face_affine(face, self.input_size, GPEN_TEMPLATE)
            if matrix is None:
                return temp_frame
            input_name = session.get_inputs()[0].name
            enhanced = self._run_model(session, input_name, temp_frame, matrix)
            return paste_face(
                temp_frame.copy(),
                enhanced,
                inverse,
                getattr(face, "bbox", None),
                gpen=True,
                blend=float(getattr(modules.globals, "enhancer_blend", 1.0)),
            )
        except Exception as e:
            print(f"{self.name}: Error during face enhancement: {e}")
            return temp_frame

    def enhance_faces(self, temp_frame: Frame, detected_faces: Optional[List[Face]] = None) -> Frame:
        """Enhance one or all faces according to ``many_faces`` / ``map_faces``."""
        multi_face_mode = bool(
            getattr(modules.globals, "many_faces", False)
            or getattr(modules.globals, "map_faces", False)
        )

        if detected_faces is not None:
            faces = list(detected_faces)
        elif multi_face_mode:
            faces = get_many_faces(temp_frame) or []
        else:
            single = get_one_face(temp_frame)
            faces = [single] if single is not None else []

        if not faces:
            return temp_frame

        try:
            session = self.get_enhancer()
        except Exception as e:
            print(f"{self.name}: {e}")
            return temp_frame

        input_name = session.get_inputs()[0].name
        use_cache = detected_faces is not None and not multi_face_mode
        if use_cache:
            self.live_cache["frame_count"] += 1
            run_now = (
                self.live_cache["frame_count"] % self.cache_interval == 0
                or self.live_cache["enhanced_bgr"] is None
            )
        else:
            run_now = True

        output_frame = temp_frame.copy()
        for face in faces:
            matrix, inverse = _get_face_affine(face, self.input_size, GPEN_TEMPLATE)
            if matrix is None:
                continue
            if run_now:
                try:
                    enhanced = self._run_model(session, input_name, output_frame, matrix)
                except Exception as e:
                    print(f"{self.name}: Error during face enhancement: {e}")
                    continue
                if use_cache:
                    self.live_cache["enhanced_bgr"] = enhanced
            else:
                enhanced = self.live_cache["enhanced_bgr"]

            paste_face(
                output_frame,
                enhanced,
                inverse,
                getattr(face, "bbox", None),
                gpen=True,
                blend=float(getattr(modules.globals, "enhancer_blend", 1.0)),
            )
            if not multi_face_mode:
                break

        return output_frame

    def process_frame(
        self,
        source_face: Optional[Face],
        temp_frame: Frame,
        detected_faces: Optional[List[Face]] = None,
    ) -> Frame:
        return self.enhance_faces(temp_frame, detected_faces=detected_faces)

    def process_frame_v2(
        self,
        temp_frame: Frame,
        detected_faces: Optional[List[Face]] = None,
    ) -> Frame:
        return self.enhance_faces(temp_frame, detected_faces=detected_faces)

    def process_frames(
        self,
        source_path: Optional[str],
        temp_frame_paths: List[str],
        progress: Any = None,
    ) -> None:
        for temp_frame_path in temp_frame_paths:
            temp_frame = imread_unicode(temp_frame_path)
            if temp_frame is None:
                if progress:
                    progress.update(1)
                continue
            result = self.process_frame(None, temp_frame)
            imwrite_unicode(temp_frame_path, result)
            if progress:
                progress.update(1)

    def process_image(
        self,
        source_path: Optional[str],
        target_path: str,
        output_path: str,
    ) -> None:
        target_frame = imread_unicode(target_path)
        if target_frame is None:
            print(f"{self.name}: Error: Failed to read target image {target_path}")
            return
        result_frame = self.process_frame(None, target_frame)
        imwrite_unicode(output_path, result_frame)
        print(f"{self.name}: Enhanced image saved to {output_path}")

    def process_video(
        self,
        source_path: Optional[str],
        temp_frame_paths: List[str],
    ) -> None:
        modules.processors.frame.core.process_video(
            source_path, temp_frame_paths, self.process_frames
        )
