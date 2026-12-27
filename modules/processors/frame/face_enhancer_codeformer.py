"""CodeFormer ONNX face enhancer (512x512) with fidelity weight ``w``."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

import modules.globals
import modules.processors.frame.core
from modules import imread_unicode, imwrite_unicode
from modules.core import update_status
from modules.face_analyser import get_many_faces, get_one_face
from modules.paths import MODELS_DIR
from modules.processors.frame._face_blend import paste_face
from modules.processors.frame._onnx_enhancer import (
    THREAD_SEMAPHORE,
    _get_face_affine,
    create_onnx_session,
    postprocess_face,
    preprocess_face,
    warmup_session,
)
from modules.typing import Face, Frame
from modules.utilities import is_image, is_video

NAME = "DLC.FACE-ENHANCER-CODEFORMER"
INPUT_SIZE = 512
MODEL_FILE = "codeformer.onnx"
DEFAULT_CACHE_INTERVAL = 2

FFHQ_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19366],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
) / 512.0


class CodeFormerEnhancer:
    """Parameterized CodeFormer ONNX enhancer with fidelity control."""

    def __init__(
        self,
        name: str = NAME,
        input_size: int = INPUT_SIZE,
        model_file: str = MODEL_FILE,
        models_dir: str = MODELS_DIR,
        *,
        cache_interval: int = DEFAULT_CACHE_INTERVAL,
    ) -> None:
        self.name = name
        self.input_size = input_size
        self.model_file = model_file
        self.models_dir = models_dir
        self.cache_interval = max(1, cache_interval)
        self.session: Any = None
        self.lock = threading.Lock()
        self.live_cache: Dict[str, Any] = {"enhanced_bgr": None, "frame_count": 0}

    def reset_cache(self) -> None:
        self.live_cache["enhanced_bgr"] = None
        self.live_cache["frame_count"] = 0

    def model_path(self) -> str:
        return os.path.join(self.models_dir, self.model_file)

    def pre_check(self) -> bool:
        path = self.model_path()
        if os.path.isfile(path):
            return True
        from modules.model_downloader import ensure_model

        if ensure_model(self.model_file) is not None:
            return True
        update_status(
            f"Could not obtain {self.model_file}. Place it in {self.models_dir}.",
            self.name,
        )
        return False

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
                path = self.model_path()
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Model file not found: {path}")
                self.session = create_onnx_session(path)
                warmup_session(self.session)
        return self.session

    def _run_model(
        self,
        session: Any,
        frame: Frame,
        matrix: np.ndarray[Any, Any],
        fidelity: float,
    ) -> np.ndarray[Any, Any]:
        face_crop = cv2.warpAffine(
            frame,
            matrix,
            (self.input_size, self.input_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        blob = preprocess_face(face_crop, self.input_size)
        inputs = session.get_inputs()
        feed: Dict[str, Any] = {inputs[0].name: blob}
        if len(inputs) >= 2:
            w_val = max(0.0, min(1.0, float(fidelity)))
            feed[inputs[1].name] = np.array([w_val], dtype=np.float64)
        with THREAD_SEMAPHORE:
            output = session.run(None, feed)[0]
        return postprocess_face(output)

    def enhance_faces(
        self,
        temp_frame: Frame,
        detected_faces: Optional[List[Face]] = None,
    ) -> Frame:
        multi_face_mode = bool(
            getattr(modules.globals, "many_faces", False)
            or getattr(modules.globals, "map_faces", False)
        )
        if detected_faces is not None:
            faces = list(detected_faces)
        elif multi_face_mode:
            faces = get_many_faces(temp_frame) or []
        else:
            one = get_one_face(temp_frame)
            faces = [one] if one is not None else []
        if not faces:
            return temp_frame

        try:
            session = self.get_enhancer()
        except Exception as exc:
            print(f"{self.name}: {exc}")
            return temp_frame

        fidelity = float(getattr(modules.globals, "codeformer_fidelity", 0.5))
        blend = float(getattr(modules.globals, "enhancer_blend", 1.0))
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
            matrix, inverse = _get_face_affine(face, self.input_size, FFHQ_TEMPLATE)
            if matrix is None:
                continue
            if run_now:
                try:
                    enhanced = self._run_model(session, output_frame, matrix, fidelity)
                except Exception as exc:
                    print(f"{self.name}: Error during face enhancement: {exc}")
                    continue
                if use_cache:
                    self.live_cache["enhanced_bgr"] = enhanced
            else:
                enhanced = self.live_cache["enhanced_bgr"]
            paste_face(output_frame, enhanced, inverse, getattr(face, "bbox", None), blend=blend)
            if not multi_face_mode:
                break
        return output_frame


_impl = CodeFormerEnhancer()
ENHANCER: Any = _impl.session
THREAD_LOCK = _impl.lock


def pre_check() -> bool:
    return _impl.pre_check()


def pre_start() -> bool:
    return _impl.pre_start()


def get_enhancer() -> Any:
    global ENHANCER
    ENHANCER = _impl.get_enhancer()
    return ENHANCER


def enhance_face(temp_frame: Frame, face: Face) -> Frame:
    return _impl.enhance_faces(temp_frame, detected_faces=[face])


def process_frame(
    source_face: Optional[Face],
    temp_frame: Frame,
    detected_faces: Optional[List[Face]] = None,
) -> Frame:
    return _impl.enhance_faces(temp_frame, detected_faces=detected_faces)


def process_frame_v2(
    temp_frame: Frame,
    detected_faces: Optional[List[Face]] = None,
) -> Frame:
    return _impl.enhance_faces(temp_frame, detected_faces=detected_faces)


def process_frames(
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
        imwrite_unicode(temp_frame_path, process_frame(None, temp_frame))
        if progress:
            progress.update(1)


def process_image(
    source_path: Optional[str],
    target_path: str,
    output_path: str,
) -> None:
    target_frame = imread_unicode(target_path)
    if target_frame is None:
        print(f"{NAME}: Error: Failed to read target image {target_path}")
        return
    imwrite_unicode(output_path, process_frame(None, target_frame))


def process_video(source_path: Optional[str], temp_frame_paths: List[str]) -> None:
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
