"""Asynchronous single-slot background worker for low-latency live swapping."""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Optional, Tuple

import numpy as np
from insightface.utils import face_align

from modules.logging_config import get_logger
from modules.typing import Face, Frame

logger = get_logger("swapper.async_worker")


def _put_latest(jobs: queue.Queue, job: Any) -> None:
    """Put ``job`` in the one-slot queue ``jobs``, replacing any waiting item."""
    while True:
        try:
            jobs.put_nowait(job)
            return
        except queue.Full:
            try:
                jobs.get_nowait()
            except queue.Empty:
                pass


class AsyncLiveSwapper:
    """Run the swap model off the live preview's processing thread.

    ``swap()`` never waits for the model. It hands the current face crop to a
    background thread, which only ever works on the newest crop, and pastes
    the most recent model output using the *current* frame's alignment.
    """

    MAX_TARGET_JUMP = 2.0
    MAX_TARGET_SCALE = 1.5

    def __init__(
        self,
        *,
        get_loaded_swapper: Optional[Callable[[], Any]] = None,
        load_swapper: Optional[Callable[[], Any]] = None,
        paste_fn: Optional[Callable[[Frame, np.ndarray, np.ndarray, Face], Frame]] = None,
        infer_fn: Optional[Callable[[Any, Face, np.ndarray], np.ndarray]] = None,
    ) -> None:
        self._get_loaded_swapper = get_loaded_swapper
        self._load_swapper = load_swapper
        self._paste_fn = paste_fn
        self._infer_fn = infer_fn

        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._generation = 0
        self._result: Optional[Tuple[Face, np.ndarray]] = None
        self._last_eyes: Optional[Tuple[np.ndarray, float]] = None
        self._thread = threading.Thread(
            target=self._run, name="DLC.ASYNC-SWAP", daemon=True
        )
        self._thread.start()

    def _facade(self) -> Any:
        import modules.processors.frame.face_swapper as face_swapper

        return face_swapper

    def swap(self, source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
        """Paste the latest result for ``source_face`` onto ``target_face``."""
        face_swapper = (
            self._get_loaded_swapper()
            if self._get_loaded_swapper is not None
            else self._facade().FACE_SWAPPER
        )
        if face_swapper is None or source_face is None or target_face is None:
            return temp_frame
        if getattr(source_face, "normed_embedding", None) is None:
            return temp_frame

        frame = temp_frame
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        try:
            kps = np.asarray(target_face.kps, dtype=np.float32)
            aimg, M = face_align.norm_crop2(frame, kps, face_swapper.input_size[0])
        except Exception as exc:
            logger.warning("Error during async face swap alignment: %s", exc)
            print(f"Error during face swap: {exc}")
            return frame

        if self._is_new_target(kps):
            self.clear()
        with self._lock:
            job = (self._generation, face_swapper, source_face, aimg)
            result = self._result
        _put_latest(self._jobs, job)

        if result is None or result[0] is not source_face:
            return frame

        paste_fn = (
            self._paste_fn
            if self._paste_fn is not None
            else self._facade().paste_swapped_face
        )
        return paste_fn(frame, result[1], M, target_face)

    def clear(self) -> None:
        """Forget the current result and any waiting crop."""
        with self._lock:
            self._generation += 1
            self._result = None
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        """Stop the model thread, waiting for any inference in progress."""
        self.clear()
        _put_latest(self._jobs, None)
        self._thread.join()

    def _is_new_target(self, kps: np.ndarray) -> bool:
        center = kps[:2].mean(axis=0)
        distance = float(np.linalg.norm(kps[0] - kps[1]))
        previous = self._last_eyes
        self._last_eyes = (center, distance)
        if previous is None or previous[1] <= 0 or distance <= 0:
            return previous is not None
        scale = distance / previous[1]
        return (
            float(np.linalg.norm(center - previous[0])) > self.MAX_TARGET_JUMP * previous[1]
            or not 1 / self.MAX_TARGET_SCALE <= scale <= self.MAX_TARGET_SCALE
        )

    def _run(self) -> None:
        try:
            if self._load_swapper is not None:
                self._load_swapper()
            else:
                self._facade().get_face_swapper()
        except Exception as exc:
            logger.warning("Error loading face swapper in async worker: %s", exc)
            print(f"Error loading face swapper: {exc}")

        while True:
            job = self._jobs.get()
            if job is None:
                return
            generation, face_swapper, source_face, aimg = job
            with self._lock:
                if generation != self._generation:
                    continue
            try:
                infer_fn = (
                    self._infer_fn
                    if self._infer_fn is not None
                    else self._facade()._swap_aligned_face
                )
                bgr_fake = infer_fn(face_swapper, source_face, aimg)
            except Exception as exc:
                logger.warning("Error during async face swap inference: %s", exc)
                print(f"Error during face swap: {exc}")
                bgr_fake = None
            with self._lock:
                if generation == self._generation:
                    self._result = None if bgr_fake is None else (source_face, bgr_fake)
