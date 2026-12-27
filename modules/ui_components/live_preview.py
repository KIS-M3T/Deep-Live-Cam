"""Live webcam capture/processing worker threads and preview window."""

from __future__ import annotations

import queue
import threading
import time

import cv2
from PySide6.QtCore import QThread, QTimer, Qt
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

import modules.globals
from modules.face_analyser import ensure_landmarks, masking_needs_landmarks
from modules.gpu_processing import gpu_flip
from modules.live_face_tracker import LiveFaceTracker
from modules.telemetry import PipelineTelemetry, draw_telemetry_hud
from modules.ui_components.theme import PREVIEW_DEFAULT_HEIGHT, PREVIEW_DEFAULT_WIDTH
from modules.ui_components.widgets import bgr_to_qpixmap, fit_image_to_size
from modules.video_capture import CameraIndex
from modules.virtual_camera import VirtualCameraOutput


def _ui():
    import modules.ui as ui_mod

    return ui_mod


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                self._stop.set()
                break
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps

    def run(self) -> None:
        ui_mod = _ui()
        frame_processors = ui_mod.get_frame_processors_modules(modules.globals.frame_processors)
        async_swapper = None
        face_lost_at = None
        source_image = None
        last_source_path = None
        reported_source_error = None
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        det_interval = max(1, round(self._fps * 0.08))
        tracker = LiveFaceTracker()
        telemetry = PipelineTelemetry()
        virtual_cam = None
        vcam_failed = False
        mirrored = modules.globals.live_mirror

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue

            frame_t0 = time.perf_counter()
            detect_ms = 0.0
            swap_ms = 0.0
            enhance_ms = 0.0
            temp_frame = frame
            if mirrored != modules.globals.live_mirror:
                mirrored = modules.globals.live_mirror
                tracker.reset()
                cached_many_faces = None
                if async_swapper is not None:
                    async_swapper.clear()
            if mirrored:
                temp_frame = gpu_flip(temp_frame, 1)

            if not modules.globals.map_faces:
                source_path = modules.globals.source_path
                if not source_path:
                    source_image = None
                    last_source_path = None
                    reported_source_error = None
                    if async_swapper is not None:
                        async_swapper.clear()
                elif source_path != last_source_path:
                    source_frame = ui_mod.imread_unicode(source_path)
                    if source_frame is None:
                        source_image = None
                        last_source_path = None
                        if reported_source_error != source_path:
                            reported_source_error = source_path
                            ui_mod.update_status(
                                f"Could not read source image: {source_path}"
                            )
                    else:
                        last_source_path = source_path
                        reported_source_error = None
                        source_image = ui_mod.get_one_face(source_frame)

                det_count += 1
                refresh = det_count % det_interval == 0
                det_t0 = time.perf_counter()
                if modules.globals.many_faces:
                    tracker.reset()
                    cached_target_face = None
                    if refresh:
                        cached_many_faces = ui_mod.detect_many_faces_fast(temp_frame)
                else:
                    cached_many_faces = None
                    cached_target_face = tracker.update(
                        temp_frame, ui_mod.detect_one_face_fast, refresh
                    )
                detect_ms = (time.perf_counter() - det_t0) * 1000.0

                cached_faces = None
                if cached_many_faces:
                    cached_faces = cached_many_faces
                elif cached_target_face is not None:
                    cached_faces = [cached_target_face]

                if cached_faces and masking_needs_landmarks():
                    ensure_landmarks(temp_frame, cached_faces)

                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            enh_t0 = time.perf_counter()
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                            enhance_ms += (time.perf_counter() - enh_t0) * 1000.0
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                        if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                            enh_t0 = time.perf_counter()
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                            enhance_ms += (time.perf_counter() - enh_t0) * 1000.0
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                        if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                            enh_t0 = time.perf_counter()
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                            enhance_ms += (time.perf_counter() - enh_t0) * 1000.0
                    elif fp.NAME == "DLC.FACE-ENHANCER-CODEFORMER":
                        if modules.globals.fp_ui.get("face_enhancer_codeformer", False):
                            enh_t0 = time.perf_counter()
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                            enhance_ms += (time.perf_counter() - enh_t0) * 1000.0
                    elif fp.NAME == "DLC.FACE-SWAPPER":
                        sw_t0 = time.perf_counter()
                        swapped_bboxes = []
                        if modules.globals.many_faces and cached_many_faces:
                            result = temp_frame.copy()
                            for t_face in cached_many_faces:
                                result = fp.swap_face(source_image, t_face, result)
                                if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                            temp_frame = result
                        elif cached_target_face is not None:
                            if modules.globals.live_async_swap:
                                if async_swapper is None:
                                    async_swapper = fp.AsyncLiveSwapper()
                                temp_frame = async_swapper.swap(
                                    source_image, cached_target_face, temp_frame
                                )
                            else:
                                temp_frame = fp.swap_face(
                                    source_image, cached_target_face, temp_frame
                                )
                            if (
                                hasattr(cached_target_face, "bbox")
                                and cached_target_face.bbox is not None
                            ):
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                        swap_ms += (time.perf_counter() - sw_t0) * 1000.0
                    else:
                        temp_frame = fp.process_frame(source_image, temp_frame)

                if cached_target_face is not None:
                    face_lost_at = None
                elif face_lost_at is None:
                    face_lost_at = time.monotonic()
                if async_swapper is not None and (
                    not modules.globals.live_async_swap
                    or (
                        face_lost_at is not None
                        and time.monotonic() - face_lost_at > ui_mod.ASYNC_SWAP_FACE_LOSS_GRACE_S
                    )
                ):
                    async_swapper.clear()
            else:
                modules.globals.target_path = None
                tracker.reset()
                cached_target_face = None
                cached_many_faces = None
                if async_swapper is not None:
                    async_swapper.clear()
                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME in (
                        "DLC.FACE-ENHANCER-GPEN256",
                        "DLC.FACE-ENHANCER-GPEN512",
                        "DLC.FACE-ENHANCER-CODEFORMER",
                    ):
                        fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                        if modules.globals.fp_ui.get(fp_key, False):
                            temp_frame = fp.process_frame_v2(temp_frame)
                    else:
                        temp_frame = fp.process_frame_v2(temp_frame)

            # Stream clean processed frame to virtual camera BEFORE HUD overlays.
            want_vcam = bool(getattr(modules.globals, "virtual_camera", False))
            if want_vcam and virtual_cam is None and not vcam_failed:
                fh, fw = temp_frame.shape[:2]
                vcam = VirtualCameraOutput(
                    fw,
                    fh,
                    fps=max(1.0, self._fps),
                    backend=getattr(modules.globals, "virtual_camera_backend", None),
                    device=getattr(modules.globals, "virtual_camera_device", None),
                )
                if vcam.start():
                    virtual_cam = vcam
                    ui_mod.update_status(f"Virtual camera active: {vcam.device_name or 'default'}")
                else:
                    vcam_failed = True
                    ui_mod.update_status(vcam.last_error or "Virtual camera unavailable")
            elif not want_vcam:
                vcam_failed = False
                if virtual_cam is not None:
                    virtual_cam.close()
                    virtual_cam = None
            if virtual_cam is not None:
                virtual_cam.send(temp_frame)

            total_ms = (time.perf_counter() - frame_t0) * 1000.0
            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                frame_count = 0
                prev_time = current_time

            if getattr(modules.globals, "show_telemetry_hud", False):
                fh, fw = temp_frame.shape[:2]
                snap = telemetry.record_frame(
                    detect_ms=detect_ms,
                    swap_ms=swap_ms,
                    enhance_ms=enhance_ms,
                    total_ms=total_ms,
                    width=fw,
                    height=fh,
                    virtual_cam_active=virtual_cam is not None,
                )
                temp_frame = draw_telemetry_hud(temp_frame, snap)
            elif modules.globals.show_fps:
                cv2.putText(
                    temp_frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass

        if virtual_cam is not None:
            virtual_cam.close()
        if async_swapper is not None:
            async_swapper.close()


class WebcamPreviewWindow(QWidget):
    """Real-time webcam face-swap preview window."""

    def __init__(self, camera_index: CameraIndex):
        super().__init__()
        ui_mod = _ui()
        self.setObjectName("preview")
        self.setWindowTitle("Live Preview")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self._image_label, 1)

        self._cap = ui_mod.VideoCapturer(camera_index)
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            ui_mod.update_status("Failed to start camera")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps
        )
        self._capture_worker.start()
        self._processing_worker.start()

        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        bgr_frame = fit_image_to_size(bgr_frame, self.width(), self.height())
        self._image_label.setPixmap(bgr_to_qpixmap(bgr_frame))

    def closeEvent(self, event) -> None:
        ui_mod = _ui()
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(ui_mod.WORKER_SHUTDOWN_GRACE_MS):
                print(f"[webcam] still waiting for {name[1:]} to stop...", flush=True)
                worker.wait()
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if ui_mod._WEBCAM_PREVIEW is self:
            ui_mod._WEBCAM_PREVIEW = None
        event.accept()
