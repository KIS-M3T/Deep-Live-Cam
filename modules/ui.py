"""PySide6 UI orchestration and compatibility facade for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
    update_status(text)
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import platform
import sys
from typing import Callable, List, Optional, Tuple

import cv2
import requests  # noqa: F401 — re-exported for UI monkeypatching in tests
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import QApplication

import modules.globals
from modules import imread_unicode  # noqa: F401
from modules.face_analyser import (
    detect_many_faces_fast,  # noqa: F401
    detect_one_face_fast,  # noqa: F401
    get_one_face,  # noqa: F401
)
from modules.gettext import LanguageManager
from modules.processors.frame.core import get_frame_processors_modules
from modules.ui_components.live_preview import (
    WebcamPreviewWindow,
    _CaptureWorker,
    _ProcessingWorker,
)
from modules.ui_components.main_window import MainWindow
from modules.ui_components.mapper_dialogs import LiveMapperDialog, MapperDialog
from modules.ui_components.persistence import load_switch_states, save_switch_states
from modules.ui_components.preview_window import PreviewWindow
from modules.ui_components.theme import (
    MAPPER_PREVIEW_SIZE,
    POPUP_HEIGHT,
    POPUP_LIVE_HEIGHT,
    POPUP_LIVE_SCROLL_HEIGHT,
    POPUP_LIVE_SCROLL_WIDTH,
    POPUP_LIVE_WIDTH,
    POPUP_SCROLL_HEIGHT,
    POPUP_SCROLL_WIDTH,
    POPUP_WIDTH,
    PREVIEW_DEFAULT_HEIGHT,
    PREVIEW_DEFAULT_WIDTH,
    PREVIEW_MAX_HEIGHT,
    PREVIEW_MAX_WIDTH,
    QSS,
    ROOT_HEIGHT,
    ROOT_WIDTH,
    THUMBNAIL_SIZE,
)
from modules.ui_components.widgets import (
    bgr_to_qpixmap as _bgr_to_qpixmap,
    fit_image_to_size,
    pil_to_qpixmap as _pil_to_qpixmap,
    render_image_preview,
    render_video_preview,
)
from modules.utilities import has_image_extension
from modules.video_capture import CameraIndex, VideoCapturer, get_windows_cameras

# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional[MainWindow] = None
_PREVIEW: Optional[PreviewWindow] = None
_WEBCAM_PREVIEW: Optional[WebcamPreviewWindow] = None
WORKER_SHUTDOWN_GRACE_MS = 30000
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
_MAPPER: Optional[MapperDialog] = None
_LIVE_MAPPER: Optional[LiveMapperDialog] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None

_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

_IMAGE_FILE_FILTER = (
    "Images (" + " ".join(f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS) + ")"
)
_MEDIA_FILE_FILTER = (
    "Media ("
    + " ".join(f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS))
    + ")"
)
_VIDEO_FILE_FILTER = (
    "Videos (" + " ".join(f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS) + ")"
)


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    from modules.predicter import predict_frame, predict_image, predict_video

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


def get_available_cameras() -> Tuple[List[CameraIndex], List[str]]:
    if platform.system() == "Windows":
        return get_windows_cameras()
    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    indices: List[CameraIndex] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
        get_frame_processors_modules(modules.globals.frame_processors)


def _open_webcam_preview(camera_index: CameraIndex) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    _WEBCAM_PREVIEW.show()


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: CameraIndex, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility."""

    def __init__(self, app: QApplication, main_window: MainWindow):
        self._app = app
        self._main = main_window

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    _APP = QApplication.instance() or QApplication(sys.argv)
    _APP.setStyle("Fusion")
    _APP.setStyleSheet(QSS)

    _BRIDGE = _UIBridge()

    def _destroy_with_cleanup(*args, **kwargs):
        _close_live_windows()
        return destroy(*args, **kwargs)

    _MAIN = MainWindow(start, _destroy_with_cleanup)
    _PREVIEW = PreviewWindow()
    _BRIDGE.statusChanged.connect(_MAIN.set_status)
    return _Window(_APP, _MAIN)


__all__ = [
    "ASYNC_SWAP_FACE_LOSS_GRACE_S",
    "LiveMapperDialog",
    "MAPPER_PREVIEW_SIZE",
    "MainWindow",
    "MapperDialog",
    "POPUP_HEIGHT",
    "POPUP_LIVE_HEIGHT",
    "POPUP_LIVE_SCROLL_HEIGHT",
    "POPUP_LIVE_SCROLL_WIDTH",
    "POPUP_LIVE_WIDTH",
    "POPUP_SCROLL_HEIGHT",
    "POPUP_SCROLL_WIDTH",
    "POPUP_WIDTH",
    "PREVIEW_DEFAULT_HEIGHT",
    "PREVIEW_DEFAULT_WIDTH",
    "PREVIEW_MAX_HEIGHT",
    "PREVIEW_MAX_WIDTH",
    "PreviewWindow",
    "QSS",
    "ROOT_HEIGHT",
    "ROOT_WIDTH",
    "THUMBNAIL_SIZE",
    "VideoCapturer",
    "WORKER_SHUTDOWN_GRACE_MS",
    "WebcamPreviewWindow",
    "_CaptureWorker",
    "_ProcessingWorker",
    "_bgr_to_qpixmap",
    "_pil_to_qpixmap",
    "check_and_ignore_nsfw",
    "close_mapper_window",
    "fit_image_to_size",
    "get_available_cameras",
    "init",
    "load_switch_states",
    "render_image_preview",
    "render_video_preview",
    "save_switch_states",
    "update_status",
]
