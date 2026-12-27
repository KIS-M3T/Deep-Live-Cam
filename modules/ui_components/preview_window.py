"""Still-image and video scrubber preview window."""

from __future__ import annotations

import cv2
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QLabel, QSizePolicy, QSlider, QVBoxLayout, QWidget

import modules.globals
from modules.capturer import get_video_frame, get_video_frame_total
from modules.ui_components.theme import (
    PREVIEW_DEFAULT_HEIGHT,
    PREVIEW_DEFAULT_WIDTH,
    PREVIEW_MAX_HEIGHT,
    PREVIEW_MAX_WIDTH,
)
from modules.ui_components.widgets import bgr_to_qpixmap
from modules.utilities import is_image, is_video


def _ui():
    import modules.ui as ui_mod

    return ui_mod


class PreviewWindow(QWidget):
    """Displays a processed still image or scrubbed video frame."""

    def __init__(self):
        super().__init__()
        ui_mod = _ui()
        self.setObjectName("preview")
        self.setWindowTitle(ui_mod._("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)
        self.refresh_timer = QTimer(self, interval=150, singleShot=True)
        self.refresh_timer.timeout.connect(self._refresh_visible_frame)

    def _refresh_visible_frame(self) -> None:
        if self.isVisible():
            self.refresh_frame(self._slider.value())

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        ui_mod = _ui()
        self.refresh_timer.stop()
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        ui_mod.update_status("Processing...")
        if is_image(modules.globals.target_path):
            temp_frame = ui_mod.imread_unicode(modules.globals.target_path)
        else:
            temp_frame = get_video_frame(modules.globals.target_path, frame_number + 1)
        if temp_frame is None:
            ui_mod.update_status("Could not read target frame")
            return
        if modules.globals.nsfw_filter and ui_mod.check_and_ignore_nsfw(temp_frame):
            return
        source_frame = ui_mod.imread_unicode(modules.globals.source_path)
        if source_frame is None:
            ui_mod.update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        for fp in ui_mod.get_frame_processors_modules(modules.globals.frame_processors):
            temp_frame = fp.process_frame(ui_mod.get_one_face(source_frame), temp_frame)
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(bgr_to_qpixmap(temp_frame))
        ui_mod.update_status("Processing succeed!")
