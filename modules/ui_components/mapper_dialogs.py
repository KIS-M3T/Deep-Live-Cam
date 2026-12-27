"""Source x Target face mapping dialogs for file and live modes."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from modules.face_analyser import add_blank_map, has_valid_map, simplify_maps
from modules.gpu_processing import gpu_cvt_color
from modules.ui_components.theme import (
    MAPPER_PREVIEW_SIZE,
    POPUP_HEIGHT,
    POPUP_LIVE_HEIGHT,
    POPUP_LIVE_WIDTH,
    POPUP_WIDTH,
)
from modules.ui_components.widgets import pil_to_qpixmap
from modules.video_capture import CameraIndex


def _ui():
    import modules.ui as ui_mod

    return ui_mod


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    size = MAPPER_PREVIEW_SIZE - 6
    image = ImageOps.contain(Image.fromarray(rgb), (size, size), Image.LANCZOS)
    return pil_to_qpixmap(image)


def _mapped_face(item: dict, kind: str, row: int) -> QLabel:
    label = QLabel(f"{kind[0].upper()}-{row}")
    label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setObjectName("mappedFace")
    if kind in item:
        label.setPixmap(_make_thumb(item[kind]["cv2"]))
    return label


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        ui_mod = _ui()
        super().__init__(ui_mod._MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(ui_mod._("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, min(POPUP_HEIGHT, self.screen().availableGeometry().height() - 64))
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(ui_mod._("Submit"))
        btn_submit.setObjectName("primary")
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_ui()._(text))

    def _rebuild(self) -> None:
        ui_mod = _ui()
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(ui_mod._("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)
            grid.addWidget(_mapped_face(item, "source", row), row, 1)
            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)
            grid.addWidget(_mapped_face(item, "target", row), row, 3)
        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        ui_mod = _ui()
        path, _f = QFileDialog.getOpenFileName(
            self,
            ui_mod._("select an source image"),
            ui_mod._RECENT_SOURCE_DIR or "",
            ui_mod._IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = ui_mod.imread_unicode(path)
        face = ui_mod.get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min) : int(y_max), int(x_min) : int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _ui()._MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: CameraIndex, mapping: list):
        ui_mod = _ui()
        super().__init__(ui_mod._MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(ui_mod._("Source x Target Mapper"))
        self.resize(
            POPUP_LIVE_WIDTH,
            min(POPUP_LIVE_HEIGHT, self.screen().availableGeometry().height() - 64),
        )
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (ui_mod._("Add"), self._on_add),
            (ui_mod._("Clear"), self._on_clear),
            (ui_mod._("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            if slot == self._on_submit:
                b.setObjectName("primary")
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_ui()._(text))

    def _rebuild(self) -> None:
        ui_mod = _ui()
        body = QWidget()
        body.setObjectName("mapper")
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(ui_mod._("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)
            grid.addWidget(_mapped_face(item, "source", row), row, 1)
            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)
            btn_t = QPushButton(ui_mod._("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)
            grid.addWidget(_mapped_face(item, "target", row), row, 4)
        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        ui_mod = _ui()
        path, _f = QFileDialog.getOpenFileName(
            self,
            ui_mod._("select an source image"),
            ui_mod._RECENT_SOURCE_DIR or "",
            ui_mod._IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = ui_mod.imread_unicode(path)
        face = ui_mod.get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min) : int(y_max), int(x_min) : int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _ui()._open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")
