"""Main application window for Deep-Live-Cam."""

from __future__ import annotations

import os
import tempfile
from typing import Callable

import cv2
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QMainWindow, QScrollArea, QVBoxLayout, QWidget

import modules.globals
import modules.metadata
from modules.face_analyser import (
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    reset_face_analyser,
)
from modules.ui_components.grading_card import build_color_grading_card
from modules.ui_components.panels import (
    attach_status_bar,
    build_action_card,
    build_camera_card,
    build_enhancer_card,
    build_image_row,
    build_masking_card,
    build_swapper_card,
)
from modules.ui_components.theme import ROOT_HEIGHT, ROOT_WIDTH, THUMBNAIL_SIZE
from modules.ui_components.widgets import render_image_preview, render_video_preview
from modules.utilities import is_image, is_video


def _ui():
    import modules.ui as ui_mod

    return ui_mod


class MainWindow(QMainWindow):
    """Primary Simple-view window hosting media selectors, controls, and Live launcher."""

    def __init__(self, start_cb: Callable, destroy_cb: Callable):
        super().__init__()
        ui_mod = _ui()
        ui_mod.load_switch_states()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb

        self.setWindowTitle(
            f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
        )
        self.setMinimumSize(420, 420)
        self.resize(ROOT_WIDTH, min(ROOT_HEIGHT, self.screen().availableGeometry().height() - 64))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        root = QWidget()
        root.setObjectName("simple")
        scroll.setWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        layout.addLayout(build_image_row(self, ui_mod), 1)
        layout.addWidget(build_swapper_card(self, ui_mod))
        layout.addWidget(build_enhancer_card(self, ui_mod))
        layout.addWidget(build_masking_card(self, ui_mod))
        layout.addWidget(build_color_grading_card(self, ui_mod))
        layout.addWidget(build_action_card(self, ui_mod))
        layout.addWidget(build_camera_card(self, ui_mod))
        attach_status_bar(self, ui_mod)

    def _style_opacity(self, percent: int) -> None:
        color = QColor.fromHsv(round(122 * percent / 100), 145, 207).name()
        self.s_transparency.setStyleSheet(
            f"QSlider::handle:horizontal, QSlider::sub-page:horizontal {{ background: {color}; }}"
        )

    def _refresh_cameras(self) -> None:
        ui_mod = _ui()
        previous = self.cb_camera.currentText()
        self._camera_indices, names = ui_mod.get_available_cameras()
        self.cb_camera.clear()
        self.cb_camera.addItems(names if self._camera_indices else [ui_mod._("No cameras found")])
        self.cb_camera.setCurrentText(previous)
        self.cb_camera.setEnabled(bool(self._camera_indices))
        self.btn_live.setEnabled(bool(self._camera_indices))

    def _on_resolution_change(self, idx: int) -> None:
        ui_mod = _ui()
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            ui_mod.save_switch_states()
            ui_mod.update_status(
                ui_mod._("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        ui_mod = _ui()
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            ui_mod.save_switch_states()
            ui_mod.update_status(
                ui_mod._("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    def set_status(self, text: str) -> None:
        self.statusBar().showMessage(text)
        self.statusBar().setToolTip(text)

    def _on_select_source(self) -> None:
        ui_mod = _ui()
        path, _filter = QFileDialog.getOpenFileName(
            self,
            ui_mod._("Select a source image"),
            ui_mod._RECENT_SOURCE_DIR or "",
            ui_mod._IMAGE_FILE_FILTER,
        )
        if path:
            self._load_source(path)

    def _load_source(self, path: str) -> None:
        ui_mod = _ui()
        try:
            pixmap = render_image_preview(path, THUMBNAIL_SIZE)
        except (OSError, ValueError):
            self.set_status(ui_mod._("Could not read source image"))
            return
        if ui_mod._PREVIEW is not None:
            ui_mod._PREVIEW.hide()
        modules.globals.source_path = path
        ui_mod._RECENT_SOURCE_DIR = os.path.dirname(path)
        self.source_label.setPixmap(pixmap)

    def _on_select_target(self) -> None:
        ui_mod = _ui()
        path, _filter = QFileDialog.getOpenFileName(
            self,
            ui_mod._("Select a target image or video"),
            ui_mod._RECENT_TARGET_DIR or "",
            ui_mod._MEDIA_FILE_FILTER,
        )
        if path:
            self._load_target(path)

    def _load_target(self, path: str) -> None:
        ui_mod = _ui()
        try:
            render = render_video_preview if is_video(path) else render_image_preview
            pixmap = render(path, THUMBNAIL_SIZE)
        except (OSError, ValueError, cv2.error):
            pixmap = None
        if pixmap is None:
            self.set_status(ui_mod._("Could not read target image or video"))
            return
        if ui_mod._PREVIEW is not None:
            ui_mod._PREVIEW.hide()
        modules.globals.target_path = path
        ui_mod._RECENT_TARGET_DIR = os.path.dirname(path)
        self.target_label.setPixmap(pixmap)

    def _on_random_face(self) -> None:
        ui_mod = _ui()
        if ui_mod._PREVIEW is not None:
            ui_mod._PREVIEW.hide()
        try:
            response = ui_mod.requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            try:
                with open(staging_path, "wb") as handle:
                    handle.write(response.content)
                pixmap = render_image_preview(staging_path, THUMBNAIL_SIZE)
                if ui_mod.imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        ui_mod = _ui()
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        ui_mod._RECENT_SOURCE_DIR = os.path.dirname(tp)
        ui_mod._RECENT_TARGET_DIR = os.path.dirname(sp)
        if ui_mod._PREVIEW is not None:
            ui_mod._PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, THUMBNAIL_SIZE))
        self.target_label.setPixmap(render_image_preview(sp, THUMBNAIL_SIZE))

    def _on_map_faces_toggled(self, value: bool) -> None:
        ui_mod = _ui()
        modules.globals.map_faces = value
        ui_mod.save_switch_states()
        if not value:
            ui_mod.close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        ui_mod = _ui()
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
            "CodeFormer": "face_enhancer_codeformer",
        }
        for key in (
            "face_enhancer",
            "face_enhancer_gpen256",
            "face_enhancer_gpen512",
            "face_enhancer_codeformer",
        ):
            ui_mod._update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            ui_mod._update_tumbler(selected, True)
        ui_mod.save_switch_states()

    def _on_swapper_model_change(self, idx: int) -> None:
        key = self.cb_swapper_model.itemData(idx)
        if not key:
            return
        from modules.processors.frame.face_swapper import reset_face_swapper

        modules.globals.swapper_model = str(key)
        reset_face_swapper()
        _ui().save_switch_states()
        _ui().update_status(f"Swapper model set to {key} (reloads on next swap)")

    def _on_transparency_change(self, value: float) -> None:
        ui_mod = _ui()
        modules.globals.opacity = value
        pct = round(value * 100)
        if pct == 0:
            ui_mod.update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            modules.globals.face_swapper_enabled = True
            ui_mod.update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            ui_mod.update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        _ui().update_status(f"Sharpness set to {value:.1f}")

    def _on_reset_color_grading(self) -> None:
        modules.globals.color_brightness = 0.0
        modules.globals.color_contrast = 1.0
        modules.globals.color_gamma = 1.0
        modules.globals.color_saturation = 1.0
        modules.globals.color_temperature = 0.0
        modules.globals.color_match_strength = 0.0
        self.s_brightness.setValue(100)
        self.s_contrast.setValue(50)
        self.s_saturation.setValue(100)
        self.s_temperature.setValue(100)
        self.s_color_match.setValue(0)
        _ui().save_switch_states()
        _ui().update_status("Color grading reset.")

    def _on_preset_change(self, idx: int) -> None:
        key = self.cb_preset.itemData(idx)
        if not key:
            return
        from modules.presets import apply_preset

        preset = apply_preset(key)
        self.sw_poisson.setChecked(bool(modules.globals.poisson_blend))
        self.sw_async_swap.setChecked(bool(modules.globals.live_async_swap))
        self.sw_show_fps.setChecked(bool(modules.globals.show_fps))
        self.s_sharpness.setValue(round(float(modules.globals.sharpness) * 10))
        res_idx = next(
            (i for i, (_, wh) in enumerate(self._resolution_options) if wh == tuple(modules.globals.capture_resolution)),
            -1,
        )
        if res_idx >= 0:
            self.cb_resolution.setCurrentIndex(res_idx)
        if modules.globals.det_size in self._det_size_options:
            self.cb_det_size.setCurrentIndex(self._det_size_options.index(modules.globals.det_size))
        enh = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            enh = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            enh = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            enh = "GPEN-256"
        elif modules.globals.fp_ui.get("face_enhancer_codeformer", False):
            enh = "CodeFormer"
        self.cb_enhancer.setCurrentText(enh)
        _ui().save_switch_states()
        _ui().update_status(f"Preset applied: {preset.label}")

    def _on_forehead_change(self, percent: int) -> None:
        modules.globals.forehead_height = (100 - percent) / 100
        if not self.s_forehead.isSliderDown():
            _ui().save_switch_states()

    def _schedule_preview(self) -> None:
        preview = _ui()._PREVIEW
        if preview is not None and preview.isVisible():
            preview.refresh_timer.start()

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False
        self._schedule_preview()

    def _on_start(self) -> None:
        ui_mod = _ui()
        if ui_mod._MAPPER is not None and ui_mod._MAPPER.isVisible():
            ui_mod.update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                ui_mod.update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                ui_mod.update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                ui_mod._open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                ui_mod.update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        ui_mod = _ui()
        if is_image(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self,
                ui_mod._("save image output file"),
                os.path.join(ui_mod._RECENT_OUTPUT_DIR or "", "output.png"),
                ui_mod._IMAGE_FILE_FILTER,
            )
        elif is_video(modules.globals.target_path):
            path, _f = QFileDialog.getSaveFileName(
                self,
                ui_mod._("save video output file"),
                os.path.join(ui_mod._RECENT_OUTPUT_DIR or "", "output.mp4"),
                ui_mod._VIDEO_FILE_FILTER,
            )
        else:
            return
        if path:
            modules.globals.output_path = path
            ui_mod._RECENT_OUTPUT_DIR = os.path.dirname(path)
            self._start_cb()

    def _on_toggle_preview(self) -> None:
        preview = _ui()._PREVIEW
        if preview is None:
            return
        if preview.isVisible():
            preview.hide()
        elif modules.globals.source_path and modules.globals.target_path:
            preview.init_for_target()
            preview.refresh_frame(0)
            preview.show()

    def _on_live(self) -> None:
        ui_mod = _ui()
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            ui_mod.update_status("No camera available")
            return
        camera_index = self._camera_indices[idx]
        if ui_mod._LIVE_MAPPER is not None and ui_mod._LIVE_MAPPER.isVisible():
            ui_mod.update_status("Source x Target Mapper is already open.")
            ui_mod._LIVE_MAPPER.raise_()
            return
        if not modules.globals.map_faces:
            if modules.globals.source_path is None:
                ui_mod.update_status("Please select a source image first")
                return
            from modules.face_analyser import get_face_analyser
            from modules.processors.frame.face_swapper import get_face_swapper

            get_face_analyser()
            get_face_swapper()
            ui_mod._open_webcam_preview(camera_index)
        else:
            modules.globals.source_target_map = []
            ui_mod._open_live_mapper_dialog(camera_index, modules.globals.source_target_map)

    def closeEvent(self, event) -> None:
        self._destroy_cb()
        event.accept()
