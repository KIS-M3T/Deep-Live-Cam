"""Card-building helpers for ``MainWindow``."""

from __future__ import annotations

import webbrowser
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

import modules.globals
from modules.ui_components.widgets import (
    _ComboBox,
    _MediaGroup,
    _MediaLabel,
    _Slider,
    _Switch,
)


def make_switch(ui_mod: Any, field: str, label: str, tip: str) -> _Switch:
    switch = _Switch(ui_mod._(label), getattr(modules.globals, field), ui_mod._(tip))

    def apply(checked: bool) -> None:
        setattr(modules.globals, field, checked)
        ui_mod.save_switch_states()

    switch.toggled.connect(apply)
    return switch


def add_slider(
    window: Any,
    ui_mod: Any,
    layout: QVBoxLayout,
    title: str,
    maximum: int,
    initial: int,
    change: Any,
    tip: str,
    display: Any = lambda n: f"{n}%",
) -> _Slider:
    _ = ui_mod._
    row = QHBoxLayout()
    label = QLabel(_(title))
    label.setMinimumWidth(85)
    slider = _Slider(Qt.Orientation.Horizontal)
    label.setToolTip(_(tip))
    slider.setRange(0, maximum)
    slider.setValue(initial)
    slider.setAccessibleName(_(title))
    slider.setToolTip(_(tip))
    value = QLabel(display(initial))
    value.setObjectName("value")
    value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    value.setFixedWidth(40)
    slider.valueChanged.connect(lambda n: value.setText(display(n)))
    slider.valueChanged.connect(change)
    slider.valueChanged.connect(window._schedule_preview)
    row.addWidget(label)
    row.addWidget(slider, 1)
    row.addWidget(value)
    layout.addLayout(row)
    return slider


def build_image_row(window: Any, ui_mod: Any) -> QHBoxLayout:
    _ = ui_mod._
    row = QHBoxLayout()
    row.setSpacing(6)

    def panel(title, placeholder, button_text, select, load, allow_video=False):
        group = _MediaGroup(_(title), allow_video)
        group.dropped.connect(load)
        layout = QVBoxLayout(group)
        label = _MediaLabel(_(placeholder), allow_video)
        layout.addWidget(label, 1)
        buttons = QHBoxLayout()
        button = QPushButton(_(button_text))
        button.clicked.connect(select)
        buttons.addWidget(button, 1)
        layout.addLayout(buttons)
        return group, label, button, buttons

    source, window.source_label, window.btn_select_source, buttons = panel(
        "Source Face",
        "Drop a face image",
        "Select a face",
        window._on_select_source,
        window._load_source,
    )
    window.btn_select_source.setToolTip(_("Choose the source face image to swap onto the target"))
    window.btn_random_face = QPushButton("✨")
    window.btn_random_face.setObjectName("icon")
    window.btn_random_face.setFixedSize(40, 30)
    window.btn_random_face.setToolTip(_("Get a random face from thispersondoesnotexist.com"))
    window.btn_random_face.clicked.connect(window._on_random_face)
    buttons.addWidget(window.btn_random_face)

    window.btn_swap = QPushButton("↔")
    window.btn_swap.setObjectName("icon")
    window.btn_swap.setFixedSize(36, 30)
    window.btn_swap.setToolTip(_("Swap source and target images"))
    window.btn_swap.clicked.connect(window._on_swap_paths)

    target, window.target_label, window.btn_select_target, _buttons = panel(
        "Target Face",
        "Drop an image or video",
        "Select a target",
        window._on_select_target,
        window._load_target,
        allow_video=True,
    )
    window.btn_select_target.setToolTip(_("Choose the target image or video to apply face swap to"))
    row.addWidget(source, 1)
    row.addWidget(window.btn_swap)
    row.addWidget(target, 1)
    return row


def build_swapper_card(window: Any, ui_mod: Any) -> QGroupBox:
    _ = ui_mod._
    card = QGroupBox(_("Face Swapper"))
    layout = QVBoxLayout(card)
    grid = QGridLayout()
    grid.setVerticalSpacing(5)
    layout.addLayout(grid)

    window.sw_map_faces = _Switch(
        _("Map faces"),
        modules.globals.map_faces,
        _("Manually assign which source face maps to which target face"),
    )
    window.sw_map_faces.toggled.connect(window._on_map_faces_toggled)
    window.sw_many_faces = make_switch(
        ui_mod, "many_faces", "Many faces", "Swap every detected face, not just the primary one"
    )
    window.sw_poisson = make_switch(
        ui_mod, "poisson_blend", "Poisson Blend", "Blend face edges smoothly using Poisson blending"
    )
    window.sw_color_fix = make_switch(
        ui_mod, "color_correction", "Fix Blueish Cam", "Fix blue/green color cast from some webcams"
    )
    for i, widget in enumerate(
        (window.sw_map_faces, window.sw_many_faces, window.sw_poisson, window.sw_color_fix)
    ):
        grid.addWidget(widget, i // 2, i % 2)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)

    window.s_transparency = add_slider(
        window,
        ui_mod,
        layout,
        "Opacity",
        100,
        round(modules.globals.opacity * 100),
        lambda n: window._on_transparency_change(n / 100),
        "Blend between original and swapped face (0% = original, 100% = fully swapped)",
    )
    window.s_transparency.valueChanged.connect(window._style_opacity)
    window._style_opacity(window.s_transparency.value())
    window.s_sharpness = add_slider(
        window,
        ui_mod,
        layout,
        "Sharpness",
        50,
        round(modules.globals.sharpness * 10),
        lambda n: window._on_sharpness_change(n / 10),
        "Sharpen the enhanced face output",
        display=lambda n: f"{n / 10:.1f}",
    )
    from modules.processors.frame.swapper.registry import DEFAULT_SWAPPER_REGISTRY

    model_row = QHBoxLayout()
    model_lbl = QLabel(_("Model"))
    model_lbl.setMinimumWidth(85)
    window.cb_swapper_model = _ComboBox()
    window.cb_swapper_model.addItem(_("Auto (Recommended)"), "auto")
    for spec in DEFAULT_SWAPPER_REGISTRY.list_specs():
        window.cb_swapper_model.addItem(_(spec.label), spec.key)
    cur_model = str(getattr(modules.globals, "swapper_model", "auto") or "auto")
    m_idx = window.cb_swapper_model.findData(cur_model)
    window.cb_swapper_model.setCurrentIndex(max(0, m_idx))
    window.cb_swapper_model.currentIndexChanged.connect(window._on_swapper_model_change)
    window.cb_swapper_model.setToolTip(
        _("Select face swapper architecture (falls back to INSwapper 128 if missing)")
    )
    model_row.addWidget(model_lbl)
    model_row.addWidget(window.cb_swapper_model, 1)
    layout.addLayout(model_row)
    return card


def build_enhancer_card(window: Any, ui_mod: Any) -> QGroupBox:
    _ = ui_mod._
    card = QGroupBox(_("Face Enhancer"))
    outer = QVBoxLayout(card)
    layout = QHBoxLayout()
    label = QLabel(_("Model"))
    label.setMinimumWidth(85)
    layout.addWidget(label)
    window.cb_enhancer = _ComboBox()
    label.setBuddy(window.cb_enhancer)
    window.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256", "CodeFormer"])
    initial = "None"
    if modules.globals.fp_ui.get("face_enhancer", False):
        initial = "GFPGAN"
    elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
        initial = "GPEN-512"
    elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
        initial = "GPEN-256"
    elif modules.globals.fp_ui.get("face_enhancer_codeformer", False):
        initial = "CodeFormer"
    window.cb_enhancer.setCurrentText(initial)
    window.cb_enhancer.currentTextChanged.connect(window._on_enhancer_change)
    window.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
    layout.addWidget(window.cb_enhancer, 1)
    outer.addLayout(layout)
    window.s_enhancer_blend = add_slider(
        window,
        ui_mod,
        outer,
        "Blend",
        100,
        round(float(getattr(modules.globals, "enhancer_blend", 1.0)) * 100),
        lambda n: setattr(modules.globals, "enhancer_blend", n / 100.0),
        "Blend strength between unenhanced and restored face",
    )
    window.s_enhancer_blend.sliderReleased.connect(lambda: ui_mod.save_switch_states())
    return card


def build_masking_card(window: Any, ui_mod: Any) -> QGroupBox:
    _ = ui_mod._
    card = QGroupBox(_("Face Masking"))
    layout = QVBoxLayout(card)
    window.s_mouth = add_slider(
        window,
        ui_mod,
        layout,
        "Mouth Mask",
        100,
        0,
        window._on_mouth_mask_change,
        "0 = use swapped mouth, 100 = expose original mouth to chin area",
    )
    window.s_mouth.sliderPressed.connect(window._on_mouth_mask_pressed)
    window.s_mouth.sliderReleased.connect(window._on_mouth_mask_released)
    window.s_forehead = add_slider(
        window,
        ui_mod,
        layout,
        "Forehead",
        100,
        round(100 * (1 - modules.globals.forehead_height)),
        window._on_forehead_change,
        "Move right to keep more of the original hairline and forehead.",
    )
    window.s_forehead.sliderReleased.connect(lambda: ui_mod.save_switch_states())
    window.sw_occlusion_mask = make_switch(
        ui_mod,
        "occlusion_mask",
        "Occlusion Mask (XSeg / BiSeNet)",
        "Keep hands, glasses, microphones, and hair in front of the swapped face when an ONNX parser model is installed",
    )
    layout.addWidget(window.sw_occlusion_mask)
    return card


def build_action_card(window: Any, ui_mod: Any) -> QGroupBox:
    _ = ui_mod._
    card = QGroupBox(_("Video Swapping"))
    layout = QVBoxLayout(card)
    options = QHBoxLayout()
    window.sw_keep_fps = make_switch(
        ui_mod, "keep_fps", "Keep fps", "Output video keeps the original frame rate"
    )
    window.sw_keep_audio = make_switch(
        ui_mod, "keep_audio", "Keep audio", "Copy the audio track to the output"
    )
    window.sw_keep_frames = make_switch(
        ui_mod, "keep_frames", "Keep frames", "Keep extracted frames after processing"
    )
    for option in (window.sw_keep_fps, window.sw_keep_audio, window.sw_keep_frames):
        options.addWidget(option, 1)
    layout.addLayout(options)
    row = QHBoxLayout()
    layout.addLayout(row)
    window.btn_start = QPushButton(_("Start"))
    window.btn_start.setObjectName("primary")
    window.btn_start.setToolTip(_("Begin processing the target image/video with selected face"))
    window.btn_start.clicked.connect(window._on_start)

    window.btn_preview = QPushButton(_("Preview"))
    window.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
    window.btn_preview.clicked.connect(window._on_toggle_preview)

    row.addWidget(window.btn_start, 1)
    row.addWidget(window.btn_preview, 1)
    return card


def build_camera_card(window: Any, ui_mod: Any) -> QGroupBox:
    _ = ui_mod._
    card = QGroupBox(_("Live Settings"))
    grid = QGridLayout(card)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(6)

    window.cb_camera = _ComboBox()
    window.cb_camera.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    window.cb_camera.setToolTip(_("Select which camera to use for live mode"))
    grid.addWidget(window.cb_camera, 0, 0, 1, 4)

    window.btn_refresh = QPushButton("⟳")
    window.btn_refresh.setObjectName("icon")
    window.btn_refresh.setFixedSize(32, 30)
    window.btn_refresh.setToolTip(_("Refresh cameras"))
    window.btn_refresh.clicked.connect(window._refresh_cameras)
    grid.addWidget(window.btn_refresh, 0, 4, alignment=Qt.AlignmentFlag.AlignRight)

    window.btn_live = QPushButton(_("Live"))
    window.btn_live.setObjectName("primary")
    window.btn_live.setToolTip(_("Start real-time face swap using webcam"))
    window.btn_live.clicked.connect(window._on_live)
    window._refresh_cameras()

    grid.addWidget(QLabel(_("Resolution:")), 1, 0)
    window.cb_resolution = _ComboBox()
    window._resolution_options = [
        ("640 x 480", (640, 480)),
        ("960 x 540 (qHD)", (960, 540)),
        ("1280 x 720 (HD)", (1280, 720)),
        ("1920 x 1080 (FHD)", (1920, 1080)),
    ]
    for label, _wh in window._resolution_options:
        window.cb_resolution.addItem(label)
    cur = tuple(modules.globals.capture_resolution)
    idx = next((i for i, (_, wh) in enumerate(window._resolution_options) if wh == cur), 0)
    window.cb_resolution.setCurrentIndex(idx)
    window.cb_resolution.currentIndexChanged.connect(window._on_resolution_change)
    window.cb_resolution.setToolTip(_(
        "Requested webcam resolution. Applies on next Live start. "
        "640x480 is native on virtually every webcam and the safest 30fps choice."
    ))
    grid.addWidget(window.cb_resolution, 1, 1)

    grid.addWidget(QLabel(_("Det size:")), 1, 2)
    window.cb_det_size = _ComboBox()
    window._det_size_options = [160, 320, 640]
    for v in window._det_size_options:
        window.cb_det_size.addItem(f"{v} x {v}")
    cur_det = int(getattr(modules.globals, "det_size", modules.globals.DEFAULT_DET_SIZE))
    if cur_det not in window._det_size_options:
        cur_det = (
            modules.globals.DEFAULT_DET_SIZE
            if modules.globals.DEFAULT_DET_SIZE in window._det_size_options
            else window._det_size_options[-1]
        )
    window.cb_det_size.setCurrentIndex(window._det_size_options.index(cur_det))
    window.cb_det_size.currentIndexChanged.connect(window._on_det_size_change)
    window.cb_det_size.setToolTip(_(
        "Face detection input resolution. Lower = faster, less accurate at "
        "distance. Changes take effect on next face analyser init."
    ))
    grid.addWidget(window.cb_det_size, 1, 3, 1, 2)

    window.sw_async_swap = make_switch(
        ui_mod,
        "live_async_swap",
        "Async swap",
        "Run the swap model in the background so the live preview stays "
        "responsive when the model is slow. Single-face mode only.",
    )
    window.sw_show_fps = make_switch(ui_mod, "show_fps", "Show FPS", "Display the frame rate in Live")
    window.sw_virtual_cam = make_switch(
        ui_mod,
        "virtual_camera",
        "Virtual Cam",
        "Stream clean live output to a virtual webcam via pyvirtualcam (OBS/Unity/v4l2loopback)",
    )
    window.sw_telemetry = make_switch(
        ui_mod,
        "show_telemetry_hud",
        "Telemetry HUD",
        "Overlay real-time stage timings (detect/swap/enhance), RAM/VRAM and accelerator info",
    )
    toggles = QHBoxLayout()
    toggles.addWidget(window.sw_show_fps, 1)
    toggles.addWidget(window.sw_async_swap, 1)
    grid.addLayout(toggles, 2, 0, 1, 5)
    pro_toggles = QHBoxLayout()
    pro_toggles.addWidget(window.sw_virtual_cam, 1)
    pro_toggles.addWidget(window.sw_telemetry, 1)
    grid.addLayout(pro_toggles, 3, 0, 1, 5)

    from modules.presets import list_presets

    grid.addWidget(QLabel(_("Preset:")), 4, 0)
    window.cb_preset = _ComboBox()
    window.cb_preset.addItem(_("Custom"), None)
    for preset in list_presets():
        window.cb_preset.addItem(_(preset.label), preset.key)
    window.cb_preset.currentIndexChanged.connect(window._on_preset_change)
    window.cb_preset.setToolTip(_("Apply a tuned performance / quality profile"))
    grid.addWidget(window.cb_preset, 4, 1, 1, 4)

    grid.addWidget(window.btn_live, 5, 0, 1, 5)
    grid.setColumnStretch(1, 2)
    grid.setColumnStretch(3, 1)
    return card


def attach_status_bar(window: Any, ui_mod: Any) -> None:
    _ = ui_mod._
    window.statusBar().showMessage(_("Ready"))
    footer = QLabel("deeplivecam.net")
    footer.setObjectName("linkLabel")
    footer.setCursor(Qt.CursorShape.PointingHandCursor)
    footer.mousePressEvent = lambda _e: webbrowser.open("https://deeplivecam.net")
    window.statusBar().addPermanentWidget(footer)
    window.btn_destroy = QPushButton(_("Exit"))
    window.btn_destroy.setObjectName("exit")
    window.btn_destroy.setToolTip(_("Stop processing and close the application"))
    window.btn_destroy.clicked.connect(window.close)
    window.statusBar().addPermanentWidget(window.btn_destroy)
