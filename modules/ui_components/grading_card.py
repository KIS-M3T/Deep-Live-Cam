"""Color grading & LAB lighting match control card for ``MainWindow``."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QPushButton, QVBoxLayout

import modules.globals
from modules.ui_components.panels import add_slider


def build_color_grading_card(window: Any, ui_mod: Any) -> QGroupBox:
    """Build compact real-time color grading sliders with a Reset button."""
    _ = ui_mod._
    card = QGroupBox(_("Color Grading"))
    layout = QVBoxLayout(card)

    window.s_brightness = add_slider(
        window, ui_mod, layout, "Brightness", 200,
        round((float(modules.globals.color_brightness) + 1.0) * 100),
        lambda n: setattr(modules.globals, "color_brightness", (n - 100) / 100.0),
        "Adjust brightness (-100% darker to +100% brighter)",
        display=lambda n: f"{n - 100:+d}%",
    )
    window.s_contrast = add_slider(
        window, ui_mod, layout, "Contrast", 150,
        round((float(modules.globals.color_contrast) - 0.5) * 100),
        lambda n: setattr(modules.globals, "color_contrast", 0.5 + n / 100.0),
        "Adjust contrast (0.5x to 2.0x)",
        display=lambda n: f"{0.5 + n / 100.0:.2f}",
    )
    window.s_saturation = add_slider(
        window, ui_mod, layout, "Saturation", 200,
        round(float(modules.globals.color_saturation) * 100),
        lambda n: setattr(modules.globals, "color_saturation", n / 100.0),
        "Adjust saturation (0% grayscale to 200% vivid)",
    )
    window.s_temperature = add_slider(
        window, ui_mod, layout, "Temperature", 200,
        round((float(modules.globals.color_temperature) + 1.0) * 100),
        lambda n: setattr(modules.globals, "color_temperature", (n - 100) / 100.0),
        "Shift white balance (-100 cool blue to +100 warm amber)",
        display=lambda n: f"{n - 100:+d}",
    )
    window.s_color_match = add_slider(
        window, ui_mod, layout, "Color Match", 100,
        round(float(modules.globals.color_match_strength) * 100),
        lambda n: setattr(modules.globals, "color_match_strength", n / 100.0),
        "Blend swapped face toward target LAB lighting",
    )
    for slider in (
        window.s_brightness,
        window.s_contrast,
        window.s_saturation,
        window.s_temperature,
        window.s_color_match,
    ):
        slider.sliderReleased.connect(lambda: ui_mod.save_switch_states())

    row = QHBoxLayout()
    row.addStretch(1)
    window.btn_reset_grading = QPushButton(_("Reset Color"))
    window.btn_reset_grading.setToolTip(_("Reset all color grading sliders to neutral defaults"))
    window.btn_reset_grading.clicked.connect(window._on_reset_color_grading)
    row.addWidget(window.btn_reset_grading)
    layout.addLayout(row)
    return card
