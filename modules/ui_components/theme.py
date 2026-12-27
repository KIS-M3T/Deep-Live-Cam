"""Theme stylesheet and layout dimension constants for the PySide6 UI."""

from __future__ import annotations

from typing import Tuple

ROOT_HEIGHT: int = 810
ROOT_WIDTH: int = 500

PREVIEW_MAX_HEIGHT: int = 700
PREVIEW_MAX_WIDTH: int = 1200
PREVIEW_DEFAULT_WIDTH: int = 640
PREVIEW_DEFAULT_HEIGHT: int = 360

POPUP_WIDTH: int = 750
POPUP_HEIGHT: int = 810
POPUP_SCROLL_WIDTH: int = 720
POPUP_SCROLL_HEIGHT: int = 700

POPUP_LIVE_WIDTH: int = 900
POPUP_LIVE_HEIGHT: int = 820
POPUP_LIVE_SCROLL_WIDTH: int = 870
POPUP_LIVE_SCROLL_HEIGHT: int = 700

MAPPER_PREVIEW_SIZE: int = 100
THUMBNAIL_SIZE: Tuple[int, int] = (640, 640)

QSS: str = """
QWidget {
    color: #e4e4ef;
    font-family: "Segoe UI", "Noto Sans", Arial, sans-serif;
    font-size: 12px;
}
QMainWindow, QDialog, QWidget#simple, QWidget#mapper, QScrollArea, QStatusBar, QWidget#preview {
    background-color: #1e1e2e;
}
QGroupBox {
    border: 1px solid #3a3a52;
    border-radius: 6px;
    margin-top: 9px;
    padding-top: 4px;
    color: #7a9fff;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 5px;
    color: #91afff;
}
QPushButton, QComboBox, QComboBox QAbstractItemView, QToolTip {
    background-color: #242438;
    selection-background-color: #364a82;
    border: 1px solid #3a3a52;
    border-radius: 4px;
    padding: 4px 8px;
}
QPushButton, QComboBox { min-height: 20px; }
QPushButton:hover, QComboBox:hover { border-color: #5a5a7a; background-color: #2e2e42; }
QPushButton:focus, QComboBox:focus, QSlider:focus { border: 1px solid #7a9fff; }
QPushButton:pressed { background-color: #364a82; }
QPushButton#primary { background-color: #4caf50; color: #101b11; font-weight: bold; }
QPushButton#primary:hover { background-color: #66c66a; }
QPushButton#primary:pressed { background-color: #409a44; }
QPushButton#exit { background: transparent; border: none; color: #b7bdd6; padding: 0 6px; }
QPushButton#exit:hover { color: #ffaaa5; background: #392735; }
QPushButton#icon { font-size: 17px; padding: 0; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled {
    color: #a5aac0;
    background: #2e2e42;
}
QCheckBox { spacing: 7px; color: #eef2ff; }
QCheckBox::indicator { width: 16px; height: 16px; }
QCheckBox::indicator:unchecked {
    width: 14px; height: 14px;
    background: #1b2030;
    border: 1px solid #acc2ff;
    border-radius: 2px;
}
QCheckBox::indicator:unchecked:hover { background: #364a82; }
QSlider:horizontal { min-height: 18px; border: 1px solid transparent; }
QSlider::groove:horizontal { height: 4px; background: #3a3a52; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #7a9fff;
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
QSlider::sub-page:horizontal { background: #7a9fff; border-radius: 2px; }
QLabel#imageDrop, QLabel#mappedFace {
    background: #242438;
    border: 1px solid #3a3a52;
    border-radius: 8px;
    color: #b7bdd6;
    padding: 0;
}
QLabel#value { color: #acc2ff; }
QLabel#linkLabel { color: #7a9fff; }
QStatusBar { border-top: 1px solid #3a3a52; }
QStatusBar::item, QScrollArea { border: none; }
QScrollBar:vertical { background: #1e1e2e; width: 8px; }
QScrollBar::handle:vertical { background: #50506d; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
