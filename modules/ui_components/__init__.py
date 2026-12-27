"""Modular PySide6 UI components for Deep-Live-Cam."""

from modules.ui_components.persistence import load_switch_states, save_switch_states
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

__all__ = [
    "MAPPER_PREVIEW_SIZE",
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
    "QSS",
    "ROOT_HEIGHT",
    "ROOT_WIDTH",
    "THUMBNAIL_SIZE",
    "load_switch_states",
    "save_switch_states",
]
