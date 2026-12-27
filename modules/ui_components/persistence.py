"""JSON persistence for UI switch states backed by ``ConfigStore``."""

from __future__ import annotations

import json

from modules.config import get_config_store

DEFAULT_STATE_FILE = "switch_states.json"


def save_switch_states(path: str = DEFAULT_STATE_FILE) -> None:
    """Persist user-facing UI toggles and camera settings to disk."""
    state = get_config_store().to_persisted_dict()
    try:
        with open(path, "w") as handle:
            json.dump(state, handle)
    except OSError:
        pass


def load_switch_states(path: str = DEFAULT_STATE_FILE) -> None:
    """Load persisted UI settings from disk into the global ``ConfigStore``."""
    try:
        with open(path, "r") as handle:
            state = json.load(handle)
        if isinstance(state, dict):
            get_config_store().apply_persisted_dict(state)
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass
