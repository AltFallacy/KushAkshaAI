# SPDX-License-Identifier: Apache-2.0

"""Typed application settings with resilient JSON persistence."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from orangecv.core.types import SavePolicy

logger = logging.getLogger(__name__)

MAX_RECENT_WORKSPACES = 15
VALID_THEMES = ("dark", "light")


def default_settings_path() -> Path:
    """Return the platform-appropriate settings file path."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "kushaksha_ide" / "settings.json"


@dataclass(slots=True)
class AppSettings:
    """Global user preferences for KushakshaAI (zero optional dependencies)."""

    theme: str = "dark"
    active_python: str = ""
    hardware_poll_interval_ms: int = 1500
    enable_gpu_monitoring: bool = True
    autosave_enabled: bool = False
    confirm_discard: bool = True
    write_batch_phase1_to_disk: bool = False
    recent_workspaces: list[str] = field(default_factory=list)
    last_workspace: str | None = None
    sam3_checkpoint_path: str = ""
    yolo_default_device: str = "auto"

    def __post_init__(self) -> None:
        if self.theme not in VALID_THEMES:
            logger.warning("Unknown theme %r; falling back to 'dark'", self.theme)
            self.theme = "dark"
        self.hardware_poll_interval_ms = max(250, min(60_000, int(self.hardware_poll_interval_ms)))
        self.recent_workspaces = self._dedupe_recent(self.recent_workspaces)

    @staticmethod
    def _dedupe_recent(paths: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for raw in paths:
            cleaned = str(raw).strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            result.append(cleaned)
            if len(result) >= MAX_RECENT_WORKSPACES:
                break
        return result

    def save_policy(self) -> SavePolicy:
        return SavePolicy(
            autosave_enabled=self.autosave_enabled,
            confirm_discard=self.confirm_discard,
            write_batch_phase1_to_disk=self.write_batch_phase1_to_disk,
        )

    def add_recent_workspace(self, path: str | Path) -> None:
        resolved = str(Path(path).expanduser().resolve())
        self.recent_workspaces = self._dedupe_recent([resolved, *self.recent_workspaces])
        self.last_workspace = resolved

    def remove_recent_workspace(self, path: str | Path) -> None:
        target = str(Path(path).expanduser().resolve())
        self.recent_workspaces = [p for p in self.recent_workspaces if p != target]
        if self.last_workspace == target:
            self.last_workspace = self.recent_workspaces[0] if self.recent_workspaces else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        """Construct AppSettings defensively from arbitrary JSON data."""
        if not isinstance(data, dict):
            logger.warning("Settings root is not a JSON object; using defaults")
            return cls()

        def _int(key: str, default: int) -> int:
            try:
                return int(data.get(key, default))
            except (TypeError, ValueError):
                return default

        def _bool(key: str, default: bool) -> bool:
            val = data.get(key, default)
            return val if isinstance(val, bool) else default

        raw_recent = data.get("recent_workspaces", [])
        recent = [str(x) for x in raw_recent] if isinstance(raw_recent, list) else []
        last_ws = data.get("last_workspace")
        return cls(
            theme=str(data.get("theme", "dark")),
            active_python=str(data.get("active_python", "")),
            hardware_poll_interval_ms=_int("hardware_poll_interval_ms", 1500),
            enable_gpu_monitoring=_bool("enable_gpu_monitoring", True),
            autosave_enabled=_bool("autosave_enabled", False),
            confirm_discard=_bool("confirm_discard", True),
            write_batch_phase1_to_disk=_bool("write_batch_phase1_to_disk", False),
            recent_workspaces=recent,
            last_workspace=str(last_ws) if isinstance(last_ws, str) and last_ws else None,
            sam3_checkpoint_path=str(data.get("sam3_checkpoint_path", "")),
            yolo_default_device=str(data.get("yolo_default_device", "auto")),
        )


class SettingsStore:
    """Atomic JSON loader/saver for AppSettings with corruption recovery."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_settings_path()
        self.last_warning: str | None = None

    def load(self) -> AppSettings:
        self.last_warning = None
        if not self.path.exists():
            return AppSettings()
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            self.last_warning = (
                f"Settings file {self.path} could not be read ({exc}); defaults loaded."
            )
            logger.warning("%s", self.last_warning)
            return AppSettings()
        return AppSettings.from_dict(parsed)

    def save(self, settings: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(settings.to_dict(), indent=2) + "\n"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.path)
