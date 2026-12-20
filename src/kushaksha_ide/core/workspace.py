# SPDX-License-Identifier: Apache-2.0

"""Project/workspace management decoupled from dataset taxonomy and DL backends."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .settings import AppSettings, SettingsStore

logger = logging.getLogger(__name__)

WORKSPACE_FILENAME = "kushaksha.workspace.json"
WORKSPACE_SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(slots=True)
class ProjectWorkspace:
    """Lightweight project metadata independent of any model or class taxonomy."""

    name: str
    root_path: Path
    description: str = ""
    python_interpreter: str = ""
    dataset_dir: str = ""
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    schema_version: int = WORKSPACE_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def manifest_path(self) -> Path:
        return self.root_path / WORKSPACE_FILENAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "python_interpreter": self.python_interpreter,
            "dataset_dir": self.dataset_dir,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], root_path: Path) -> ProjectWorkspace:
        if not isinstance(data, dict):
            raise ValueError("Workspace manifest root must be a JSON object")
        name = str(data.get("name", "")).strip() or root_path.name
        raw_meta = data.get("metadata", {})
        return cls(
            name=name,
            root_path=root_path,
            description=str(data.get("description", "")),
            python_interpreter=str(data.get("python_interpreter", "")),
            dataset_dir=str(data.get("dataset_dir", "")),
            created_at=str(data.get("created_at", _utc_now_iso())),
            updated_at=str(data.get("updated_at", _utc_now_iso())),
            schema_version=int(data.get("schema_version", WORKSPACE_SCHEMA_VERSION)),
            metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
        )


class ProjectManager:
    """Manages creating, opening, saving, and tracking recent workspaces."""

    def __init__(self, settings_store: SettingsStore, settings: AppSettings) -> None:
        self._settings_store = settings_store
        self._settings = settings
        self.current: ProjectWorkspace | None = None
        self._listeners: list[Callable[[ProjectWorkspace | None], None]] = []

    @property
    def active_root(self) -> Path | None:
        return self.current.root_path if self.current is not None else None

    def subscribe(self, callback: Callable[[ProjectWorkspace | None], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[ProjectWorkspace | None], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _notify_changed(self) -> None:
        for cb in list(self._listeners):
            cb(self.current)

    def restore_last_workspace(self) -> ProjectWorkspace | None:
        last = self._settings.last_workspace
        if not last or not Path(last).is_dir():
            return None
        try:
            return self.open(last)
        except (FileNotFoundError, ValueError, OSError) as exc:
            logger.warning("Could not restore last workspace %s: %s", last, exc)
            return None

    def create(
        self,
        root_dir: str | Path,
        name: str | None = None,
        *,
        description: str = "",
        python_interpreter: str = "",
        dataset_dir: str = "",
        create_subdirs: bool = True,
    ) -> ProjectWorkspace:
        root = Path(root_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if create_subdirs:
            for sub in ("datasets", "scripts", "runs"):
                (root / sub).mkdir(exist_ok=True)

        workspace = ProjectWorkspace(
            name=(name.strip() if name else "") or root.name,
            root_path=root,
            description=description,
            python_interpreter=python_interpreter,
            dataset_dir=dataset_dir,
        )
        self.save(workspace)
        self.current = workspace
        self._record_recent(root)
        self._notify_changed()
        return workspace

    def open(self, path: str | Path) -> ProjectWorkspace:
        target = Path(path).expanduser().resolve()
        root = target.parent if target.is_file() else target
        if not root.is_dir():
            raise FileNotFoundError(f"Workspace directory does not exist: {root}")

        manifest = root / WORKSPACE_FILENAME
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted workspace manifest {manifest}: {exc}") from exc
            workspace = ProjectWorkspace.from_dict(data, root_path=root)
        else:
            workspace = ProjectWorkspace(name=root.name, root_path=root)

        self.current = workspace
        self._record_recent(root)
        self._notify_changed()
        return workspace

    def save(self, workspace: ProjectWorkspace | None = None) -> Path:
        ws = workspace if workspace is not None else self.current
        if ws is None:
            raise RuntimeError("No active workspace to save")
        ws.updated_at = _utc_now_iso()
        ws.root_path.mkdir(parents=True, exist_ok=True)
        manifest = ws.manifest_path
        tmp = manifest.with_suffix(manifest.suffix + ".tmp")
        tmp.write_text(json.dumps(ws.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, manifest)
        return manifest

    def close(self) -> None:
        self.current = None
        self._notify_changed()

    def recent_workspaces(self) -> list[str]:
        return list(self._settings.recent_workspaces)

    def prune_missing_recent(self) -> list[str]:
        existing = [p for p in self._settings.recent_workspaces if Path(p).is_dir()]
        if existing != self._settings.recent_workspaces:
            self._settings.recent_workspaces = existing
            if self._settings.last_workspace not in existing:
                self._settings.last_workspace = existing[0] if existing else None
            self._settings_store.save(self._settings)
        return existing

    def _record_recent(self, root: Path) -> None:
        self._settings.add_recent_workspace(root)
        try:
            self._settings_store.save(self._settings)
        except OSError as exc:
            logger.warning("Failed to persist recent workspace list: %s", exc)
