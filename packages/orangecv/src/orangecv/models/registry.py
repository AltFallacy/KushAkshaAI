# SPDX-License-Identifier: Apache-2.0

"""Lazy ModelRegistry with user-controlled release and advisory VRAM warnings.

Design rules:
- Models load strictly when explicitly requested by a workflow.
- Does NOT artificially block concurrent models if the user chooses to run them.
- Exposes advisory VRAM warnings when an optional vram_checker callback is provided.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelProfile:
    """Configuration describing a model instance to load lazily."""

    key: str
    backend: str  # e.g. "yolo", "sam3", "custom"
    checkpoint_path: str
    device: str | int = 0
    half: bool = True
    estimated_vram_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LoadedModelEntry:
    profile: ModelProfile
    instance: Any


class ModelRegistry:
    """Holds workflow-owned model instances with explicit load/release lifecycle."""

    def __init__(
        self,
        *,
        vram_warning_fn: Callable[[float], str | None] | None = None,
    ) -> None:
        self._entries: dict[str, LoadedModelEntry] = {}
        self._vram_warning_fn = vram_warning_fn

    def check_vram_warning(self, profile: ModelProfile) -> str | None:
        if self._vram_warning_fn is None or not profile.estimated_vram_mb:
            return None
        return self._vram_warning_fn(profile.estimated_vram_mb)

    def register_loaded(self, profile: ModelProfile, instance: Any) -> LoadedModelEntry:
        entry = LoadedModelEntry(profile=profile, instance=instance)
        self._entries[profile.key] = entry
        return entry

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        return entry.instance if entry is not None else None

    def acquire(
        self,
        profile: ModelProfile,
        loader: Callable[[ModelProfile], Any],
    ) -> tuple[Any, str | None]:
        """Return existing model or load lazily via `loader`. Returns (model, warning)."""
        existing = self._entries.get(profile.key)
        if existing is not None:
            return existing.instance, None
        warning = self.check_vram_warning(profile)
        instance = loader(profile)
        self.register_loaded(profile, instance)
        return instance, warning

    def release(self, key: str) -> bool:
        """Unload and remove a single model if present."""
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        unload_fn = getattr(entry.instance, "unload", None)
        if callable(unload_fn):
            unload_fn()
        return True

    def release_all(self) -> int:
        keys = list(self._entries.keys())
        for key in keys:
            self.release(key)
        return len(keys)

    def active_profiles(self) -> list[ModelProfile]:
        return [entry.profile for entry in self._entries.values()]

    def active_keys(self) -> list[str]:
        return list(self._entries.keys())
