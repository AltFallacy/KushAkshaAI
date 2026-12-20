# SPDX-License-Identifier: Apache-2.0

"""Lazy module host and reusable capability/placeholder cards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityStatus

ModuleFactory = Callable[[], QWidget]


@dataclass(slots=True)
class ModuleDescriptor:
    key: str
    title: str
    factory: ModuleFactory
    description: str = ""
    phase: str = ""


class MissingCapabilityCard(QFrame):
    """Clear explanation card shown when an optional dependency or config is missing."""

    def __init__(
        self,
        status: CapabilityStatus,
        *,
        on_configure: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(8)

        title = QLabel(f"{status.display_name} — {status.state.value.replace('_', ' ').title()}")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        reason = QLabel(status.reason or "Required dependency is unavailable.")
        reason.setObjectName("MutedLabel")
        reason.setWordWrap(True)
        layout.addWidget(reason)

        if status.install_hint:
            hint = QLabel(f"Install / configure:  {status.install_hint}")
            hint.setWordWrap(True)
            hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(hint)

        if on_configure is not None:
            row = QHBoxLayout()
            btn = QPushButton("Open Settings")
            btn.clicked.connect(on_configure)
            row.addWidget(btn)
            row.addStretch()
            layout.addLayout(row)


class CapabilityBannerSlot(QWidget):
    """Dynamically shows/hides a MissingCapabilityCard when capabilities change."""

    def __init__(
        self,
        *,
        on_configure: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_configure = on_configure
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._card: MissingCapabilityCard | None = None
        self.setVisible(False)

    def update_status(self, status: CapabilityStatus, *, require_available: bool = True) -> None:
        if self._card is not None:
            self._layout.removeWidget(self._card)
            self._card.deleteLater()
            self._card = None
        ok = status.is_available if require_available else status.is_installed
        if ok:
            self.setVisible(False)
            return
        self._card = MissingCapabilityCard(status, on_configure=self._on_configure)
        self._layout.addWidget(self._card)
        self.setVisible(True)


class PlaceholderModuleWidget(QWidget):
    """Clearly labelled view for modules scheduled in subsequent phases."""

    def __init__(
        self,
        title: str,
        description: str,
        phase_label: str,
        capability_statuses: list[CapabilityStatus] | None = None,
        *,
        on_open_settings: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(16)

        header = QLabel(title)
        header.setObjectName("PageTitle")
        layout.addWidget(header)

        badge = QLabel(f"Scheduled: {phase_label}")
        badge.setObjectName("StatusPill")
        row = QHBoxLayout()
        row.addWidget(badge)
        row.addStretch()
        layout.addLayout(row)

        card = QFrame()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 20, 20, 20)
        card_layout.setSpacing(10)
        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setObjectName("MutedLabel")
        card_layout.addWidget(desc_lbl)
        layout.addWidget(card)

        for status in capability_statuses or []:
            if not status.is_available:
                layout.addWidget(MissingCapabilityCard(status, on_configure=on_open_settings))

        layout.addStretch()


class ModuleHost(QStackedWidget):
    """Instantiates workspace modules strictly on first activation (lazy loading)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._descriptors: dict[str, ModuleDescriptor] = {}
        self._instances: dict[str, QWidget] = {}

    def register(self, descriptor: ModuleDescriptor) -> None:
        self._descriptors[descriptor.key] = descriptor

    def registered_keys(self) -> list[str]:
        return list(self._descriptors.keys())

    def is_instantiated(self, key: str) -> bool:
        return key in self._instances

    def instantiated_keys(self) -> list[str]:
        return list(self._instances.keys())

    def loaded_widgets(self) -> list[QWidget]:
        return list(self._instances.values())

    def activate(self, key: str) -> QWidget:
        if key not in self._descriptors:
            raise KeyError(f"Unknown module key: {key!r}")
        if key not in self._instances:
            widget = self._descriptors[key].factory()
            self._instances[key] = widget
            self.addWidget(widget)
        widget = self._instances[key]
        self.setCurrentWidget(widget)
        return widget
