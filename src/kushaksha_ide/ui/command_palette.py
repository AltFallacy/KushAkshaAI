# SPDX-License-Identifier: Apache-2.0

"""Keyboard-accessible Command Palette dialog (Ctrl+Shift+P)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True, slots=True)
class CommandEntry:
    key: str
    title: str
    category: str
    handler: Callable[[], Any]


class CommandPaletteDialog(QDialog):
    """Quick command launcher filtering registered IDE actions."""

    def __init__(
        self,
        commands: list[CommandEntry],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setModal(True)
        self.resize(480, 340)
        self._commands = commands
        self._selected: CommandEntry | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Type a command or module name...")
        self.search_edit.textChanged.connect(self._populate)
        layout.addWidget(self.search_edit)

        self.list_widget = QListWidget()
        self.list_widget.itemActivated.connect(self._execute_item)
        layout.addWidget(self.list_widget)

        self._populate("")
        self.search_edit.setFocus()

    def _populate(self, query: str) -> None:
        needle = query.strip().lower()
        self.list_widget.clear()
        for cmd in self._commands:
            label = f"{cmd.category}: {cmd.title}"
            if needle and needle not in label.lower():
                continue
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, cmd)
            self.list_widget.addItem(item)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _execute_item(self, item: QListWidgetItem) -> None:
        entry = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(entry, CommandEntry):
            self._selected = entry
            self.accept()

    def selected_command(self) -> CommandEntry | None:
        return self._selected

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            current = self.list_widget.currentItem()
            if current is not None:
                self._execute_item(current)
                return
        super().keyPressEvent(event)
