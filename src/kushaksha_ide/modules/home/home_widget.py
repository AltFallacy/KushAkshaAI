# SPDX-License-Identifier: Apache-2.0

"""Welcome/Home module: workspace quick actions, recent projects, and capabilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry, CapabilityState
from kushaksha_ide.core.environment_service import EnvironmentService
from kushaksha_ide.core.workspace import ProjectManager, ProjectWorkspace


class HomeWidget(QWidget):
    """Landing view displaying project actions, recent workspaces, and capability status."""

    def __init__(
        self,
        project_manager: ProjectManager,
        capability_registry: CapabilityRegistry,
        *,
        environment_service: EnvironmentService | None = None,
        on_new_workspace: Callable[[], None],
        on_open_workspace: Callable[[], None],
        on_open_recent: Callable[[str], None],
        on_close_workspace: Callable[[], None] | None = None,
        on_navigate: Callable[[str], Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._projects = project_manager
        self._capabilities = capability_registry
        self._env_service = environment_service
        self._on_open_recent = on_open_recent
        self._on_close_workspace = on_close_workspace
        self._on_navigate = on_navigate

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        title = QLabel("KushakshaAI Workspace")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        subtitle = QLabel(
            "General-purpose Computer Vision IDE. Every workflow is independent — "
            "optional deep learning integrations load only when you request them."
        )
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # Quick actions row
        actions_row = QHBoxLayout()
        new_btn = QPushButton("New Workspace")
        new_btn.setObjectName("PrimaryButton")
        new_btn.clicked.connect(on_new_workspace)
        open_btn = QPushButton("Open Workspace")
        open_btn.clicked.connect(on_open_workspace)
        hw_btn = QPushButton("Hardware Monitor")
        hw_btn.clicked.connect(lambda: on_navigate("hardware_monitor"))
        settings_btn = QPushButton("Settings")
        settings_btn.clicked.connect(lambda: on_navigate("settings"))
        actions_row.addWidget(new_btn)
        actions_row.addWidget(open_btn)
        actions_row.addWidget(hw_btn)
        actions_row.addWidget(settings_btn)
        actions_row.addStretch()
        root.addLayout(actions_row)

        # Current Workspace card
        ws_card = QFrame()
        ws_card.setObjectName("Card")
        ws_layout = QHBoxLayout(ws_card)
        ws_layout.setContentsMargins(16, 12, 16, 12)
        ws_layout.setSpacing(12)

        ws_info_col = QVBoxLayout()
        ws_info_col.setSpacing(2)
        self.current_ws_name_label = QLabel("Current Workspace: None")
        self.current_ws_name_label.setObjectName("SectionTitle")
        self.current_ws_path_label = QLabel(
            "Open or create a workspace to explore files in the Python IDE."
        )
        self.current_ws_path_label.setObjectName("MutedLabel")
        self.current_ws_path_label.setWordWrap(True)
        ws_info_col.addWidget(self.current_ws_name_label)
        ws_info_col.addWidget(self.current_ws_path_label)
        ws_layout.addLayout(ws_info_col, stretch=1)

        self.open_ide_btn = QPushButton("Open in Python IDE")
        self.open_ide_btn.setObjectName("PrimaryButton")
        self.open_ide_btn.clicked.connect(lambda: on_navigate("editor"))
        ws_layout.addWidget(self.open_ide_btn)

        self.close_ws_btn = QPushButton("Close Workspace")
        self.close_ws_btn.clicked.connect(self._on_close_ws_clicked)
        ws_layout.addWidget(self.close_ws_btn)
        root.addWidget(ws_card)

        # Content split: Recent Workspaces + Capabilities Table
        content = QHBoxLayout()
        content.setSpacing(16)

        recent_card = QFrame()
        recent_card.setObjectName("Card")
        recent_layout = QVBoxLayout(recent_card)
        recent_layout.setContentsMargins(16, 16, 16, 16)
        recent_layout.setSpacing(10)
        recent_header = QHBoxLayout()
        recent_title = QLabel("Recent Workspaces")
        recent_title.setObjectName("SectionTitle")
        self.open_recent_btn = QPushButton("Open Selected")
        self.open_recent_btn.clicked.connect(self._handle_open_selected_recent)
        recent_header.addWidget(recent_title)
        recent_header.addStretch()
        recent_header.addWidget(self.open_recent_btn)
        recent_layout.addLayout(recent_header)

        self.recent_list = QListWidget()
        self.recent_list.itemDoubleClicked.connect(self._handle_recent_clicked)
        recent_layout.addWidget(self.recent_list)

        self.recent_empty_label = QLabel(
            "No recent workspaces yet. Create or open a project folder to begin."
        )
        self.recent_empty_label.setObjectName("MutedLabel")
        self.recent_empty_label.setWordWrap(True)
        recent_layout.addWidget(self.recent_empty_label)
        content.addWidget(recent_card, stretch=2)

        cap_card = QFrame()
        cap_card.setObjectName("Card")
        cap_layout = QVBoxLayout(cap_card)
        cap_layout.setContentsMargins(16, 16, 16, 16)
        cap_layout.setSpacing(10)

        cap_header = QHBoxLayout()
        cap_title = QLabel("Detected Capabilities")
        cap_title.setObjectName("SectionTitle")
        self.env_badge = QLabel("Active Env: detecting...")
        self.env_badge.setObjectName("StatusPill")
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._on_refresh_clicked)
        cap_header.addWidget(cap_title)
        cap_header.addWidget(self.env_badge)
        cap_header.addStretch()
        cap_header.addWidget(refresh_btn)
        cap_layout.addLayout(cap_header)

        self.cap_table = QTableWidget(0, 4)
        self.cap_table.setHorizontalHeaderLabels(["Capability", "State", "Version", "Details"])
        self.cap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cap_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.cap_table.verticalHeader().setVisible(False)
        header = self.cap_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        cap_layout.addWidget(self.cap_table)
        content.addWidget(cap_card, stretch=3)

        root.addLayout(content, stretch=1)

        self.refresh_workspace()
        self.refresh_recent()
        self.refresh_capabilities(force=False)
        if self._env_service is not None:
            self._env_service.environment_changed.connect(
                lambda _info: self.refresh_capabilities(force=False)
            )

    def _on_refresh_clicked(self) -> None:
        if self._env_service is not None:
            self._env_service.refresh_active(verify_imports=True, async_mode=True)
        else:
            self.refresh_capabilities(force=True)

    def _on_close_ws_clicked(self) -> None:
        if self._on_close_workspace is not None:
            self._on_close_workspace()

    def set_workspace(self, _workspace: ProjectWorkspace | None) -> None:
        self.refresh_workspace()
        self.refresh_recent()

    def refresh_workspace(self) -> None:
        ws = self._projects.current
        if ws is None:
            self.current_ws_name_label.setText("Current Workspace: None")
            self.current_ws_path_label.setText(
                "No workspace is currently open. Create or open a folder to begin."
            )
            self.close_ws_btn.setEnabled(False)
        else:
            self.current_ws_name_label.setText(f"Current Workspace: {ws.name}")
            self.current_ws_path_label.setText(str(ws.root_path))
            self.close_ws_btn.setEnabled(True)

    def refresh_recent(self) -> None:
        self.recent_list.clear()
        recents = self._projects.recent_workspaces()
        has_items = bool(recents)
        self.recent_list.setVisible(has_items)
        self.open_recent_btn.setEnabled(has_items)
        self.recent_empty_label.setVisible(not has_items)
        for path in recents:
            item = QListWidgetItem(path)
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.recent_list.addItem(item)

    def refresh_capabilities(self, *, force: bool = True) -> None:
        if self._env_service is not None:
            info = self._env_service.active_info
            state_txt = f"Python {info.python_version}" if info.is_valid else "INVALID"
            self.env_badge.setText(f"{info.name} ({state_txt})")
        statuses = self._capabilities.refresh() if force else self._capabilities.all_statuses()
        self.cap_table.setRowCount(len(statuses))
        for row, status in enumerate(statuses.values()):
            self.cap_table.setItem(row, 0, QTableWidgetItem(status.display_name))
            state_item = QTableWidgetItem(status.state.value.replace("_", " ").upper())
            if status.state in (CapabilityState.AVAILABLE, CapabilityState.OPERATIONAL):
                state_item.setForeground(Qt.GlobalColor.green)
            elif status.state in (CapabilityState.INSTALLED, CapabilityState.DETECTED):
                state_item.setForeground(Qt.GlobalColor.cyan)
            elif status.state == CapabilityState.NEEDS_CONFIG:
                state_item.setForeground(Qt.GlobalColor.yellow)
            elif status.state == CapabilityState.ERROR:
                state_item.setForeground(Qt.GlobalColor.red)
            self.cap_table.setItem(row, 1, state_item)
            self.cap_table.setItem(row, 2, QTableWidgetItem(status.version or "—"))
            detail = status.reason
            if status.install_hint and not status.is_available:
                detail = f"{detail} ({status.install_hint})"
            self.cap_table.setItem(row, 3, QTableWidgetItem(detail))

    def _handle_recent_clicked(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(path, str):
            self._on_open_recent(path)

    def _handle_open_selected_recent(self) -> None:
        item = self.recent_list.currentItem()
        if item is not None:
            self._handle_recent_clicked(item)
