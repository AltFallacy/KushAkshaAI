# SPDX-License-Identifier: Apache-2.0

"""Environment & Dependency Manager UI module (zero DL imports)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.environment_service import EnvironmentInfo, EnvironmentService
from kushaksha_ide.core.jobs import JobManager, SubprocessRunner

from .env_scanner import EnvReport, discover_environments, find_uv, inspect_environment


class EnvManagerWidget(QWidget):
    """Discovers Python venvs, audits conflicts, switches interpreter, creates uv venvs."""

    def __init__(
        self,
        job_manager: JobManager,
        *,
        environment_service: EnvironmentService | None = None,
        active_python: str = "",
        on_select_python: Callable[[str], Any] | None = None,
        search_roots: list[Path] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = job_manager
        self._env_service = environment_service
        self._active_python = (
            environment_service.active_interpreter
            if environment_service is not None
            else active_python
        )
        self._on_select = on_select_python
        default_roots = [Path.cwd(), Path.cwd().parent]
        trident = Path.cwd().parent / "tridentwork"
        if trident.is_dir():
            default_roots.append(trident)
        self._search_roots = list(search_roots) if search_roots else default_roots
        self._reports: dict[str, EnvReport] = {}
        self._runner = SubprocessRunner(self)
        self._runner.stdout_received.connect(self._append_log)
        self._runner.stderr_received.connect(self._append_log)
        self._runner.finished.connect(self._on_create_finished)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        title = QLabel("Python Environments & Dependencies")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        top = QHBoxLayout()
        scan_btn = QPushButton("Scan Environments")
        scan_btn.setObjectName("PrimaryButton")
        scan_btn.clicked.connect(self.scan)
        add_root_btn = QPushButton("Add Search Folder...")
        add_root_btn.clicked.connect(self._add_search_root)
        uv_path = find_uv()
        self.create_btn = QPushButton("Create uv Venv..." if uv_path else "uv Not Found")
        self.create_btn.setEnabled(bool(uv_path))
        self.create_btn.clicked.connect(self._create_venv_dialog)
        use_btn = QPushButton("Use as Active Interpreter")
        use_btn.clicked.connect(self._use_selected)
        self.verify_btn = QPushButton("Verify Imports && CUDA")
        self.verify_btn.clicked.connect(self._verify_active)
        top.addWidget(scan_btn)
        top.addWidget(add_root_btn)
        top.addWidget(self.create_btn)
        top.addWidget(use_btn)
        top.addWidget(self.verify_btn)
        top.addStretch()
        root.addLayout(top)

        split = QHBoxLayout()
        left_card = QFrame()
        left_card.setObjectName("Card")
        ll = QVBoxLayout(left_card)
        ll.addWidget(QLabel("Discovered Interpreters"))
        self.env_list = QListWidget()
        self.env_list.currentItemChanged.connect(self._on_env_selected)
        ll.addWidget(self.env_list)
        split.addWidget(left_card, stretch=2)

        right_card = QFrame()
        right_card.setObjectName("Card")
        rl = QVBoxLayout(right_card)
        self.detail_header = QLabel("Select an interpreter to inspect packages.")
        self.detail_header.setObjectName("SectionTitle")
        self.detail_header.setWordWrap(True)
        rl.addWidget(self.detail_header)

        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setObjectName("MutedLabel")
        rl.addWidget(self.warnings_label)

        self.pkg_table = QTableWidget(0, 2)
        self.pkg_table.setHorizontalHeaderLabels(["Package", "Version"])
        self.pkg_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pkg_table.verticalHeader().setVisible(False)
        self.pkg_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        rl.addWidget(self.pkg_table, stretch=1)
        split.addWidget(right_card, stretch=3)
        root.addLayout(split, stretch=1)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        self.log_box.setPlaceholderText("Diagnostic / uv output...")
        root.addWidget(self.log_box)

        if self._env_service is not None:
            self._env_service.environment_changed.connect(self._on_env_service_changed)
            self._env_service.refresh_failed.connect(self._on_env_service_failed)
        self.scan()

    def scan(self) -> None:
        envs = discover_environments(self._search_roots)
        self.env_list.clear()
        self._reports.clear()
        for exe in envs:
            key = str(exe)
            item = QListWidgetItem(key)
            self.env_list.addItem(item)
        if self.env_list.count() > 0:
            self.env_list.setCurrentRow(0)

    def _on_env_selected(self, current: QListWidgetItem | None, _prev) -> None:
        if current is None:
            return
        exe = current.text()
        if exe in self._reports:
            self.display_report(self._reports[exe])
            return
        self.detail_header.setText(f"Inspecting {exe}...")
        self._jobs.submit(
            f"inspect_env:{exe}",
            inspect_environment,
            exe,
            on_result=self._store_and_display,
        )

    def _store_and_display(self, report: EnvReport) -> None:
        self._reports[report.interpreter] = report
        self.display_report(report)

    def display_report(self, report: EnvReport) -> None:
        if report.error:
            self.detail_header.setText(f"{report.label} — Error: {report.error}")
            self.warnings_label.setText("")
            self.pkg_table.setRowCount(0)
            return
        active = " [ACTIVE]" if report.interpreter == self._active_python else ""
        self.detail_header.setText(
            f"{report.label}{active} · Python {report.python_version} · {report.interpreter}"
        )
        if report.warnings:
            self.warnings_label.setText("Warnings:\n- " + "\n- ".join(report.warnings))
        else:
            self.warnings_label.setText("No package/Qt/OpenCV conflicts detected.")
        self.pkg_table.setRowCount(len(report.packages))
        for row, (pkg, ver) in enumerate(sorted(report.packages.items())):
            self.pkg_table.setItem(row, 0, QTableWidgetItem(pkg))
            self.pkg_table.setItem(row, 1, QTableWidgetItem(ver))

    def _use_selected(self) -> None:
        item = self.env_list.currentItem()
        if item is None:
            return
        self._active_python = item.text()
        if self._env_service is not None:
            self._env_service.set_active_interpreter_async(self._active_python, force_refresh=True)
        if self._on_select is not None:
            self._on_select(self._active_python)
        if self._active_python in self._reports:
            self.display_report(self._reports[self._active_python])
        self._append_log(f"Selected active interpreter: {self._active_python}\n")

    def _verify_active(self) -> None:
        if self._env_service is None:
            self._append_log("EnvironmentService is not configured.\n")
            return
        self.verify_btn.setEnabled(False)
        self._append_log(
            f"Verifying runtime imports & CUDA in {self._env_service.active_interpreter}...\n"
        )
        self._env_service.refresh_active(verify_imports=True, async_mode=True)

    def _on_env_service_changed(self, info: EnvironmentInfo) -> None:
        self._active_python = info.interpreter
        self.verify_btn.setEnabled(True)
        if info.interpreter in self._reports:
            self.display_report(self._reports[info.interpreter])
        if info.cuda_runtime_available is not None or info.import_errors or info.error:
            if info.error:
                self._append_log(f"[ERROR] {info.error}\n")
                return
            cuda_txt = (
                "Available"
                if info.cuda_runtime_available is True
                else (
                    "Unavailable"
                    if info.cuda_runtime_available is False
                    else "Not probed (no torch)"
                )
            )
            self._append_log(
                f"Verified {info.interpreter} (Python {info.python_version}) — "
                f"CUDA runtime: {cuda_txt}\n"
            )
            if info.import_errors:
                for mod, err in info.import_errors.items():
                    self._append_log(f"  [IMPORT ERROR] {mod}: {err}\n")
            else:
                self._append_log("  Runtime imports OK (no import errors).\n")

    def _on_env_service_failed(self, msg: str) -> None:
        self.verify_btn.setEnabled(True)
        self._append_log(f"[VERIFY FAILED] {msg}\n")

    def _add_search_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add Folder to Scan for Virtualenvs")
        if folder:
            self._search_roots.append(Path(folder))
            self.scan()

    def _create_venv_dialog(self) -> None:
        uv_exe = find_uv()
        if not uv_exe:
            return
        target = QFileDialog.getExistingDirectory(self, "Select Target Folder for New uv Venv")
        if not target:
            return
        venv_dir = str(Path(target) / ".venv")
        self._append_log(f"Creating venv at {venv_dir}...\n")
        self.create_btn.setEnabled(False)
        self._runner.start(uv_exe, ["venv", venv_dir])

    def _on_create_finished(self, code: int) -> None:
        self.create_btn.setEnabled(bool(find_uv()))
        self._append_log(f"uv venv exited with code {code}.\n")
        if code == 0:
            self.scan()

    def _append_log(self, text: str) -> None:
        self.log_box.insertPlainText(text)
