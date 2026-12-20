# SPDX-License-Identifier: Apache-2.0

"""Application settings UI module."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.settings import AppSettings


class SettingsWidget(QWidget):
    """Edits and persists AppSettings cleanly without optional dependencies."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        on_apply: Callable[[AppSettings], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._on_apply = on_apply

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(20, 20, 20, 20)
        form.setSpacing(12)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        self.theme_combo.setCurrentText(settings.theme)
        form.addRow("Theme:", self.theme_combo)

        interp_row = QHBoxLayout()
        self.python_edit = QLineEdit(settings.active_python)
        self.python_edit.setPlaceholderText("Default (current IDE environment)")
        browse_py_btn = QPushButton("Browse...")
        browse_py_btn.clicked.connect(self._browse_python)
        interp_row.addWidget(self.python_edit)
        interp_row.addWidget(browse_py_btn)
        form.addRow("Python Interpreter:", interp_row)

        self.poll_spin = QSpinBox()
        self.poll_spin.setRange(250, 60000)
        self.poll_spin.setSingleStep(250)
        self.poll_spin.setSuffix(" ms")
        self.poll_spin.setValue(settings.hardware_poll_interval_ms)
        form.addRow("Hardware Poll Interval:", self.poll_spin)

        self.gpu_mon_check = QCheckBox("Enable NVIDIA GPU monitoring (requires optional NVML)")
        self.gpu_mon_check.setChecked(settings.enable_gpu_monitoring)
        form.addRow("GPU Monitoring:", self.gpu_mon_check)

        self.autosave_check = QCheckBox("Enable annotation autosave (default: OFF — explicit save)")
        self.autosave_check.setChecked(settings.autosave_enabled)
        form.addRow("Autosave:", self.autosave_check)

        self.confirm_discard_check = QCheckBox("Confirm before discarding unsaved annotations")
        self.confirm_discard_check.setChecked(settings.confirm_discard)
        form.addRow("Discard Guard:", self.confirm_discard_check)

        self.phase1_write_check = QCheckBox(
            "Allow batch auto-annotation (Phase 1) to write labels directly to disk"
        )
        self.phase1_write_check.setChecked(settings.write_batch_phase1_to_disk)
        form.addRow("Batch Write:", self.phase1_write_check)

        sam_row = QHBoxLayout()
        self.sam_ckpt_edit = QLineEdit(settings.sam3_checkpoint_path)
        self.sam_ckpt_edit.setPlaceholderText("Optional local sam3*.pt checkpoint path")
        browse_sam_btn = QPushButton("Browse...")
        browse_sam_btn.clicked.connect(self._browse_sam)
        sam_row.addWidget(self.sam_ckpt_edit)
        sam_row.addWidget(browse_sam_btn)
        form.addRow("SAM 3 Checkpoint:", sam_row)

        root.addWidget(card)

        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Settings")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self.apply_settings)
        self.feedback_label = QLabel("")
        self.feedback_label.setObjectName("MutedLabel")
        btn_row.addWidget(save_btn)
        btn_row.addWidget(self.feedback_label)
        btn_row.addStretch()
        root.addLayout(btn_row)
        root.addStretch()

    def _browse_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Python Interpreter")
        if path:
            self.python_edit.setText(path)

    def _browse_sam(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Local SAM 3 Checkpoint", "", "PyTorch Checkpoints (*.pt *.pth)"
        )
        if path:
            self.sam_ckpt_edit.setText(path)

    def sync_from_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self.theme_combo.setCurrentText(settings.theme)
        self.python_edit.setText(settings.active_python)
        self.poll_spin.setValue(settings.hardware_poll_interval_ms)
        self.gpu_mon_check.setChecked(settings.enable_gpu_monitoring)
        self.autosave_check.setChecked(settings.autosave_enabled)
        self.confirm_discard_check.setChecked(settings.confirm_discard)
        self.phase1_write_check.setChecked(settings.write_batch_phase1_to_disk)
        self.sam_ckpt_edit.setText(settings.sam3_checkpoint_path)

    def apply_settings(self) -> None:
        self._settings.theme = self.theme_combo.currentText()
        self._settings.active_python = self.python_edit.text().strip()
        self._settings.hardware_poll_interval_ms = int(self.poll_spin.value())
        self._settings.enable_gpu_monitoring = self.gpu_mon_check.isChecked()
        self._settings.autosave_enabled = self.autosave_check.isChecked()
        self._settings.confirm_discard = self.confirm_discard_check.isChecked()
        self._settings.write_batch_phase1_to_disk = self.phase1_write_check.isChecked()
        self._settings.sam3_checkpoint_path = self.sam_ckpt_edit.text().strip()
        self._on_apply(self._settings)
        self.feedback_label.setText("Settings saved.")
