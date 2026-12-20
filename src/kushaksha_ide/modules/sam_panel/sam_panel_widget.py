# SPDX-License-Identifier: Apache-2.0

"""Optional SAM 3 prompt panel (lazy, off-UI-thread, zero auto-download)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orangecv.core.types import AnnotationRecord, SegmentationBackend, SegmentationPrompt
from orangecv.models.sam3_adapter import UltralyticsSAM3Backend, masks_to_annotations
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.ui.module_host import CapabilityBannerSlot


class SAMPanelWidget(QWidget):
    """Modular segmentation prompt UI backed by any SegmentationBackend."""

    annotations_ready = Signal(list)  # list[AnnotationRecord]

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        job_manager: JobManager,
        *,
        backend: SegmentationBackend | None = None,
        get_current_image: Callable[[], Any] | None = None,
        get_active_class_id: Callable[[], int | None] | None = None,
        checkpoint_path: str = "",
        on_open_settings: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._caps = capability_registry
        self._jobs = job_manager
        self._backend: SegmentationBackend = (
            backend if backend is not None else UltralyticsSAM3Backend()
        )
        self._get_image = get_current_image or (lambda: None)
        self._get_class_id = get_active_class_id or (lambda: None)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.cap_banner = CapabilityBannerSlot(on_configure=on_open_settings)
        root.addWidget(self.cap_banner)
        self.refresh_capabilities()

        form = QFormLayout()
        ckpt_row = QHBoxLayout()
        self.ckpt_edit = QLineEdit(checkpoint_path)
        self.ckpt_edit.setPlaceholderText("Local sam3*.pt checkpoint path")
        browse_btn = QPushButton("...")
        browse_btn.setMaximumWidth(34)
        browse_btn.clicked.connect(self._browse_ckpt)
        ckpt_row.addWidget(self.ckpt_edit)
        ckpt_row.addWidget(browse_btn)
        form.addRow("Checkpoint:", ckpt_row)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["0", "cpu"])
        form.addRow("Device:", self.device_combo)

        self.half_check = QCheckBox("FP16 (half precision on GPU)")
        self.half_check.setChecked(True)
        form.addRow("Precision:", self.half_check)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Text Prompt", "Auto (Full Frame)"])
        form.addRow("Prompt Mode:", self.mode_combo)

        self.text_edit = QLineEdit()
        self.text_edit.setPlaceholderText("e.g. traffic light, pallet (requires clip)")
        form.addRow("Text:", self.text_edit)

        self.polygon_check = QCheckBox("Output Polygons (unchecked = BBox)")
        self.polygon_check.setChecked(True)
        form.addRow("Output:", self.polygon_check)

        self.epsilon_spin = QDoubleSpinBox()
        self.epsilon_spin.setRange(0.0, 0.05)
        self.epsilon_spin.setSingleStep(0.001)
        self.epsilon_spin.setDecimals(4)
        self.epsilon_spin.setValue(0.004)
        form.addRow("Poly Simplify:", self.epsilon_spin)
        root.addLayout(form)

        btns = QHBoxLayout()
        self.load_btn = QPushButton("Load")
        self.load_btn.clicked.connect(self.load_backend)
        self.run_btn = QPushButton("Run Segment")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_segmentation)
        self.unload_btn = QPushButton("Unload")
        self.unload_btn.clicked.connect(self.unload_backend)
        btns.addWidget(self.load_btn)
        btns.addWidget(self.run_btn)
        btns.addWidget(self.unload_btn)
        root.addLayout(btns)

        self.status_label = QLabel("Model unloaded.")
        self.status_label.setObjectName("MutedLabel")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)
        root.addStretch()

    def refresh_capabilities(self) -> None:
        self.cap_banner.update_status(self._caps.get("sam3"), require_available=True)

    def _browse_ckpt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Local SAM 3 Checkpoint", "", "PyTorch Checkpoints (*.pt *.pth)"
        )
        if path:
            self.ckpt_edit.setText(path)

    def load_backend(self) -> bool:
        path = self.ckpt_edit.text().strip()
        device: str | int = 0 if self.device_combo.currentText() == "0" else "cpu"
        try:
            self._backend.load(path, device=device, half=self.half_check.isChecked())
        except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
            self.status_label.setText(f"Load failed: {exc}")
            return False
        self.status_label.setText(f"Loaded: {self._backend.name} ({device})")
        return True

    def unload_backend(self) -> None:
        self._backend.unload()
        self.status_label.setText("Model unloaded (memory released).")

    def run_segmentation(self, prompt: SegmentationPrompt | None = None) -> None:
        image = self._get_image()
        if image is None:
            self.status_label.setText("Open an image or video frame first.")
            return
        cid = self._get_class_id()
        if cid is None:
            self.status_label.setText("Select or create a class in Class Manager first.")
            return
        if not self._backend.is_loaded() and not self.load_backend():
            return

        if prompt is None:
            text = self.text_edit.text().strip()
            prompt = SegmentationPrompt(text_prompts=[text] if text else None)

        as_poly = self.polygon_check.isChecked()
        epsilon = float(self.epsilon_spin.value())
        self.run_btn.setEnabled(False)
        self.status_label.setText("Running segmentation in background...")

        def _work() -> list[AnnotationRecord]:
            masks = self._backend.segment_image(image, prompt)
            return masks_to_annotations(masks, cid, as_polygon=as_poly, epsilon_ratio=epsilon)

        self._jobs.submit(
            "sam3_segment",
            _work,
            on_result=self._on_result,
            on_error=self._on_error,
            on_finished=lambda _n: self.run_btn.setEnabled(True),
        )

    def _on_result(self, records: list[AnnotationRecord]) -> None:
        self.status_label.setText(f"Generated {len(records)} annotation(s).")
        if records:
            self.annotations_ready.emit(records)

    def _on_error(self, message: str, _tb: str) -> None:
        self.status_label.setText(f"Segmentation error: {message}")
        QMessageBox.warning(self, "Segmentation Error", message)
