# SPDX-License-Identifier: Apache-2.0

"""Optional AI Assist drawer for Annotation Studio (YOLO & SAM 3 strictly opt-in)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orangecv.core.types import AnnotationRecord
from orangecv.models.registry import ModelProfile, ModelRegistry
from orangecv.models.yolo_adapter import YOLOAdapter, run_dual_detection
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
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.modules.sam_panel.sam_panel_widget import SAMPanelWidget
from kushaksha_ide.ui.module_host import CapabilityBannerSlot


class AIAssistPanel(QWidget):
    """Optional YOLO + SAM 3 panel embedded lazily inside Annotation Studio."""

    records_ready = Signal(list, str)  # (list[AnnotationRecord], label)

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        job_manager: JobManager,
        *,
        get_current_image: Callable[[], Any],
        get_existing_records: Callable[[], list[AnnotationRecord]],
        get_active_class_id: Callable[[], int | None],
        sam3_checkpoint_path: str = "",
        vram_warning_fn: Callable[[float], str | None] | None = None,
        on_open_settings: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._caps = capability_registry
        self._jobs = job_manager
        self._get_image = get_current_image
        self._get_existing = get_existing_records
        self._get_class_id = get_active_class_id
        self._registry = ModelRegistry(vram_warning_fn=vram_warning_fn)
        self._on_open_settings = on_open_settings
        self._sam3_ckpt = sam3_checkpoint_path

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_yolo_tab(), "YOLO (Opt)")
        self.tabs.addTab(self._build_sam_tab(), "SAM 3 (Opt)")
        layout.addWidget(self.tabs)

    def _build_yolo_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        self.yolo_banner = CapabilityBannerSlot(on_configure=self._on_open_settings)
        layout.addWidget(self.yolo_banner)
        self.yolo_banner.update_status(self._caps.get("ultralytics"), require_available=True)

        form = QFormLayout()
        self.primary_edit = self._path_row(form, "Primary .pt:")
        self.secondary_edit = self._path_row(form, "Secondary .pt:")
        self.device_combo = QComboBox()
        self.device_combo.addItems(["0", "cpu"])
        form.addRow("Device:", self.device_combo)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        form.addRow("Confidence:", self.conf_spin)
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(320, 2560)
        self.imgsz_spin.setSingleStep(64)
        self.imgsz_spin.setValue(1280)
        form.addRow("Image Size:", self.imgsz_spin)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.1, 0.95)
        self.iou_spin.setValue(0.50)
        self.iou_spin.setSingleStep(0.05)
        form.addRow("Merge IoU:", self.iou_spin)
        self.merge_check = QCheckBox("Merge with existing annotations")
        self.merge_check.setChecked(True)
        form.addRow("", self.merge_check)
        layout.addLayout(form)

        row = QHBoxLayout()
        self.yolo_run_btn = QPushButton("Run Current Frame")
        self.yolo_run_btn.setObjectName("PrimaryButton")
        self.yolo_run_btn.clicked.connect(self.run_yolo_current_frame)
        unload_btn = QPushButton("Unload Models")
        unload_btn.clicked.connect(self.unload_all)
        row.addWidget(self.yolo_run_btn)
        row.addWidget(unload_btn)
        layout.addLayout(row)

        self.yolo_status = QLabel("No YOLO model loaded.")
        self.yolo_status.setObjectName("MutedLabel")
        self.yolo_status.setWordWrap(True)
        layout.addWidget(self.yolo_status)
        layout.addStretch()
        return w

    def _build_sam_tab(self) -> QWidget:
        self.sam_panel = SAMPanelWidget(
            self._caps,
            self._jobs,
            get_current_image=self._get_image,
            get_active_class_id=self._get_class_id,
            checkpoint_path=self._sam3_ckpt,
            on_open_settings=self._on_open_settings,
        )
        self.sam_panel.annotations_ready.connect(
            lambda recs: self.records_ready.emit(recs, "SAM 3 Segment")
        )
        return self.sam_panel

    def _path_row(self, form: QFormLayout, label: str) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText("Optional local .pt weights")
        btn = QPushButton("...")
        btn.setMaximumWidth(34)
        btn.clicked.connect(lambda: self._pick_pt(edit))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _pick_pt(self, target: QLineEdit) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Checkpoint", "", "PyTorch Weights (*.pt *.pth)"
        )
        if p:
            target.setText(p)

    def _load_yolo(self, key: str, path: str, device: str | int) -> YOLOAdapter:
        profile = ModelProfile(
            key=key,
            backend="yolo",
            checkpoint_path=path,
            device=device,
            half=(device != "cpu"),
        )

        def _loader(prof: ModelProfile) -> YOLOAdapter:
            adapter = YOLOAdapter()
            adapter.load(prof.checkpoint_path, device=prof.device, half=prof.half)
            return adapter

        model, warning = self._registry.acquire(profile, _loader)
        if warning:
            self.yolo_status.setText(warning)
        return model  # type: ignore[no-any-return]

    def run_yolo_current_frame(self) -> None:
        img = self._get_image()
        if img is None:
            self.yolo_status.setText("Open an image or video frame first.")
            return
        p1 = self.primary_edit.text().strip()
        p2 = self.secondary_edit.text().strip()
        if not p1 and not p2:
            self.yolo_status.setText("Select at least one local .pt checkpoint.")
            return

        device: str | int = 0 if self.device_combo.currentText() == "0" else "cpu"
        conf = float(self.conf_spin.value())
        imgsz = int(self.imgsz_spin.value())
        iou = float(self.iou_spin.value())
        existing = self._get_existing() if self.merge_check.isChecked() else []

        self.yolo_run_btn.setEnabled(False)
        self.yolo_status.setText("Running YOLO inference in background...")

        def _work() -> list[AnnotationRecord]:
            primary = self._load_yolo("yolo_primary", p1, device) if p1 else None
            secondary = self._load_yolo("yolo_secondary", p2, device) if p2 else None
            return run_dual_detection(
                img,
                primary=primary,
                secondary=secondary,
                existing_records=existing,
                conf=conf,
                imgsz=imgsz,
                merge_iou_thresh=iou,
            )

        self._jobs.submit(
            "yolo_assist",
            _work,
            on_result=self._on_yolo_result,
            on_error=self._on_yolo_error,
            on_finished=lambda _n: self.yolo_run_btn.setEnabled(True),
        )

    def _on_yolo_result(self, records: list[AnnotationRecord]) -> None:
        self.yolo_status.setText(f"YOLO produced {len(records)} annotation(s).")
        self.records_ready.emit(records, "YOLO Auto-Annotate")

    def _on_yolo_error(self, message: str, _tb: str) -> None:
        self.yolo_status.setText(f"YOLO error: {message}")
        QMessageBox.warning(self, "YOLO Error", message)

    def refresh_capabilities(self) -> None:
        self.yolo_banner.update_status(self._caps.get("ultralytics"), require_available=True)
        self.sam_panel.refresh_capabilities()

    def unload_all(self) -> None:
        released = self._registry.release_all()
        self.sam_panel.unload_backend()
        self.yolo_status.setText(f"Released {released} YOLO model(s).")
