# SPDX-License-Identifier: Apache-2.0

"""Inference Laboratory: external-venv execution, annotated video preview, metrics & failures."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import orangecv
from orangecv.annotation.class_map import load_class_schema_from_yaml
from orangecv.core.io import SUPPORTED_IMAGE_EXTENSIONS
from orangecv.core.types import ClassSchema
from orangecv.evaluation.cli import deserialize_report
from orangecv.evaluation.runner import (
    EvaluationConfig,
    EvaluationReport,
    PredictFn,
    evaluate_sequence,
)
from orangecv.media.sources import open_media_source
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.environment_service import EnvironmentService
from kushaksha_ide.core.jobs import JobHandle, JobManager, sanitize_env
from kushaksha_ide.ui.module_host import CapabilityBannerSlot


class InferenceLabWidget(QWidget):
    """Runs model inference/evaluation in the selected Python env with video preview."""

    open_frame_requested = Signal(str, int)  # (media_path, frame_idx)

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        job_manager: JobManager,
        *,
        environment_service: EnvironmentService | None = None,
        on_open_settings: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._caps = capability_registry
        self._jobs = job_manager
        self._env_service = environment_service
        self._active_handle: JobHandle | None = None
        self._last_report: EvaluationReport | None = None

        # Preview player state (pure OpenCV VideoCapture + QTimer — zero GStreamer issues)
        self._preview_cap: cv2.VideoCapture | None = None
        self._preview_image: np.ndarray | None = None
        self._preview_path: str | None = None
        self._preview_temp_files: list[Path] = []
        self._preview_frame_count = 0
        self._preview_idx = 0
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_preview_frame)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        title = QLabel("Inference & Evaluation Laboratory")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        self.cap_banner = CapabilityBannerSlot(on_configure=on_open_settings)
        root.addWidget(self.cap_banner)

        # Config card
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        form = QFormLayout(cfg_card)
        form.setContentsMargins(16, 12, 16, 12)

        media_row = QHBoxLayout()
        self.media_edit = QLineEdit()
        media_dir_btn = QPushButton("Folder...")
        media_dir_btn.clicked.connect(lambda: self._pick_dir(self.media_edit))
        media_file_btn = QPushButton("File...")
        media_file_btn.clicked.connect(
            lambda: self._pick_file(
                self.media_edit,
                "Images & Videos "
                "(*.mp4 *.avi *.mov *.mkv *.webm *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;"
                "Videos (*.mp4 *.avi *.mov *.mkv *.webm);;"
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;"
                "All Files (*)",
            )
        )
        media_row.addWidget(self.media_edit)
        media_row.addWidget(media_dir_btn)
        media_row.addWidget(media_file_btn)
        form.addRow("Image / Video / Dir:", media_row)

        self.gt_edit = self._path_row(form, "GT Labels Dir (opt):", dir_mode=True)
        self.yaml_edit = self._path_row(form, "data.yaml (opt):", filt="YAML (*.yaml *.yml)")
        self.model_edit = self._path_row(form, "Model .pt:", filt="Weights (*.pt *.pth)")
        self.out_edit = self._path_row(form, "Export Dir (opt):", dir_mode=True)

        opts = QHBoxLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.1, 0.95)
        self.iou_spin.setValue(0.50)
        self.iou_spin.setSingleStep(0.05)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["0", "cpu"])
        self.class_aware_check = QCheckBox("Class-aware IoU")
        self.class_aware_check.setChecked(True)
        self.track_check = QCheckBox("Track (BoT-SORT)")
        self.track_check.setChecked(True)
        opts.addWidget(QLabel("Conf:"))
        opts.addWidget(self.conf_spin)
        opts.addWidget(QLabel("IoU:"))
        opts.addWidget(self.iou_spin)
        opts.addWidget(QLabel("Device:"))
        opts.addWidget(self.device_combo)
        opts.addWidget(self.class_aware_check)
        opts.addWidget(self.track_check)
        opts.addStretch()
        form.addRow("Options:", opts)
        root.addWidget(cfg_card)

        # Controls
        ctrl = QHBoxLayout()
        self.run_btn = QPushButton("Run Evaluation")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_evaluation)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_eval)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("MutedLabel")
        ctrl.addWidget(self.run_btn)
        ctrl.addWidget(self.cancel_btn)
        ctrl.addWidget(self.progress, stretch=1)
        ctrl.addWidget(self.status_label)
        root.addLayout(ctrl)

        # Results tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_preview_tab(), "Video / Inference Preview")

        self.summary_label = QLabel(
            "Run an evaluation to view overall, per-class, and size metrics."
        )
        self.summary_label.setObjectName("MutedLabel")
        self.summary_label.setWordWrap(True)

        summary_tab = QWidget()
        sl = QVBoxLayout(summary_tab)
        sl.addWidget(self.summary_label)
        self.class_table = self._make_table(
            ["Class", "TP", "FP", "FN", "Precision", "Recall", "F1"]
        )
        sl.addWidget(self.class_table)
        self.tabs.addTab(summary_tab, "Summary & Per-Class")

        self.temporal_table = self._make_table(
            ["Track ID", "Class ID", "Visible", "Detected", "Consistency", "Flicker", "Jitter Var"]
        )
        self.tabs.addTab(self.temporal_table, "Temporal Stability")

        fail_tab = QWidget()
        fl = QVBoxLayout(fail_tab)
        self.failure_table = self._make_table(
            ["Type", "Frame Idx", "Frame ID", "Track ID", "Details"]
        )
        self.failure_table.itemDoubleClicked.connect(self._on_failure_double_clicked)
        fl.addWidget(QLabel("Double-click a frame event to open it in Annotation Studio:"))
        fl.addWidget(self.failure_table)
        self.tabs.addTab(fail_tab, "Failure Browser")

        root.addWidget(self.tabs, stretch=1)
        self.refresh_capabilities()

    def _build_preview_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(8)

        self.preview_label = QLabel(
            "Run an evaluation (or open an annotated video/image) to preview model detections."
        )
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(400, 260)
        self.preview_label.setStyleSheet(
            "background-color: #0C0D10; border: 1px solid #262A34; border-radius: 6px;"
        )
        layout.addWidget(self.preview_label, stretch=1)

        pbar = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("PrimaryButton")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_play)
        self.stop_preview_btn = QPushButton("Stop")
        self.stop_preview_btn.setEnabled(False)
        self.stop_preview_btn.clicked.connect(self._stop_preview)

        self.preview_slider = QSlider(Qt.Orientation.Horizontal)
        self.preview_slider.setRange(0, 0)
        self.preview_slider.setEnabled(False)
        self.preview_slider.valueChanged.connect(self._on_slider_changed)

        self.preview_frame_label = QLabel("Frame 0 / 0")
        self.preview_frame_label.setObjectName("MutedLabel")

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setValue(30)
        self.fps_spin.valueChanged.connect(self._on_fps_changed)

        open_preview_btn = QPushButton("Open Preview...")
        open_preview_btn.clicked.connect(self._open_preview_dialog)

        pbar.addWidget(self.play_btn)
        pbar.addWidget(self.stop_preview_btn)
        pbar.addWidget(self.preview_slider, stretch=1)
        pbar.addWidget(self.preview_frame_label)
        pbar.addWidget(QLabel("FPS:"))
        pbar.addWidget(self.fps_spin)
        pbar.addWidget(open_preview_btn)
        layout.addLayout(pbar)

        self.preview_path_label = QLabel("")
        self.preview_path_label.setObjectName("MutedLabel")
        self.preview_path_label.setWordWrap(True)
        layout.addWidget(self.preview_path_label)
        return w

    def refresh_capabilities(self) -> None:
        self.cap_banner.update_status(self._caps.get("ultralytics"), require_available=True)

    @staticmethod
    def _make_table(headers: list[str]) -> QTableWidget:
        tbl = QTableWidget(0, len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return tbl

    def _path_row(
        self,
        form: QFormLayout,
        label: str,
        *,
        dir_mode: bool = False,
        filt: str = "",
    ) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        btn = QPushButton("Browse...")
        if dir_mode:
            btn.clicked.connect(lambda: self._pick_dir(edit))
        else:
            btn.clicked.connect(lambda: self._pick_file(edit, filt))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _pick_dir(self, target: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Folder")
        if d:
            target.setText(d)

    def _pick_file(self, target: QLineEdit, filt: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select File", "", filt)
        if f:
            target.setText(f)

    # ------------------------------------------------------------------
    # Evaluation (runs in selected external venv via orangecv.evaluation.cli)
    # ------------------------------------------------------------------

    def run_evaluation(self, *, custom_predict_fn: PredictFn | None = None) -> None:
        media_path = self.media_edit.text().strip()
        if not media_path:
            self.status_label.setText("Select an image, video, or folder first.")
            return
        model_path = self.model_edit.text().strip()
        if custom_predict_fn is None and not model_path:
            self.status_label.setText("Select a local YOLO .pt model file.")
            return

        gt_dir = self.gt_edit.text().strip() or None
        out_dir = self.out_edit.text().strip() or None
        yaml_path = self.yaml_edit.text().strip() or None

        if custom_predict_fn is None:
            ul_status = self._caps.get("ultralytics")
            if not ul_status.is_available:
                QMessageBox.information(
                    self,
                    "Ultralytics Unavailable",
                    f"{ul_status.reason}\n\n"
                    "Select an environment with Ultralytics in Environments, or install '.[yolo]'.",
                )
                self.status_label.setText("Evaluation skipped: Ultralytics unavailable.")
                return

        cfg = EvaluationConfig(
            iou_thresh=float(self.iou_spin.value()),
            conf_thresh=float(self.conf_spin.value()),
            class_aware=self.class_aware_check.isChecked(),
            output_dir=out_dir,
        )
        device: str | int = 0 if self.device_combo.currentText() == "0" else "cpu"
        use_track = self.track_check.isChecked()

        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setValue(0)
        self.status_label.setText("Starting evaluation...")

        if custom_predict_fn is not None:
            schema: ClassSchema | None = None
            if yaml_path and Path(yaml_path).is_file():
                with contextlib.suppress(OSError, ValueError, TypeError):
                    schema = load_class_schema_from_yaml(yaml_path)

            def _work_inproc(
                progress_cb, cancel_event
            ) -> tuple[EvaluationReport, str | None, float]:
                source = open_media_source(media_path)
                try:
                    rep = evaluate_sequence(
                        source,
                        custom_predict_fn,
                        gt_dir=gt_dir,
                        schema=schema,
                        config=cfg,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )
                    return rep, cfg.save_video_path, 30.0
                finally:
                    source.close()

            self._active_handle = self._jobs.submit(
                "eval_sequence",
                _work_inproc,
                inject_hooks=True,
                on_progress=self._on_progress,
                on_result=self._on_job_result,
                on_error=self._on_error,
                on_finished=self._on_finished,
            )
            return

        # Subprocess mode: execute using the user's selected Python interpreter
        active_exe = (
            self._env_service.active_interpreter
            if self._env_service is not None
            else sys.executable
        )
        is_single_img = (
            Path(media_path).is_file()
            and Path(media_path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        ext = ".png" if is_single_img else ".mp4"
        if out_dir:
            preview_target = Path(out_dir) / f"annotated_preview{ext}"
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="kushaksha_eval_"))
            preview_target = tmp_dir / f"annotated_preview{ext}"
            self._preview_temp_files.append(tmp_dir)

        tmp_cfg_dir = Path(tempfile.mkdtemp(prefix="kushaksha_eval_cfg_"))
        cfg_file = tmp_cfg_dir / "config.json"
        report_file = tmp_cfg_dir / "report.json"
        cfg_payload = {
            "media_path": media_path,
            "model_path": model_path,
            "gt_dir": gt_dir,
            "yaml_path": yaml_path,
            "output_dir": out_dir,
            "preview_path": str(preview_target),
            "device": device,
            "use_track": use_track,
            "iou_thresh": float(cfg.iou_thresh),
            "conf_thresh": float(cfg.conf_thresh or 0.25),
            "class_aware": bool(cfg.class_aware),
        }
        cfg_file.write_text(json.dumps(cfg_payload), encoding="utf-8")
        orangecv_src = str(Path(orangecv.__file__).resolve().parent.parent)
        self.status_label.setText(f"Running in {Path(active_exe).parent.parent.name}...")

        def _work_subprocess(
            progress_cb, cancel_event
        ) -> tuple[EvaluationReport, str | None, float]:
            env = sanitize_env(overrides={"PYTHONPATH": orangecv_src})
            proc = subprocess.Popen(
                [
                    active_exe,
                    "-m",
                    "orangecv.evaluation.cli",
                    "--config",
                    str(cfg_file),
                    "--report-out",
                    str(report_file),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            tail_lines: list[str] = []
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    if cancel_event.is_set():
                        proc.terminate()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=3)
                        if proc.poll() is None:
                            proc.kill()
                        raise RuntimeError("Evaluation cancelled by user.")
                    line = raw_line.strip()
                    if line.startswith("KUSHAKSHA_PROGRESS "):
                        with contextlib.suppress(json.JSONDecodeError, KeyError, ValueError):
                            ev = json.loads(line.split(" ", 1)[1])
                            progress_cb(int(ev.get("pct", 0)), str(ev.get("msg", "")))
                    elif line:
                        tail_lines.append(line)
                        if len(tail_lines) > 40:
                            tail_lines.pop(0)
                rc = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()

            if rc != 0:
                detail = "\n".join(tail_lines[-15:]) or f"Subprocess exited with code {rc}"
                raise RuntimeError(detail)
            if not report_file.is_file():
                raise RuntimeError("Evaluation finished without writing a report file.")
            payload = json.loads(report_file.read_text(encoding="utf-8"))
            return deserialize_report(payload)

        self._active_handle = self._jobs.submit(
            "eval_sequence",
            _work_subprocess,
            inject_hooks=True,
            on_progress=self._on_progress,
            on_result=self._on_job_result,
            on_error=self._on_error,
            on_finished=self._on_finished,
        )

    def _on_job_result(self, payload: Any) -> None:
        if isinstance(payload, tuple) and len(payload) == 3:
            report, preview_path, preview_fps = payload
            self.display_report(report, preview_path=preview_path, preview_fps=preview_fps)
        else:
            self.display_report(payload)

    def _cancel_eval(self) -> None:
        if self._active_handle is not None:
            self._active_handle.cancel()
            self.status_label.setText("Cancelling...")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self.status_label.setText(msg)

    def _on_error(self, message: str, _tb: str) -> None:
        self.status_label.setText(f"Error: {message.splitlines()[-1]}")
        QMessageBox.warning(self, "Evaluation Error", message)

    def _on_finished(self, _name: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._active_handle = None

    def display_report(
        self,
        report: EvaluationReport,
        *,
        preview_path: str | None = None,
        preview_fps: float = 30.0,
    ) -> None:
        self._last_report = report
        ov = report.overall
        self.summary_label.setText(
            f"Frames: {ov.get('total_frames_evaluated', 0)} · "
            f"TP={ov.get('tp', 0)} FP={ov.get('fp', 0)} FN={ov.get('fn', 0)} · "
            f"P={ov.get('precision', 0.0):.3f} R={ov.get('recall', 0.0):.3f} "
            f"F1={ov.get('f1', 0.0):.3f}"
        )

        self.class_table.setRowCount(len(report.per_class))
        for row, (cname, m) in enumerate(sorted(report.per_class.items())):
            vals = [cname, m["tp"], m["fp"], m["fn"], m["precision"], m["recall"], m["f1"]]
            for col, v in enumerate(vals):
                self.class_table.setItem(row, col, QTableWidgetItem(str(v)))

        self.temporal_table.setRowCount(len(report.temporal))
        for row, t in enumerate(report.temporal):
            vals = [
                t.track_id,
                t.class_id if t.class_id is not None else "—",
                t.frames_visible,
                t.frames_detected,
                t.consistency,
                t.flicker_count,
                t.center_jitter_var,
            ]
            for col, v in enumerate(vals):
                self.temporal_table.setItem(row, col, QTableWidgetItem(str(v)))

        self.failure_table.setRowCount(len(report.failure_events))
        for row, ev in enumerate(report.failure_events):
            self.failure_table.setItem(row, 0, QTableWidgetItem(ev.event_type))
            self.failure_table.setItem(
                row, 1, QTableWidgetItem(str(ev.frame_idx) if ev.frame_idx is not None else "")
            )
            self.failure_table.setItem(row, 2, QTableWidgetItem(ev.frame_id or ""))
            self.failure_table.setItem(row, 3, QTableWidgetItem(ev.track_id or ""))
            self.failure_table.setItem(row, 4, QTableWidgetItem(str(ev.details)))

        self.progress.setValue(100)
        if preview_path and Path(preview_path).is_file():
            self.load_preview(preview_path, fps=preview_fps)
            self.tabs.setCurrentIndex(0)
        self.status_label.setText("Evaluation complete.")

    # ------------------------------------------------------------------
    # Video / Image Inference Preview Player
    # ------------------------------------------------------------------

    def _open_preview_dialog(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Open Annotated Video or Image",
            "",
            "Media (*.mp4 *.avi *.mov *.mkv *.webm *.png *.jpg *.jpeg);;All Files (*)",
        )
        if f:
            self.load_preview(f)

    def load_preview(self, path: str | Path, *, fps: float | None = None) -> None:
        self._stop_preview()
        self._close_preview_cap()
        self._preview_image = None
        p = Path(path)
        if not p.is_file():
            self.preview_path_label.setText(f"Preview file not found: {p}")
            return
        self._preview_path = str(p)
        self.preview_path_label.setText(f"Preview: {p}")

        if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            img = cv2.imread(str(p))
            if img is None:
                self.preview_label.setText(f"Could not read image: {p.name}")
                return
            self._preview_image = img
            self._preview_frame_count = 1
            self._preview_idx = 0
            self.play_btn.setEnabled(False)
            self.stop_preview_btn.setEnabled(False)
            self.preview_slider.setEnabled(False)
            self.preview_slider.setRange(0, 0)
            self.preview_frame_label.setText("Frame 1 / 1")
            self._render_bgr_frame(img)
            return

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            self.preview_label.setText(f"Could not open video: {p.name}")
            return
        self._preview_cap = cap
        native_fps = float(fps if fps and fps > 0 else (cap.get(cv2.CAP_PROP_FPS) or 30.0))
        self.fps_spin.setValue(max(1, min(120, int(round(native_fps)))))
        count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._preview_frame_count = count
        self._preview_idx = 0
        self.play_btn.setEnabled(count > 1)
        self.stop_preview_btn.setEnabled(count > 1)
        self.preview_slider.setEnabled(count > 1)
        self.preview_slider.blockSignals(True)
        self.preview_slider.setRange(0, max(0, count - 1))
        self.preview_slider.setValue(0)
        self.preview_slider.blockSignals(False)
        self._show_video_frame(0)

    def _show_video_frame(self, idx: int) -> None:
        if self._preview_cap is None:
            return
        self._preview_cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = self._preview_cap.read()
        if not ok or frame is None:
            return
        self._preview_idx = idx
        self._render_bgr_frame(frame)
        self.preview_frame_label.setText(f"Frame {idx + 1} / {self._preview_frame_count}")
        self.preview_slider.blockSignals(True)
        self.preview_slider.setValue(idx)
        self.preview_slider.blockSignals(False)

    def _render_bgr_frame(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.play_btn.setText("Play")
            return
        if self._preview_cap is None or self._preview_frame_count <= 1:
            return
        if self._preview_idx >= self._preview_frame_count - 1:
            self._show_video_frame(0)
        self._play_timer.start(max(10, int(1000 / max(1, self.fps_spin.value()))))
        self.play_btn.setText("Pause")

    def _stop_preview(self) -> None:
        self._play_timer.stop()
        self.play_btn.setText("Play")
        if self._preview_cap is not None and self._preview_frame_count > 0:
            self._show_video_frame(0)

    def _advance_preview_frame(self) -> None:
        if self._preview_cap is None:
            self._stop_preview()
            return
        nxt = self._preview_idx + 1
        if nxt >= self._preview_frame_count:
            self._play_timer.stop()
            self.play_btn.setText("Play")
            return
        self._show_video_frame(nxt)

    def _on_slider_changed(self, value: int) -> None:
        if self._preview_cap is not None:
            self._show_video_frame(value)

    def _on_fps_changed(self, fps: int) -> None:
        if self._play_timer.isActive():
            self._play_timer.setInterval(max(10, int(1000 / max(1, fps))))

    def _close_preview_cap(self) -> None:
        if self._preview_cap is not None:
            self._preview_cap.release()
            self._preview_cap = None

    def _on_failure_double_clicked(self, item: QTableWidgetItem) -> None:
        row = item.row()
        fidx_item = self.failure_table.item(row, 1)
        if fidx_item is None or not fidx_item.text().strip():
            return
        media_path = self.media_edit.text().strip()
        if not media_path:
            return
        self.open_frame_requested.emit(media_path, int(fidx_item.text()))
