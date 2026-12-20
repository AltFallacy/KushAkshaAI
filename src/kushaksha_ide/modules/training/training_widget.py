# SPDX-License-Identifier: Apache-2.0

"""Training Studio: full Ultralytics operations + custom PyTorch runner + live metrics."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyqtgraph as pg
from orangecv.training.config import TrainingRunConfig, build_training_command
from orangecv.training.metrics_log import (
    TrainingMetricPoint,
    parse_jsonl_metrics,
    parse_ultralytics_results_csv,
)
from orangecv.training.yolo_schema import build_ultralytics_op_command
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.environment_service import EnvironmentService
from kushaksha_ide.core.hardware_monitor import HardwareMonitorService, TrainingMetricsSnapshot
from kushaksha_ide.core.jobs import SubprocessRunner
from kushaksha_ide.core.workspace import ProjectWorkspace
from kushaksha_ide.modules.training.yolo_config_widget import YoloConfigWidget
from kushaksha_ide.ui.module_host import CapabilityBannerSlot


class TrainingStudioWidget(QWidget):
    """Independent PyTorch / Ultralytics training & YOLO operations studio."""

    def __init__(
        self,
        capability_registry: CapabilityRegistry,
        hardware_monitor: HardwareMonitorService,
        *,
        get_python_exe: Callable[[], str] | None = None,
        environment_service: EnvironmentService | None = None,
        on_open_settings: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._workspace_root: Path | None = None
        self._caps = capability_registry
        self._hw_monitor = hardware_monitor
        self._env_service = environment_service
        self._get_python = get_python_exe or (lambda: sys.executable)
        self._runner = SubprocessRunner(self)
        self._runner.stdout_received.connect(self._append_log)
        self._runner.stderr_received.connect(self._append_log)
        self._runner.finished.connect(self._on_finished)
        self._runner.error_occurred.connect(lambda e: self._append_log(f"\n[ERROR] {e}\n"))

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1500)
        self._poll_timer.timeout.connect(self.poll_metrics_file)
        self._run_start_time: float | None = None
        self._active_project_dir = "runs"
        self._active_run_name = "exp"
        self._active_epochs = 100

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        title = QLabel("Training & YOLO Operations Studio")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        self.cap_banner = CapabilityBannerSlot(on_configure=on_open_settings)
        root.addWidget(self.cap_banner)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Runner Mode:"))
        self.mode_stack: QStackedWidget
        self.framework_combo = QComboBox()
        self.framework_combo.addItems(["ultralytics", "custom_script"])
        self.framework_combo.currentIndexChanged.connect(
            lambda idx: self.mode_stack.setCurrentIndex(idx)
        )
        mode_row.addWidget(self.framework_combo)
        self.start_btn = QPushButton("Run Operation")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self.start_training)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        self.status_label = QLabel("Idle.")
        self.status_label.setObjectName("MutedLabel")
        mode_row.addWidget(self.start_btn)
        mode_row.addWidget(self.stop_btn)
        mode_row.addWidget(self.status_label)
        mode_row.addStretch()
        root.addLayout(mode_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Mode stack (Ultralytics full schema vs Custom PyTorch script)
        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        self.mode_stack = QStackedWidget()

        schema_info = (
            self._env_service.active_info.ultralytics_schema
            if self._env_service is not None
            else None
        )
        self.yolo_config = YoloConfigWidget(
            installed_defaults=schema_info.get("defaults") if schema_info else None,
            ultralytics_version=schema_info.get("version") if schema_info else None,
        )
        self.mode_stack.addWidget(self.yolo_config)

        custom_w = QWidget()
        cform = QFormLayout(custom_w)
        self.script_edit = self._file_row(cform, "Python Script:", "Python (*.py)")
        self.custom_runs_edit = self._dir_row(cform, "Metrics Dir:")
        self.custom_runs_edit.setText("runs")
        self.custom_run_name_edit = QLineEdit("exp")
        cform.addRow("Run Name:", self.custom_run_name_edit)
        self.custom_args_edit = QLineEdit()
        self.custom_args_edit.setPlaceholderText("Optional CLI flags e.g. --epochs 20")
        cform.addRow("Extra Args:", self.custom_args_edit)
        self.mode_stack.addWidget(custom_w)
        ll.addWidget(self.mode_stack)
        splitter.addWidget(left)

        # Right: Live loss/mAP curves + Console
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.loss_plot = pg.PlotWidget(title="Loss")
        self.loss_plot.setBackground("#14161B")
        self.loss_plot.addLegend()
        self.map_plot = pg.PlotWidget(title="Validation mAP")
        self.map_plot.setBackground("#14161B")
        self.map_plot.addLegend()
        charts = QHBoxLayout()
        charts.addWidget(self.loss_plot)
        charts.addWidget(self.map_plot)
        rl.addLayout(charts, stretch=2)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText(
            "Training / validation / export subprocess stdout & stderr..."
        )
        rl.addWidget(self.log_box, stretch=1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        self.refresh_capabilities()

    def set_workspace(self, workspace: ProjectWorkspace | None) -> None:
        self._workspace_root = workspace.root_path if workspace is not None else None

    def refresh_capabilities(self) -> None:
        self.cap_banner.update_status(self._caps.get("pytorch"), require_available=False)
        if self._env_service is not None:
            schema = self._env_service.active_info.ultralytics_schema
            if schema:
                self.yolo_config.set_ultralytics_schema(
                    schema.get("defaults"), schema.get("version")
                )
            else:
                self.yolo_config.set_ultralytics_schema(None, None)

    def _file_row(self, form: QFormLayout, label: str, filt: str) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_file(edit, filt))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _dir_row(self, form: QFormLayout, label: str) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_dir(edit))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _pick_file(self, target: QLineEdit, filt: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select File", "", filt)
        if f:
            target.setText(f)

    def _pick_dir(self, target: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Folder")
        if d:
            target.setText(d)

    def start_training(self) -> None:
        if self._runner.is_running:
            return
        exe = self._get_python().strip() or sys.executable
        mode = self.framework_combo.currentText()
        try:
            if mode == "ultralytics":
                ycfg = self.yolo_config.current_config()
                schema = (
                    self._env_service.active_info.ultralytics_schema
                    if self._env_service is not None
                    else None
                )
                installed_defaults = schema.get("defaults") if schema else None
                argv, unsupported = build_ultralytics_op_command(
                    exe, ycfg, installed_defaults=installed_defaults
                )
                if unsupported:
                    QMessageBox.warning(
                        self,
                        "Unsupported Parameters",
                        "Unsupported parameters will not be passed:\n- " + "\n- ".join(unsupported),
                    )
                self._active_project_dir = str(ycfg.values.get("project", "runs") or "runs")
                self._active_run_name = str(ycfg.values.get("name", "exp") or "exp")
                self._active_epochs = int(ycfg.values.get("epochs", 100) or 100)
                label = f"{ycfg.operation}/{ycfg.task} ({self._active_run_name})"
            else:
                extra = self.custom_args_edit.text().split()
                ccfg = TrainingRunConfig(
                    framework="custom_script",
                    model_or_script=self.script_edit.text().strip(),
                    project_dir=self.custom_runs_edit.text().strip() or "runs",
                    run_name=self.custom_run_name_edit.text().strip() or "exp",
                    extra_args=extra,
                )
                argv = build_training_command(exe, ccfg)
                self._active_project_dir = ccfg.project_dir
                self._active_run_name = ccfg.run_name
                self._active_epochs = ccfg.epochs
                label = f"custom_script ({self._active_run_name})"
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Config", str(exc))
            return

        self._run_start_time = time.perf_counter()
        self.log_box.clear()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText(f"Running {label}...")
        self._runner.start(argv[0], argv[1:])
        self._poll_timer.start()

    def stop_training(self) -> None:
        self._runner.terminate()

    def poll_metrics_file(self) -> None:
        run_dir = Path(self._active_project_dir) / self._active_run_name
        csv_path = run_dir / "results.csv"
        jsonl_path = run_dir / "metrics.jsonl"
        points: list[TrainingMetricPoint] = []
        if csv_path.is_file():
            points = parse_ultralytics_results_csv(csv_path)
        elif jsonl_path.is_file():
            points = parse_jsonl_metrics(jsonl_path)
        if points:
            self.update_metrics_points(
                points, run_name=self._active_run_name, total_epochs=self._active_epochs
            )

    def update_metrics_points(
        self,
        points: list[TrainingMetricPoint],
        *,
        run_name: str,
        total_epochs: int,
    ) -> None:
        if not points:
            return
        epochs = [p.epoch for p in points]
        self.loss_plot.clear()
        tr = [
            (e, p.train_loss)
            for e, p in zip(epochs, points, strict=False)
            if p.train_loss is not None
        ]
        vl = [
            (e, p.val_loss) for e, p in zip(epochs, points, strict=False) if p.val_loss is not None
        ]
        if tr:
            self.loss_plot.plot(
                [x for x, _ in tr],
                [y for _, y in tr],
                pen=pg.mkPen("#FF6B1A", width=2),
                name="train",
            )
        if vl:
            self.loss_plot.plot(
                [x for x, _ in vl], [y for _, y in vl], pen=pg.mkPen("#38BDF8", width=2), name="val"
            )

        self.map_plot.clear()
        m50 = [(e, p.map50) for e, p in zip(epochs, points, strict=False) if p.map50 is not None]
        if m50:
            self.map_plot.plot(
                [x for x, _ in m50],
                [y for _, y in m50],
                pen=pg.mkPen("#2ECC71", width=2),
                name="mAP@50",
            )

        latest = points[-1]
        elapsed = (
            latest.elapsed_seconds
            if latest.elapsed_seconds is not None
            else (time.perf_counter() - self._run_start_time if self._run_start_time else None)
        )
        eta: float | None = None
        if elapsed and latest.epoch > 0 and total_epochs > latest.epoch:
            eta = (elapsed / latest.epoch) * (total_epochs - latest.epoch)

        self._hw_monitor.set_training_metrics(
            TrainingMetricsSnapshot(
                run_name=run_name,
                epoch=latest.epoch,
                total_epochs=total_epochs,
                train_loss=latest.train_loss,
                val_loss=latest.val_loss,
                precision=latest.precision,
                recall=latest.recall,
                map50=latest.map50,
                map50_95=latest.map50_95,
                learning_rate=latest.learning_rate,
                elapsed_seconds=elapsed,
                eta_seconds=eta,
            )
        )

    def _on_finished(self, code: int) -> None:
        self._poll_timer.stop()
        self.poll_metrics_file()
        self._hw_monitor.set_training_metrics(None)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText(f"Finished (exit code {code}).")

    def _append_log(self, text: str) -> None:
        self.log_box.insertPlainText(text)
