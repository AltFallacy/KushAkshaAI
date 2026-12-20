# SPDX-License-Identifier: Apache-2.0

"""Standalone Hardware Monitoring Dashboard (CPU/RAM + optional NVML GPU)."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.hardware_monitor import (
    HardwareMonitorService,
    SystemSnapshot,
    TrainingMetricsSnapshot,
)


def _fmt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}{suffix}"


class _MetricCard(QFrame):
    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        self.title_label = QLabel(label)
        self.title_label.setObjectName("MutedLabel")
        self.value_label = QLabel("—")
        self.value_label.setObjectName("MetricValue")
        self.sub_label = QLabel("")
        self.sub_label.setObjectName("MutedLabel")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.bar)
        layout.addWidget(self.sub_label)

    def update_metric(self, value_text: str, percent: float | None, sub_text: str = "") -> None:
        self.value_label.setText(value_text)
        self.sub_label.setText(sub_text)
        if percent is None:
            self.bar.setVisible(False)
        else:
            self.bar.setVisible(True)
            self.bar.setValue(max(0, min(100, int(round(percent)))))


class HardwareDashboardWidget(QWidget):
    """Independent system & NVIDIA monitoring dashboard with optional training metrics slot."""

    def __init__(
        self,
        monitor: HardwareMonitorService,
        *,
        poll_interval_ms: int = 1500,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._monitor = monitor
        self._timer = QTimer(self)
        self._timer.setInterval(max(250, poll_interval_ms))
        self._timer.timeout.connect(self.refresh)

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        header = QHBoxLayout()
        title = QLabel("Hardware Monitoring")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch()
        self.refresh_btn = QPushButton("Refresh Now")
        self.refresh_btn.clicked.connect(self.refresh)
        self.toggle_btn = QPushButton("Pause Polling")
        self.toggle_btn.clicked.connect(self._toggle_polling)
        header.addWidget(self.refresh_btn)
        header.addWidget(self.toggle_btn)
        root.addLayout(header)

        self.status_banner = QLabel("")
        self.status_banner.setObjectName("MutedLabel")
        self.status_banner.setWordWrap(True)
        root.addWidget(self.status_banner)

        # Metric cards grid
        grid = QGridLayout()
        grid.setSpacing(12)
        self.cpu_card = _MetricCard("CPU Usage")
        self.ram_card = _MetricCard("System RAM")
        self.gpu_util_card = _MetricCard("GPU Utilization")
        self.vram_card = _MetricCard("VRAM Usage")
        self.temp_card = _MetricCard("GPU Temperature")
        self.power_card = _MetricCard("GPU Power")
        grid.addWidget(self.cpu_card, 0, 0)
        grid.addWidget(self.ram_card, 0, 1)
        grid.addWidget(self.gpu_util_card, 0, 2)
        grid.addWidget(self.vram_card, 1, 0)
        grid.addWidget(self.temp_card, 1, 1)
        grid.addWidget(self.power_card, 1, 2)
        root.addLayout(grid)

        # GPU identity bar
        self.gpu_info_card = QFrame()
        self.gpu_info_card.setObjectName("Card")
        info_layout = QVBoxLayout(self.gpu_info_card)
        info_layout.setContentsMargins(16, 12, 16, 12)
        self.gpu_info_label = QLabel("GPU: Detecting...")
        self.gpu_info_label.setWordWrap(True)
        info_layout.addWidget(self.gpu_info_label)
        root.addWidget(self.gpu_info_card)

        # Active GPU processes
        proc_card = QFrame()
        proc_card.setObjectName("Card")
        proc_layout = QVBoxLayout(proc_card)
        proc_layout.setContentsMargins(16, 12, 16, 12)
        proc_title = QLabel("Active GPU Processes")
        proc_title.setObjectName("SectionTitle")
        proc_layout.addWidget(proc_title)

        self.proc_table = QTableWidget(0, 3)
        self.proc_table.setHorizontalHeaderLabels(["PID", "Process", "VRAM (MiB)"])
        self.proc_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.proc_table.verticalHeader().setVisible(False)
        ph = self.proc_table.horizontalHeader()
        ph.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        ph.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        proc_layout.addWidget(self.proc_table)
        root.addWidget(proc_card, stretch=1)

        # Training Studio real-metrics slot (strictly decoupled from NVML)
        train_card = QFrame()
        train_card.setObjectName("Card")
        train_layout = QVBoxLayout(train_card)
        train_layout.setContentsMargins(16, 12, 16, 12)
        train_title = QLabel("Active Training Session Metrics (From Training Studio)")
        train_title.setObjectName("SectionTitle")
        self.train_label = QLabel(
            "No active training session connected. Hardware metrics above come directly from "
            "psutil / NVML; training loss, mAP, epoch, and ETA appear only from real callbacks."
        )
        self.train_label.setObjectName("MutedLabel")
        self.train_label.setWordWrap(True)
        train_layout.addWidget(train_title)
        train_layout.addWidget(self.train_label)
        root.addWidget(train_card)

        self.refresh()
        self._timer.start()

    def set_poll_interval(self, interval_ms: int) -> None:
        self._timer.setInterval(max(250, interval_ms))

    def _toggle_polling(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self.toggle_btn.setText("Resume Polling")
        else:
            self._timer.start()
            self.toggle_btn.setText("Pause Polling")

    def refresh(self) -> SystemSnapshot:
        snap = self._monitor.snapshot()
        self.cpu_card.update_metric(
            f"{snap.cpu_percent:.1f}%",
            snap.cpu_percent,
            f"{snap.cpu_count_logical} logical cores",
        )
        self.ram_card.update_metric(
            f"{snap.ram_used_mb / 1024.0:.1f} / {snap.ram_total_mb / 1024.0:.1f} GiB",
            snap.ram_percent,
            f"{snap.ram_percent:.1f}% used",
        )

        if snap.nvml_available and snap.gpus:
            gpu = snap.gpus[0]
            self.status_banner.setText(f"NVML active · Driver {snap.driver_version or 'unknown'}")
            arch = f" · Architecture: {gpu.architecture}" if gpu.architecture else ""
            extra = f" (+{len(snap.gpus) - 1} more GPU(s))" if len(snap.gpus) > 1 else ""
            self.gpu_info_label.setText(f"GPU {gpu.index}: {gpu.name}{arch}{extra}")

            vram_pct = (
                gpu.used_vram_mb / gpu.total_vram_mb * 100.0 if gpu.total_vram_mb > 0 else 0.0
            )
            self.gpu_util_card.update_metric(
                _fmt(gpu.gpu_utilization_pct, "%", 0),
                gpu.gpu_utilization_pct,
                f"Mem Ctrl: {_fmt(gpu.memory_utilization_pct, '%', 0)}",
            )
            self.vram_card.update_metric(
                f"{gpu.used_vram_mb:.0f} / {gpu.total_vram_mb:.0f} MiB",
                vram_pct,
                f"Free: {gpu.free_vram_mb:.0f} MiB",
            )
            self.temp_card.update_metric(_fmt(gpu.temperature_c, " °C", 0), None, "GPU die")
            power_pct = (
                gpu.power_draw_w / gpu.power_limit_w * 100.0
                if gpu.power_draw_w is not None and gpu.power_limit_w
                else None
            )
            self.power_card.update_metric(
                _fmt(gpu.power_draw_w, " W", 1),
                power_pct,
                f"Limit: {_fmt(gpu.power_limit_w, ' W', 0)}",
            )

            self.proc_table.setRowCount(len(gpu.processes))
            for row, proc in enumerate(gpu.processes):
                self.proc_table.setItem(row, 0, QTableWidgetItem(str(proc.pid)))
                self.proc_table.setItem(row, 1, QTableWidgetItem(proc.name))
                mem_txt = f"{proc.used_memory_mb:.1f}" if proc.used_memory_mb is not None else "—"
                self.proc_table.setItem(row, 2, QTableWidgetItem(mem_txt))
        else:
            self.status_banner.setText(snap.nvml_status_message or "CPU-only mode.")
            self.gpu_info_label.setText(
                "No active NVIDIA GPU telemetry. CPU and RAM monitoring remain operational."
            )
            self.gpu_util_card.update_metric("—", None, "NVML unavailable")
            self.vram_card.update_metric("—", None, "NVML unavailable")
            self.temp_card.update_metric("—", None, "NVML unavailable")
            self.power_card.update_metric("—", None, "NVML unavailable")
            self.proc_table.setRowCount(0)

        self._render_training(self._monitor.active_training_metrics)
        return snap

    def _render_training(self, metrics: TrainingMetricsSnapshot | None) -> None:
        if metrics is None:
            self.train_label.setText(
                "No active training session connected. Hardware metrics above come directly from "
                "psutil / NVML; training loss, mAP, epoch, and ETA appear only from real callbacks."
            )
            return
        parts = [
            f"Run: {metrics.run_name}",
            f"Epoch: {metrics.epoch}/{metrics.total_epochs}",
        ]
        if metrics.batch is not None and metrics.total_batches is not None:
            parts.append(f"Batch: {metrics.batch}/{metrics.total_batches}")
        if metrics.train_loss is not None:
            parts.append(f"Train Loss: {metrics.train_loss:.4f}")
        if metrics.val_loss is not None:
            parts.append(f"Val Loss: {metrics.val_loss:.4f}")
        if metrics.map50 is not None:
            parts.append(f"mAP@50: {metrics.map50:.4f}")
        if metrics.learning_rate is not None:
            parts.append(f"LR: {metrics.learning_rate:.6g}")
        self.train_label.setText("  |  ".join(parts))

    def stop_polling(self) -> None:
        self._timer.stop()
