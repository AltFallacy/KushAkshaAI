# SPDX-License-Identifier: Apache-2.0

"""Timeline / frame navigation bar for image folders and video streams."""

from __future__ import annotations

from orangecv.core.types import ClassSchema
from orangecv.media.timecode import format_timestamp
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)


class TimelineBar(QWidget):
    """Bottom scrubber with prev/next/play/jump controls and optional class filter."""

    index_requested = Signal(int)
    play_toggled = Signal()
    goto_requested = Signal()
    filter_class_changed = Signal(object)  # int | None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        self.prev_btn = QPushButton("Prev")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.play_btn = QPushButton("Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.play_toggled.emit)
        self.next_btn = QPushButton("Next")
        self.next_btn.clicked.connect(lambda: self._step(1))
        self.goto_btn = QPushButton("Go To...")
        self.goto_btn.clicked.connect(self.goto_requested.emit)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_slider_changed)

        self.pos_label = QLabel("0 / 0")
        self.pos_label.setObjectName("StatusPill")

        self.dirty_label = QLabel("")
        self.dirty_label.setObjectName("StatusPill")
        self.dirty_label.setVisible(False)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem("All Classes", None)
        self.filter_combo.currentIndexChanged.connect(
            lambda: self.filter_class_changed.emit(self.filter_combo.currentData())
        )

        layout.addWidget(self.prev_btn)
        layout.addWidget(self.play_btn)
        layout.addWidget(self.next_btn)
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(self.pos_label)
        layout.addWidget(self.dirty_label)
        layout.addWidget(self.goto_btn)
        layout.addWidget(QLabel("Filter:"))
        layout.addWidget(self.filter_combo)

        self._total = 0
        self._current = 0
        self._is_video = False

    def configure(self, total: int, *, is_video: bool) -> None:
        self._total = max(0, total)
        self._is_video = is_video
        self.play_btn.setEnabled(is_video and self._total > 0)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self._total - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._current = 0
        self._update_label(timestamp_ms=None)

    def set_position(
        self,
        index: int,
        *,
        timestamp_ms: float | None = None,
        dirty: bool = False,
    ) -> None:
        self._current = max(0, min(max(0, self._total - 1), index))
        self.slider.blockSignals(True)
        self.slider.setValue(self._current)
        self.slider.blockSignals(False)
        self._update_label(timestamp_ms=timestamp_ms)
        self.set_dirty(dirty)

    def set_dirty(self, dirty: bool) -> None:
        self.dirty_label.setVisible(dirty)
        self.dirty_label.setText("● Unsaved" if dirty else "")

    def set_playing(self, playing: bool) -> None:
        self.play_btn.setText("Pause" if playing else "Play")

    def update_class_filter(self, schema: ClassSchema) -> None:
        current_data = self.filter_combo.currentData()
        self.filter_combo.blockSignals(True)
        self.filter_combo.clear()
        self.filter_combo.addItem("All Classes", None)
        restore_idx = 0
        for row, cdef in enumerate(schema.sorted_classes(), start=1):
            self.filter_combo.addItem(f"{cdef.class_id}: {cdef.name}", cdef.class_id)
            if cdef.class_id == current_data:
                restore_idx = row
        self.filter_combo.setCurrentIndex(restore_idx)
        self.filter_combo.blockSignals(False)

    def _step(self, delta: int) -> None:
        if self._total <= 0:
            return
        target = max(0, min(self._total - 1, self._current + delta))
        if target != self._current:
            self.index_requested.emit(target)

    def _on_slider_changed(self, value: int) -> None:
        if value != self._current:
            self.index_requested.emit(value)

    def _update_label(self, *, timestamp_ms: float | None) -> None:
        if self._total <= 0:
            self.pos_label.setText("0 / 0")
            return
        base = f"{self._current + 1} / {self._total}"
        if self._is_video and timestamp_ms is not None:
            base += f" ({format_timestamp(timestamp_ms)})"
        self.pos_label.setText(base)
