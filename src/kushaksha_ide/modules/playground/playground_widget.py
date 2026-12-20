# SPDX-License-Identifier: Apache-2.0

"""CV Playground: OpenCV/OrangeCV pipeline builder, live preview, and Python export."""

from __future__ import annotations

import numpy as np
import orangecv as ocv
from orangecv.pipeline.codegen import generate_python_script
from orangecv.pipeline.nodes import BUILTIN_STAGES, PipelineStage
from orangecv.pipeline.runner import PipelineResult, run_pipeline
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


def _to_pixmap(img: np.ndarray) -> QPixmap:
    if img.ndim == 2:
        rgb = np.ascontiguousarray(ocv.convert_color(img, "gray", "rgb"))
    else:
        rgb = np.ascontiguousarray(ocv.bgr_to_rgb(img))
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def _make_synthetic_demo_image() -> np.ndarray:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :] = (30, 34, 42)
    ocv.draw_bbox(img, (30, 30, 140, 130), color=(26, 107, 255), thickness=-1, in_place=True)
    ocv.draw_circle(img, (230, 110), 50, color=(180, 220, 40), thickness=4, in_place=True)
    ocv.draw_text(
        img,
        "OrangeCV",
        (45, 200),
        color=(255, 255, 255),
        font_scale=1.0,
        thickness=2,
        in_place=True,
    )
    return img


class PlaygroundWidget(QWidget):
    """Interactive OpenCV/OrangeCV pipeline playground (zero PyTorch required)."""

    export_code_requested = Signal(str, str)  # (title, code)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._input_image: np.ndarray = _make_synthetic_demo_image()
        self._input_path: str = "image.png"
        self._stages: list[PipelineStage] = []
        self._last_result: PipelineResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        bar = QHBoxLayout()
        open_btn = QPushButton("Open Image...")
        open_btn.clicked.connect(self._open_image_dialog)
        demo_btn = QPushButton("Synthetic Demo")
        demo_btn.clicked.connect(self._load_synthetic)

        self.stage_combo = QComboBox()
        for op_id, spec in BUILTIN_STAGES.items():
            self.stage_combo.addItem(spec.display_name, op_id)
        add_btn = QPushButton("Add Stage")
        add_btn.setObjectName("PrimaryButton")
        add_btn.clicked.connect(self.add_selected_stage)

        export_btn = QPushButton("Export to Python IDE")
        export_btn.clicked.connect(self.export_to_editor)

        for w in (open_btn, demo_btn, self.stage_combo, add_btn, export_btn):
            bar.addWidget(w)
        bar.addStretch()
        self.timing_label = QLabel("Total: 0.0 ms")
        self.timing_label.setObjectName("StatusPill")
        bar.addWidget(self.timing_label)
        root.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Pipeline stage list + dynamic params
        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Pipeline Stages"))
        self.stage_list = QListWidget()
        self.stage_list.currentRowChanged.connect(self._rebuild_param_editor)
        ll.addWidget(self.stage_list, stretch=2)

        s_btns = QHBoxLayout()
        rem_btn = QPushButton("Remove")
        rem_btn.clicked.connect(self.remove_selected_stage)
        clr_btn = QPushButton("Clear")
        clr_btn.clicked.connect(self.clear_stages)
        s_btns.addWidget(rem_btn)
        s_btns.addWidget(clr_btn)
        ll.addLayout(s_btns)

        ll.addWidget(QLabel("Stage Parameters"))
        self.param_container = QWidget()
        self.param_form = QFormLayout(self.param_container)
        ll.addWidget(self.param_container, stretch=2)
        splitter.addWidget(left)

        # Right: Original vs Processed previews
        right = QFrame()
        right.setObjectName("Card")
        rl = QHBoxLayout(right)
        self.orig_view = self._make_preview_label("Original")
        self.proc_view = self._make_preview_label("Processed")
        rl.addWidget(self.orig_view, stretch=1)
        rl.addWidget(self.proc_view, stretch=1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, stretch=1)

        self.run_and_preview()

    @staticmethod
    def _make_preview_label(title: str) -> QLabel:
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setMinimumSize(200, 180)
        return lbl

    def set_image(self, image_bgr: np.ndarray, *, path: str = "image.png") -> None:
        self._input_image = image_bgr
        self._input_path = path
        self.run_and_preview()

    def add_selected_stage(self) -> None:
        op_id = str(self.stage_combo.currentData())
        self.add_stage(op_id)

    def add_stage(self, op_id: str) -> None:
        spec = BUILTIN_STAGES[op_id]
        params = {p.name: p.default for p in spec.params}
        self._stages.append(PipelineStage(op_id=op_id, params=params))
        self.stage_list.addItem(QListWidgetItem(spec.display_name))
        self.stage_list.setCurrentRow(len(self._stages) - 1)
        self.run_and_preview()

    def remove_selected_stage(self) -> None:
        row = self.stage_list.currentRow()
        if 0 <= row < len(self._stages):
            self._stages.pop(row)
            self.stage_list.takeItem(row)
            self.run_and_preview()

    def clear_stages(self) -> None:
        self._stages.clear()
        self.stage_list.clear()
        self._rebuild_param_editor(-1)
        self.run_and_preview()

    def _rebuild_param_editor(self, row: int) -> None:
        while self.param_form.rowCount() > 0:
            self.param_form.removeRow(0)
        if not (0 <= row < len(self._stages)):
            return
        stage = self._stages[row]
        spec = BUILTIN_STAGES[stage.op_id]
        for param in spec.params:
            val = stage.params.get(param.name, param.default)
            if param.kind == "int":
                sb = QSpinBox()
                sb.setRange(int(param.minimum), int(param.maximum))
                sb.setSingleStep(int(param.step))
                sb.setValue(int(val))
                sb.valueChanged.connect(
                    lambda v, s=stage, k=param.name: self._update_param(s, k, v)
                )
                self.param_form.addRow(param.label + ":", sb)
            elif param.kind == "float":
                dsb = QDoubleSpinBox()
                dsb.setRange(float(param.minimum), float(param.maximum))
                dsb.setSingleStep(float(param.step))
                dsb.setValue(float(val))
                dsb.valueChanged.connect(
                    lambda v, s=stage, k=param.name: self._update_param(s, k, v)
                )
                self.param_form.addRow(param.label + ":", dsb)
            elif param.kind == "choice":
                cb = QComboBox()
                cb.addItems(list(param.choices))
                cb.setCurrentText(str(val))
                cb.currentTextChanged.connect(
                    lambda v, s=stage, k=param.name: self._update_param(s, k, v)
                )
                self.param_form.addRow(param.label + ":", cb)

    def _update_param(self, stage: PipelineStage, key: str, value) -> None:
        stage.params[key] = value
        self.run_and_preview()

    def run_and_preview(self) -> PipelineResult:
        res = run_pipeline(self._input_image, self._stages)
        self._last_result = res
        self.timing_label.setText(f"Total: {res.total_ms:.2f} ms ({len(res.timings)} stage(s))")

        orig_pix = _to_pixmap(self._input_image)
        proc_pix = _to_pixmap(res.output_image)
        self.orig_view.setPixmap(
            orig_pix.scaled(
                360,
                280,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.proc_view.setPixmap(
            proc_pix.scaled(
                360,
                280,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        return res

    def export_to_editor(self) -> str:
        code = generate_python_script(self._stages, image_path=self._input_path)
        self.export_code_requested.emit("playground_pipeline.py", code)
        return code

    def _open_image_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)"
        )
        if path:
            try:
                img = ocv.read_image(path)
            except (FileNotFoundError, OSError) as exc:
                QMessageBox.warning(self, "Open Failed", str(exc))
                return
            self.set_image(img, path=path)

    def _load_synthetic(self) -> None:
        self.set_image(_make_synthetic_demo_image(), path="synthetic_demo.png")
