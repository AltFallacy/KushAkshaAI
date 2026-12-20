# SPDX-License-Identifier: Apache-2.0

"""Structured, version-aware YOLO configuration widget with 8 expandable groups."""

from __future__ import annotations

import json
from typing import Any

from orangecv.training.yolo_schema import (
    YOLO_GROUPS,
    YOLO_OPERATIONS,
    YOLO_TASKS,
    YoloOperationConfig,
    YoloParamSpec,
    build_effective_args,
    default_values_for,
    diff_yolo_configs,
    load_yolo_config,
    save_yolo_config,
    specs_for,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolBox,
    QVBoxLayout,
    QWidget,
)


class _OptNumberEdit(QWidget):
    """Numeric control allowing `None` (unchecked) or a typed int/float value."""

    def __init__(self, spec: YoloParamSpec, value: Any) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.enable_check = QCheckBox("Set")
        self.enable_check.setChecked(value is not None)
        if spec.kind == "opt_int":
            self.spin: QSpinBox | QDoubleSpinBox = QSpinBox()
            self.spin.setRange(
                int(spec.min_val if spec.min_val is not None else 0),
                int(spec.max_val if spec.max_val is not None else 100000),
            )
            self.spin.setSingleStep(int(spec.step))
            if value is not None:
                self.spin.setValue(int(value))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(4)
            self.spin.setRange(
                float(spec.min_val if spec.min_val is not None else 0.0),
                float(spec.max_val if spec.max_val is not None else 100000.0),
            )
            self.spin.setSingleStep(float(spec.step))
            if value is not None:
                self.spin.setValue(float(value))
        self.spin.setEnabled(value is not None)
        self.enable_check.toggled.connect(self.spin.setEnabled)
        row.addWidget(self.enable_check)
        row.addWidget(self.spin, stretch=1)

    def value(self) -> int | float | None:
        if not self.enable_check.isChecked():
            return None
        return self.spin.value()


class YoloConfigWidget(QWidget):
    """Dynamic Ultralytics YOLO configuration panel across Train/Val/Predict/Export."""

    def __init__(
        self,
        *,
        installed_defaults: dict[str, Any] | None = None,
        ultralytics_version: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._installed_defaults = installed_defaults
        self._ul_version = ultralytics_version
        self._operation = "train"
        self._task = "detect"
        self._values: dict[str, Any] = default_values_for(
            self._operation, self._task, installed_defaults=self._installed_defaults
        )
        self._controls: dict[str, Any] = {}
        self._imported_extra_keys: dict[str, Any] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Header controls: Operation | Task | Advanced | Config actions
        top = QHBoxLayout()
        self.op_combo = QComboBox()
        self.op_combo.addItems(list(YOLO_OPERATIONS))
        self.op_combo.currentTextChanged.connect(self._on_op_or_task_changed)

        self.task_combo = QComboBox()
        self.task_combo.addItems(list(YOLO_TASKS))
        self.task_combo.currentTextChanged.connect(self._on_op_or_task_changed)

        self.adv_check = QCheckBox("Advanced")
        self.adv_check.toggled.connect(lambda _c: self._rebuild_groups())

        self.ver_label = QLabel(
            f"Ultralytics: {self._ul_version}"
            if self._ul_version
            else "Ultralytics: fallback schema"
        )
        self.ver_label.setObjectName("StatusPill")

        top.addWidget(QLabel("Operation:"))
        top.addWidget(self.op_combo)
        top.addWidget(QLabel("Task:"))
        top.addWidget(self.task_combo)
        top.addWidget(self.adv_check)
        top.addWidget(self.ver_label)
        top.addStretch()
        root.addLayout(top)

        actions = QHBoxLayout()
        for label, slot in (
            ("Save Config", self.save_config_dialog),
            ("Load Config", self.load_config_dialog),
            ("Duplicate", self.duplicate_config_dialog),
            ("Compare...", self.compare_config_dialog),
            ("Reset Defaults", self.reset_to_defaults),
            ("Inspect Effective Args", self.show_effective_args_dialog),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            actions.addWidget(btn)
        actions.addStretch()
        root.addLayout(actions)

        self.toolbox = QToolBox()
        root.addWidget(self.toolbox, stretch=1)

        self._rebuild_groups()

    def set_ultralytics_schema(
        self, installed_defaults: dict[str, Any] | None, version: str | None
    ) -> None:
        self._installed_defaults = installed_defaults
        self._ul_version = version
        self.ver_label.setText(
            f"Ultralytics: {version}" if version else "Ultralytics: fallback schema"
        )
        self._rebuild_groups()

    def _on_op_or_task_changed(self) -> None:
        self._capture_current_values()
        self._operation = self.op_combo.currentText()
        self._task = self.task_combo.currentText()
        fresh = default_values_for(
            self._operation, self._task, installed_defaults=self._installed_defaults
        )
        for k, v in self._values.items():
            if k in fresh:
                fresh[k] = v
        self._values = fresh
        self._rebuild_groups()

    def _capture_current_values(self) -> None:
        for name, getter in self._controls.items():
            self._values[name] = getter()

    def current_config(self) -> YoloOperationConfig:
        self._capture_current_values()
        merged = dict(self._imported_extra_keys)
        merged.update(self._values)
        return YoloOperationConfig(
            operation=self._operation,
            task=self._task,
            values=merged,
            ultralytics_version=self._ul_version,
        )

    def reset_to_defaults(self) -> None:
        self._imported_extra_keys.clear()
        self._values = default_values_for(
            self._operation, self._task, installed_defaults=self._installed_defaults
        )
        self._rebuild_groups()

    def apply_config(self, cfg: YoloOperationConfig) -> None:
        self._operation = cfg.operation
        self._task = cfg.task
        self.op_combo.blockSignals(True)
        self.task_combo.blockSignals(True)
        self.op_combo.setCurrentText(cfg.operation)
        self.task_combo.setCurrentText(cfg.task)
        self.op_combo.blockSignals(False)
        self.task_combo.blockSignals(False)

        defaults = default_values_for(
            cfg.operation, cfg.task, installed_defaults=self._installed_defaults
        )
        self._imported_extra_keys = {k: v for k, v in cfg.values.items() if k not in defaults}
        defaults.update({k: v for k, v in cfg.values.items() if k in defaults})
        self._values = defaults
        self._rebuild_groups()

    def _rebuild_groups(self) -> None:
        while self.toolbox.count() > 0:
            w = self.toolbox.widget(0)
            self.toolbox.removeItem(0)
            if w is not None:
                w.deleteLater()
        self._controls.clear()

        specs = specs_for(
            self._operation,
            self._task,
            include_advanced=self.adv_check.isChecked(),
            installed_defaults=self._installed_defaults,
        )
        by_group: dict[str, list[YoloParamSpec]] = {g: [] for g in YOLO_GROUPS}
        for spec in specs:
            by_group.setdefault(spec.group, []).append(spec)

        for group_name in YOLO_GROUPS:
            items = by_group.get(group_name, [])
            if not items:
                continue
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            container = QWidget()
            form = QFormLayout(container)
            form.setContentsMargins(10, 10, 10, 10)
            form.setSpacing(6)
            for spec in items:
                val = self._values.get(spec.name, spec.default)
                widget, getter = self._build_control(spec, val)
                widget.setToolTip(spec.description)
                lbl = QLabel(f"{spec.name}:")
                lbl.setToolTip(spec.description)
                form.addRow(lbl, widget)
                self._controls[spec.name] = getter
            scroll.setWidget(container)
            self.toolbox.addItem(scroll, f"{group_name} ({len(items)})")

    def _build_control(self, spec: YoloParamSpec, val: Any) -> tuple[QWidget, Any]:
        if spec.kind == "bool":
            cb = QCheckBox()
            cb.setChecked(bool(val))
            return cb, cb.isChecked
        if spec.kind == "int":
            sb = QSpinBox()
            sb.setRange(
                int(spec.min_val if spec.min_val is not None else -100000),
                int(spec.max_val if spec.max_val is not None else 100000),
            )
            sb.setSingleStep(int(spec.step))
            sb.setValue(int(val if val is not None else spec.default))
            return sb, sb.value
        if spec.kind == "float":
            dsb = QDoubleSpinBox()
            dsb.setDecimals(5)
            dsb.setRange(
                float(spec.min_val if spec.min_val is not None else -10000.0),
                float(spec.max_val if spec.max_val is not None else 10000.0),
            )
            dsb.setSingleStep(float(spec.step))
            dsb.setValue(float(val if val is not None else spec.default))
            return dsb, dsb.value
        if spec.kind in ("opt_int", "opt_float"):
            opt = _OptNumberEdit(spec, val)
            return opt, opt.value
        if spec.kind == "choice":
            combo = QComboBox()
            combo.addItems(list(spec.choices))
            combo.setCurrentText(str(val))
            return combo, combo.currentText
        if spec.kind in ("path_file", "path_dir"):
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 0, 0, 0)
            edit = QLineEdit("" if val is None else str(val))
            btn = QPushButton("...")
            btn.setMaximumWidth(34)
            if spec.kind == "path_dir":
                btn.clicked.connect(lambda: self._pick_dir(edit))
            else:
                btn.clicked.connect(lambda: self._pick_file(edit))
            row.addWidget(edit)
            row.addWidget(btn)
            return row_w, lambda e=edit: e.text().strip()

        edit = QLineEdit("" if val is None else str(val))
        return edit, lambda e=edit: e.text().strip()

    def _pick_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Directory")
        if d:
            edit.setText(d)

    def _pick_file(self, edit: QLineEdit) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select File")
        if f:
            edit.setText(f)

    def save_config_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save YOLO Config",
            f"yolo_{self._operation}_{self._task}.yaml",
            "YAML/JSON (*.yaml *.yml *.json)",
        )
        if not path:
            return
        save_yolo_config(self.current_config(), path)

    def duplicate_config_dialog(self) -> None:
        self.save_config_dialog()

    def load_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load YOLO Config", "", "YAML/JSON (*.yaml *.yml *.json)"
        )
        if not path:
            return
        try:
            cfg = load_yolo_config(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Load Failed", str(exc))
            return
        self.apply_config(cfg)
        _, unsupported = build_effective_args(cfg, installed_defaults=self._installed_defaults)
        if unsupported:
            QMessageBox.warning(
                self,
                "Unsupported Parameters Detected",
                "The loaded config includes parameters unsupported in this environment:\n- "
                + "\n- ".join(unsupported),
            )

    def compare_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Compare With Config File", "", "YAML/JSON (*.yaml *.yml *.json)"
        )
        if not path:
            return
        try:
            other = load_yolo_config(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Compare Failed", str(exc))
            return
        diffs = diff_yolo_configs(self.current_config(), other)
        text = (
            "No differences found."
            if not diffs
            else "\n".join(f"{k}: current={a!r}  vs  file={b!r}" for k, (a, b) in diffs.items())
        )
        self._show_text_dialog("Compare YOLO Configs", text)

    def show_effective_args_dialog(self) -> None:
        cfg = self.current_config()
        effective, unsupported = build_effective_args(
            cfg, installed_defaults=self._installed_defaults
        )
        lines = [f"Operation: {cfg.operation} | Task: {cfg.task}"]
        if unsupported:
            lines.append("\n[UNSUPPORTED PARAMETERS]")
            lines.extend(f"  - {u}" for u in unsupported)
        lines.append("\n[EFFECTIVE ULTRALYTICS ARGUMENTS]")
        lines.append(json.dumps(effective, indent=2, default=str))
        self._show_text_dialog("Effective Ultralytics Arguments", "\n".join(lines))

    def _show_text_dialog(self, title: str, text: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(560, 420)
        lay = QVBoxLayout(dlg)
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setPlainText(text)
        lay.addWidget(box)
        dlg.exec()
