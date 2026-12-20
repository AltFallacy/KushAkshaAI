# SPDX-License-Identifier: Apache-2.0

"""Configurable Class Manager panel (taxonomy-independent, per-project schemas)."""

from __future__ import annotations

from orangecv.annotation.class_map import (
    load_class_schema,
    load_class_schema_from_yaml,
    save_class_schema,
)
from orangecv.core.types import DEFAULT_CLASS_PALETTE, ClassDefinition, ClassSchema
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


def _color_icon(hex_color: str) -> QIcon:
    pix = QPixmap(14, 14)
    c = QColor(hex_color)
    pix.fill(c if c.isValid() else QColor("#FF6B35"))
    return QIcon(pix)


class _ClassEditDialog(QDialog):
    """Modal editor for adding or updating a ClassDefinition."""

    def __init__(
        self,
        existing: ClassDefinition | None = None,
        *,
        suggested_id: int = 0,
        suggested_color: str = "#FF6B35",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Class" if existing else "Add Class")
        self._color = existing.color if existing else suggested_color

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.id_spin = QSpinBox()
        self.id_spin.setRange(0, 99999)
        self.id_spin.setValue(existing.class_id if existing else suggested_id)
        if existing is not None:
            self.id_spin.setEnabled(False)
        form.addRow("Class ID:", self.id_spin)

        self.name_edit = QLineEdit(existing.name if existing else "")
        self.name_edit.setPlaceholderText("e.g. crack, cell, drone, pedestrian...")
        form.addRow("Name:", self.name_edit)

        color_row = QHBoxLayout()
        self.color_btn = QPushButton(self._color)
        self.color_btn.setIcon(_color_icon(self._color))
        self.color_btn.clicked.connect(self._pick_color)
        color_row.addWidget(self.color_btn)
        color_row.addStretch()
        form.addRow("Color:", color_row)

        self.shortcut_edit = QLineEdit(existing.shortcut or "" if existing else "")
        self.shortcut_edit.setMaxLength(1)
        self.shortcut_edit.setPlaceholderText("Optional single key")
        form.addRow("Shortcut:", self.shortcut_edit)

        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _pick_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._color), self, "Choose Class Color")
        if chosen.isValid():
            self._color = chosen.name().upper()
            self.color_btn.setText(self._color)
            self.color_btn.setIcon(_color_icon(self._color))

    def _validate_and_accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "Invalid Class", "Class name cannot be empty.")
            return
        self.accept()

    def build_definition(self) -> ClassDefinition:
        sc = self.shortcut_edit.text().strip() or None
        return ClassDefinition(
            class_id=int(self.id_spin.value()),
            name=self.name_edit.text().strip(),
            color=self._color,
            shortcut=sc,
        )


class ClassManagerWidget(QWidget):
    """UI panel managing custom class IDs, names, colors, and YOLO YAML import."""

    active_class_changed = Signal(int)
    schema_changed = Signal()
    relabel_requested = Signal(int)

    def __init__(self, schema: ClassSchema | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._schema = schema if schema is not None else ClassSchema(name="project")
        self._active_class_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        header = QLabel("Classes")
        header.setObjectName("SectionTitle")
        layout.addWidget(header)

        self.class_list = QListWidget()
        self.class_list.currentItemChanged.connect(self._on_current_changed)
        layout.addWidget(self.class_list, stretch=1)

        row1 = QHBoxLayout()
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_class_dialog)
        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self._edit_selected_dialog)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self._delete_selected)
        row1.addWidget(add_btn)
        row1.addWidget(edit_btn)
        row1.addWidget(del_btn)
        layout.addLayout(row1)

        relabel_btn = QPushButton("Apply Class to Selected")
        relabel_btn.clicked.connect(self._emit_relabel)
        layout.addWidget(relabel_btn)

        row2 = QHBoxLayout()
        import_yaml_btn = QPushButton("Import YAML")
        import_yaml_btn.clicked.connect(self._import_yaml_dialog)
        load_json_btn = QPushButton("Load JSON")
        load_json_btn.clicked.connect(self._load_json_dialog)
        save_json_btn = QPushButton("Save JSON")
        save_json_btn.clicked.connect(self._save_json_dialog)
        row2.addWidget(import_yaml_btn)
        row2.addWidget(load_json_btn)
        row2.addWidget(save_json_btn)
        layout.addLayout(row2)

        self.refresh()

    @property
    def schema(self) -> ClassSchema:
        return self._schema

    def set_schema(self, schema: ClassSchema) -> None:
        self._schema = schema
        self.refresh()
        self.schema_changed.emit()

    def active_class_id(self) -> int | None:
        return self._active_class_id

    def active_color(self) -> str:
        if self._active_class_id is None:
            return "#FF6B35"
        return self._schema.color_for(self._active_class_id)

    def select_class_id(self, class_id: int) -> None:
        for i in range(self.class_list.count()):
            item = self.class_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == class_id:
                self.class_list.setCurrentRow(i)
                return

    def select_by_index(self, idx: int) -> bool:
        if 0 <= idx < self.class_list.count():
            self.class_list.setCurrentRow(idx)
            return True
        return False

    def cycle_next_class(self) -> None:
        count = self.class_list.count()
        if count == 0:
            return
        cur = self.class_list.currentRow()
        self.class_list.setCurrentRow((cur + 1) % count)

    def refresh(self) -> None:
        prev_id = self._active_class_id
        self.class_list.blockSignals(True)
        self.class_list.clear()
        selected_row = 0
        for row, cdef in enumerate(self._schema.sorted_classes()):
            sc = f" [{cdef.shortcut}]" if cdef.shortcut else ""
            item = QListWidgetItem(_color_icon(cdef.color), f"{cdef.class_id}: {cdef.name}{sc}")
            item.setData(Qt.ItemDataRole.UserRole, cdef.class_id)
            self.class_list.addItem(item)
            if cdef.class_id == prev_id:
                selected_row = row
        self.class_list.blockSignals(False)

        if self.class_list.count() > 0:
            self.class_list.setCurrentRow(selected_row)
            self._active_class_id = int(
                self.class_list.currentItem().data(Qt.ItemDataRole.UserRole)
            )
        else:
            self._active_class_id = None

    def _on_current_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            self._active_class_id = None
            return
        cid = int(current.data(Qt.ItemDataRole.UserRole))
        self._active_class_id = cid
        self.active_class_changed.emit(cid)

    def _add_class_dialog(self) -> None:
        existing_ids = set(self._schema.classes.keys())
        suggested_id = 0
        while suggested_id in existing_ids:
            suggested_id += 1
        color = DEFAULT_CLASS_PALETTE[len(existing_ids) % len(DEFAULT_CLASS_PALETTE)]
        dlg = _ClassEditDialog(suggested_id=suggested_id, suggested_color=color, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            cdef = dlg.build_definition()
            if cdef.class_id in self._schema.classes:
                QMessageBox.warning(
                    self,
                    "Duplicate ID",
                    f"Class ID {cdef.class_id} already exists.",
                )
                return
            self._schema.add_class(cdef)
            self._active_class_id = cdef.class_id
            self.refresh()
            self.schema_changed.emit()

    def _edit_selected_dialog(self) -> None:
        if self._active_class_id is None:
            return
        existing = self._schema.get(self._active_class_id)
        if existing is None:
            return
        dlg = _ClassEditDialog(existing=existing, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._schema.add_class(dlg.build_definition(), overwrite=True)
            self.refresh()
            self.schema_changed.emit()

    def _delete_selected(self) -> None:
        if self._active_class_id is None:
            return
        self._schema.remove_class(self._active_class_id)
        self.refresh()
        self.schema_changed.emit()

    def _emit_relabel(self) -> None:
        if self._active_class_id is not None:
            self.relabel_requested.emit(self._active_class_id)

    def _import_yaml_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import YOLO data.yaml", "", "YAML Files (*.yaml *.yml)"
        )
        if not path:
            return
        try:
            schema = load_class_schema_from_yaml(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))
            return
        self.set_schema(schema)

    def _load_json_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Class Schema JSON", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            schema = load_class_schema(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Load Failed", str(exc))
            return
        self.set_schema(schema)

    def _save_json_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Class Schema JSON", "classes.json", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            save_class_schema(self._schema, path)
        except OSError as exc:
            QMessageBox.warning(self, "Save Failed", str(exc))
