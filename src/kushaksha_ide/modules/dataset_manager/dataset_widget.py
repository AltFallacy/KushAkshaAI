# SPDX-License-Identifier: Apache-2.0

"""Dataset Manager widget: creation, health audit, preview, split, sample, modify, convert."""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyqtgraph as pg
from orangecv.annotation.class_map import load_class_schema_from_yaml
from orangecv.annotation.yolo_codec import load_yolo_labels
from orangecv.core.drawing import draw_bbox, draw_polygon
from orangecv.core.io import SUPPORTED_IMAGE_EXTENSIONS, read_image
from orangecv.core.types import BBox, ClassDefinition, ClassSchema, Polygon, TaxonomyMap
from orangecv.datasets.ops import (
    DatasetOpResult,
    coco_json_to_yolo,
    conditional_sample_copy,
    copy_images_and_labels,
    create_dataset_structure,
    filter_dataset,
    find_duplicate_images,
    merge_datasets,
    move_images_and_labels,
    remap_dataset_classes,
    remove_images_and_labels,
    reorganize_dataset_split,
    yolo_to_coco_json,
)
from orangecv.datasets.validator import DatasetHealthReport, validate_dataset
from orangecv.datasets.yaml_io import save_data_yaml
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kushaksha_ide.core.jobs import JobHandle, JobManager
from kushaksha_ide.core.workspace import ProjectWorkspace

_PAGE_SIZE = 50


def _parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.replace(";", ",").split(","):
        s = part.strip()
        if s:
            out.append(int(s))
    return out


def _parse_taxonomy_map(text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for part in text.replace(";", ",").split(","):
        s = part.strip()
        if not s or ":" not in s:
            continue
        left, right = s.split(":", 1)
        mapping[int(left.strip())] = int(right.strip())
    return mapping


def _parse_class_definitions(text: str) -> ClassSchema:
    classes: list[ClassDefinition] = []
    for idx, part in enumerate(text.split(",")):
        s = part.strip()
        if not s:
            continue
        if ":" in s:
            cid_s, name = s.split(":", 1)
            classes.append(ClassDefinition(class_id=int(cid_s.strip()), name=name.strip()))
        else:
            classes.append(ClassDefinition(class_id=idx, name=s))
    return ClassSchema(name="dataset", classes={c.class_id: c for c in classes})


class DatasetManagerWidget(QWidget):
    """Independent dataset inspection and organization module (zero DL deps)."""

    def __init__(self, job_manager: JobManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._jobs = job_manager
        self._schema = ClassSchema(name="dataset")
        self._active_cancel_event: threading.Event | None = None
        self._active_job: JobHandle | None = None
        self._browse_files: list[Path] = []
        self._browse_page = 0
        self._workspace_root: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Dataset Manager")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Create, inspect, browse, split, filter, remap, merge, and convert YOLO/COCO datasets "
            "with zero deep learning dependencies."
        )
        sub.setObjectName("MutedLabel")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col, stretch=1)

        self.load_root_btn = QPushButton("Load Dataset Root...")
        self.load_root_btn.clicked.connect(self._load_dataset_root)
        self.create_ds_btn = QPushButton("New Dataset Structure...")
        self.create_ds_btn.setObjectName("PrimaryButton")
        self.create_ds_btn.clicked.connect(self._open_create_dialog)
        header.addWidget(self.load_root_btn)
        header.addWidget(self.create_ds_btn)
        root.addLayout(header)

        # Path selectors
        path_card = QFrame()
        path_card.setObjectName("Card")
        pform = QFormLayout(path_card)
        pform.setContentsMargins(16, 10, 16, 10)
        self.images_edit = self._make_dir_row(pform, "Images Dir:")
        self.labels_edit = self._make_dir_row(pform, "Labels Dir:")
        self.yaml_edit = self._make_file_row(pform, "data.yaml (opt):", "YAML (*.yaml *.yml)")
        root.addWidget(path_card)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_audit_tab(), "Health & Stats")
        self.tabs.addTab(self._build_browse_tab(), "Browse & Preview")
        self.tabs.addTab(self._build_split_tab(), "Split Dataset")
        self.tabs.addTab(self._build_sample_tab(), "Copy / Move / Sample")
        self.tabs.addTab(self._build_modify_tab(), "Modify & Convert")
        self.tabs.addTab(self._build_yaml_tab(), "data.yaml")
        root.addWidget(self.tabs, stretch=1)

        self.status_label = QLabel("Select dataset folders or load a dataset root to begin.")
        self.status_label.setObjectName("MutedLabel")
        root.addWidget(self.status_label)

    def set_workspace(self, workspace: ProjectWorkspace | None) -> None:
        self._workspace_root = workspace.root_path if workspace is not None else None
        if (
            workspace is not None
            and workspace.dataset_dir
            and Path(workspace.dataset_dir).is_dir()
            and not self.images_edit.text().strip()
        ):
            self.load_dataset_root(workspace.dataset_dir)

    # ------------------------------------------------------------------
    # Shared path pickers
    # ------------------------------------------------------------------

    def _make_dir_row(self, form: QFormLayout, label: str) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_dir(edit))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _make_file_row(self, form: QFormLayout, label: str, filt: str) -> QLineEdit:
        row = QHBoxLayout()
        edit = QLineEdit()
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_file(edit, filt))
        row.addWidget(edit)
        row.addWidget(btn)
        form.addRow(label, row)
        return edit

    def _pick_dir(self, target: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Directory")
        if d:
            target.setText(d)

    def _pick_file(self, target: QLineEdit, filt: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select File", "", filt)
        if f:
            target.setText(f)

    # ------------------------------------------------------------------
    # Dataset root loader & structure creator
    # ------------------------------------------------------------------

    def _load_dataset_root(self) -> None:
        root_dir = QFileDialog.getExistingDirectory(self, "Select Dataset Root")
        if not root_dir:
            return
        self.load_dataset_root(root_dir)

    def load_dataset_root(self, root_dir: str | Path) -> None:
        """Auto-detect standard YOLO dataset subfolders and data.yaml under root_dir."""
        root = Path(root_dir)
        for cand_img, cand_lbl in (
            (root / "train" / "images", root / "train" / "labels"),
            (root / "images", root / "labels"),
        ):
            if cand_img.is_dir():
                self.images_edit.setText(str(cand_img))
                self.labels_edit.setText(str(cand_lbl))
                break
        for yaml_cand in (root / "data.yaml", root / "dataset.yaml"):
            if yaml_cand.is_file():
                self.yaml_edit.setText(str(yaml_cand))
                self._maybe_load_yaml_schema()
                break
        self.split_src_edit.setText(str(root))
        self.refresh_browse_list()
        self.status_label.setText(f"Loaded dataset root: {root}")

    def _open_create_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Create Standard YOLO Dataset Structure")
        dlg.setMinimumWidth(460)
        layout = QVBoxLayout(dlg)
        form = QFormLayout()
        dir_edit = self._make_dir_row(form, "Target Root:")
        classes_edit = QLineEdit("0:object")
        form.addRow("Classes (id:name, ...):", classes_edit)
        val_combo = QComboBox()
        val_combo.addItems(["val", "valid"])
        form.addRow("Val Folder Name:", val_combo)
        test_chk = QCheckBox("Include test/images and test/labels")
        form.addRow("", test_chk)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        target = dir_edit.text().strip()
        if not target:
            return
        try:
            schema = _parse_class_definitions(classes_edit.text())
            yaml_path = create_dataset_structure(
                target,
                schema,
                val_dir_name=val_combo.currentText(),
                include_test=test_chk.isChecked(),
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Creation Failed", str(exc))
            return
        self._schema = schema
        self.load_dataset_root(target)
        self.status_label.setText(f"Created dataset structure with {yaml_path.name} at {target}.")

    # ------------------------------------------------------------------
    # Tab 1: Health & Stats
    # ------------------------------------------------------------------

    def _build_audit_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.validate_btn = QPushButton("Validate Health")
        self.validate_btn.setObjectName("PrimaryButton")
        self.validate_btn.clicked.connect(self.run_validation)
        self.dup_btn = QPushButton("Find Duplicate Images")
        self.dup_btn.clicked.connect(self.run_duplicate_scan)
        self.summary_label = QLabel("No audit run yet.")
        self.summary_label.setObjectName("MutedLabel")
        top.addWidget(self.validate_btn)
        top.addWidget(self.dup_btn)
        top.addWidget(self.summary_label, stretch=1)
        layout.addLayout(top)

        split = QHBoxLayout()
        self.stats_table = QTableWidget(0, 3)
        self.stats_table.setHorizontalHeaderLabels(["Class ID", "Name", "Instances"])
        self.stats_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats_table.verticalHeader().setVisible(False)
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        split.addWidget(self.stats_table, stretch=2)

        self.plot_widget = pg.PlotWidget(title="Class Distribution")
        self.plot_widget.setBackground("#14161B")
        self.plot_widget.setLabel("left", "Instances")
        self.plot_widget.setLabel("bottom", "Class ID")
        split.addWidget(self.plot_widget, stretch=3)
        layout.addLayout(split, stretch=1)

        self.issues_label = QLabel("")
        self.issues_label.setWordWrap(True)
        self.issues_label.setObjectName("MutedLabel")
        layout.addWidget(self.issues_label)
        return w

    # ------------------------------------------------------------------
    # Tab 2: Browse & Preview (paged, lazy-loaded)
    # ------------------------------------------------------------------

    def _build_browse_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        bar = QHBoxLayout()
        refresh_btn = QPushButton("Refresh File List")
        refresh_btn.clicked.connect(self.refresh_browse_list)
        self.prev_page_btn = QPushButton("Prev Page")
        self.prev_page_btn.clicked.connect(lambda: self._step_page(-1))
        self.next_page_btn = QPushButton("Next Page")
        self.next_page_btn.clicked.connect(lambda: self._step_page(1))
        self.page_label = QLabel("Page 0 / 0")
        self.page_label.setObjectName("MutedLabel")
        bar.addWidget(refresh_btn)
        bar.addWidget(self.prev_page_btn)
        bar.addWidget(self.next_page_btn)
        bar.addWidget(self.page_label)
        bar.addStretch()
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.browse_list = QListWidget()
        self.browse_list.currentRowChanged.connect(self._on_browse_selected)
        splitter.addWidget(self.browse_list)

        preview_container = QWidget()
        pv_layout = QVBoxLayout(preview_container)
        self.preview_label = QLabel("Select an image to preview annotations.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(320, 240)
        self.preview_info = QLabel("")
        self.preview_info.setObjectName("MutedLabel")
        pv_layout.addWidget(self.preview_label, stretch=1)
        pv_layout.addWidget(self.preview_info)
        splitter.addWidget(preview_container)
        splitter.setSizes([240, 520])
        layout.addWidget(splitter, stretch=1)
        return w

    # ------------------------------------------------------------------
    # Tab 3: Split Dataset
    # ------------------------------------------------------------------

    def _build_split_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        form = QFormLayout()
        self.split_src_edit = self._make_dir_row(form, "Source Dataset Root:")
        self.split_out_edit = self._make_dir_row(form, "Output Dataset Root:")
        self.train_ratio_spin = QDoubleSpinBox()
        self.train_ratio_spin.setRange(0.1, 0.99)
        self.train_ratio_spin.setSingleStep(0.05)
        self.train_ratio_spin.setValue(0.8)
        form.addRow("Train Ratio:", self.train_ratio_spin)
        self.test_ratio_spin = QDoubleSpinBox()
        self.test_ratio_spin.setRange(0.0, 0.5)
        self.test_ratio_spin.setSingleStep(0.05)
        self.test_ratio_spin.setValue(0.0)
        form.addRow("Test Ratio:", self.test_ratio_spin)
        self.val_name_combo = QComboBox()
        self.val_name_combo.addItems(["val", "valid"])
        form.addRow("Val Folder Name:", self.val_name_combo)
        self.split_seed_spin = QSpinBox()
        self.split_seed_spin.setRange(0, 999999)
        self.split_seed_spin.setValue(42)
        form.addRow("Random Seed:", self.split_seed_spin)

        self.stratified_check = QCheckBox("Stratified split (balance dominant classes)")
        form.addRow("", self.stratified_check)
        self.group_sep_edit = QLineEdit()
        self.group_sep_edit.setPlaceholderText("Optional stem separator, e.g. _frame_")
        form.addRow("Group Separator:", self.group_sep_edit)
        self.split_overwrite_check = QCheckBox("Overwrite existing files in destination")
        form.addRow("", self.split_overwrite_check)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.split_run_btn = QPushButton("Run Split")
        self.split_run_btn.setObjectName("PrimaryButton")
        self.split_run_btn.clicked.connect(self._on_run_split_clicked)
        self.split_cancel_btn = QPushButton("Cancel")
        self.split_cancel_btn.setEnabled(False)
        self.split_cancel_btn.clicked.connect(self._cancel_active_job)
        btn_row.addWidget(self.split_run_btn)
        btn_row.addWidget(self.split_cancel_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        layout.addStretch()
        return w

    # ------------------------------------------------------------------
    # Tab 4: Copy / Move / Sample
    # ------------------------------------------------------------------

    def _build_sample_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        sample_box = QGroupBox("Conditional Sample (Copy by Target Class)")
        sform = QFormLayout(sample_box)
        self.sample_out_edit = self._make_dir_row(sform, "Output Folder:")
        self.sample_class_spin = QSpinBox()
        self.sample_class_spin.setRange(0, 99999)
        sform.addRow("Target Class ID:", self.sample_class_spin)
        self.sample_size_spin = QSpinBox()
        self.sample_size_spin.setRange(1, 1000000)
        self.sample_size_spin.setValue(100)
        sform.addRow("Sample Size:", self.sample_size_spin)
        self.sample_seed_spin = QSpinBox()
        self.sample_seed_spin.setRange(0, 999999)
        self.sample_seed_spin.setValue(42)
        sform.addRow("Random Seed:", self.sample_seed_spin)
        self.sample_overwrite_check = QCheckBox("Overwrite existing destination files")
        sform.addRow("", self.sample_overwrite_check)
        run_btn = QPushButton("Copy Conditional Sample")
        run_btn.setObjectName("PrimaryButton")
        run_btn.clicked.connect(self.run_conditional_sample)
        sform.addRow("", run_btn)
        layout.addWidget(sample_box)

        pair_box = QGroupBox("Copy or Move Matched Image/Label Pairs")
        pform = QFormLayout(pair_box)
        self.pair_out_edit = self._make_dir_row(pform, "Destination Dataset Root:")
        self.pair_limit_spin = QSpinBox()
        self.pair_limit_spin.setRange(0, 1000000)
        self.pair_limit_spin.setValue(0)
        self.pair_limit_spin.setSpecialValueText("All pairs")
        pform.addRow("Sample Limit (0 = all):", self.pair_limit_spin)
        self.pair_overwrite_check = QCheckBox("Overwrite existing destination files")
        pform.addRow("", self.pair_overwrite_check)

        pbtns = QHBoxLayout()
        copy_btn = QPushButton("Copy Pairs")
        copy_btn.setObjectName("PrimaryButton")
        copy_btn.clicked.connect(lambda: self._run_copy_or_move(move=False))
        move_btn = QPushButton("Move Pairs (Destructive)")
        move_btn.clicked.connect(lambda: self._run_copy_or_move(move=True))
        pbtns.addWidget(copy_btn)
        pbtns.addWidget(move_btn)
        pbtns.addStretch()
        pform.addRow("", pbtns)
        layout.addWidget(pair_box)
        layout.addStretch()
        return w

    # ------------------------------------------------------------------
    # Tab 5: Modify & Convert
    # ------------------------------------------------------------------

    def _build_modify_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(10)

        # Merge
        merge_box = QGroupBox("Merge Multiple Datasets")
        mform = QFormLayout(merge_box)
        self.merge_roots_edit = QLineEdit()
        self.merge_roots_edit.setPlaceholderText("Comma-separated dataset root paths")
        mform.addRow("Source Roots:", self.merge_roots_edit)
        self.merge_out_edit = self._make_dir_row(mform, "Output Root:")
        self.merge_prefix_chk = QCheckBox("Prefix filenames on stem collision")
        self.merge_prefix_chk.setChecked(True)
        mform.addRow("", self.merge_prefix_chk)
        merge_btn = QPushButton("Merge Datasets")
        merge_btn.clicked.connect(self._on_merge_datasets)
        mform.addRow("", merge_btn)
        layout.addWidget(merge_box)

        # Filter
        filt_box = QGroupBox("Filter Dataset by Class")
        fform = QFormLayout(filt_box)
        self.filter_out_edit = self._make_dir_row(fform, "Output Root:")
        self.filter_classes_edit = QLineEdit()
        self.filter_classes_edit.setPlaceholderText("e.g. 0, 2 (blank = keep all)")
        fform.addRow("Keep Class IDs:", self.filter_classes_edit)
        self.filter_drop_empty_chk = QCheckBox("Drop images with zero remaining annotations")
        self.filter_drop_empty_chk.setChecked(True)
        fform.addRow("", self.filter_drop_empty_chk)
        filter_btn = QPushButton("Filter Dataset")
        filter_btn.clicked.connect(self._on_filter_dataset)
        fform.addRow("", filter_btn)
        layout.addWidget(filt_box)

        # Remap / Remove classes
        remap_box = QGroupBox("Remap / Merge / Remove Classes")
        rform = QFormLayout(remap_box)
        self.remap_out_labels_edit = self._make_dir_row(rform, "Output Labels Dir:")
        self.remap_map_edit = QLineEdit()
        self.remap_map_edit.setPlaceholderText("e.g. 0:1, 2:1 (old_id:new_id)")
        rform.addRow("Taxonomy Map:", self.remap_map_edit)
        self.remap_remove_edit = QLineEdit()
        self.remap_remove_edit.setPlaceholderText("e.g. 3, 4")
        rform.addRow("Remove Class IDs:", self.remap_remove_edit)
        remap_btn = QPushButton("Remap Classes")
        remap_btn.clicked.connect(self._on_remap_classes)
        rform.addRow("", remap_btn)
        layout.addWidget(remap_box)

        # Delete stems
        del_box = QGroupBox("Remove Selected Image/Label Stems (Destructive)")
        dform = QFormLayout(del_box)
        self.delete_stems_edit = QLineEdit()
        self.delete_stems_edit.setPlaceholderText("Comma-separated stems, e.g. img_001, img_002")
        dform.addRow("Stems to Delete:", self.delete_stems_edit)
        self.del_img_chk = QCheckBox("Delete images")
        self.del_img_chk.setChecked(True)
        self.del_lbl_chk = QCheckBox("Delete labels")
        self.del_lbl_chk.setChecked(True)
        chk_row = QHBoxLayout()
        chk_row.addWidget(self.del_img_chk)
        chk_row.addWidget(self.del_lbl_chk)
        chk_row.addStretch()
        dform.addRow("", chk_row)
        del_btn = QPushButton("Delete Selected Stems...")
        del_btn.clicked.connect(self._on_delete_stems)
        dform.addRow("", del_btn)
        layout.addWidget(del_box)

        # Convert YOLO <-> COCO
        conv_box = QGroupBox("Format Conversion (YOLO <-> COCO JSON)")
        cform = QFormLayout(conv_box)
        self.coco_json_edit = self._make_file_row(cform, "COCO JSON Path:", "JSON (*.json)")
        self.coco_out_labels_edit = self._make_dir_row(cform, "COCO -> YOLO Labels Dir:")
        cbtns = QHBoxLayout()
        y2c_btn = QPushButton("Export Current YOLO -> COCO JSON")
        y2c_btn.clicked.connect(self._on_yolo_to_coco)
        c2y_btn = QPushButton("Convert COCO JSON -> YOLO Labels")
        c2y_btn.clicked.connect(self._on_coco_to_yolo)
        cbtns.addWidget(y2c_btn)
        cbtns.addWidget(c2y_btn)
        cbtns.addStretch()
        cform.addRow("", cbtns)
        layout.addWidget(conv_box)

        layout.addStretch()
        scroll.setWidget(w)
        return scroll

    # ------------------------------------------------------------------
    # Tab 6: data.yaml
    # ------------------------------------------------------------------

    def _build_yaml_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        row = QHBoxLayout()
        load_btn = QPushButton("Load data.yaml")
        load_btn.clicked.connect(self._load_yaml)
        save_btn = QPushButton("Save data.yaml")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self._save_yaml)
        row.addWidget(load_btn)
        row.addWidget(save_btn)
        row.addStretch()
        layout.addLayout(row)

        form = QFormLayout()
        self.yaml_classes_edit = QLineEdit()
        self.yaml_classes_edit.setPlaceholderText("e.g. 0:person, 1:car")
        apply_cls_btn = QPushButton("Apply Class List")
        apply_cls_btn.clicked.connect(self._apply_inline_classes)
        cls_row = QHBoxLayout()
        cls_row.addWidget(self.yaml_classes_edit)
        cls_row.addWidget(apply_cls_btn)
        form.addRow("Classes (id:name, ...):", cls_row)
        layout.addLayout(form)

        self.yaml_info_label = QLabel("Load a data.yaml file or define classes above.")
        self.yaml_info_label.setWordWrap(True)
        self.yaml_info_label.setObjectName("MutedLabel")
        layout.addWidget(self.yaml_info_label)
        layout.addStretch()
        return w

    # ------------------------------------------------------------------
    # Validation & duplicates
    # ------------------------------------------------------------------

    def _maybe_load_yaml_schema(self) -> None:
        yp = self.yaml_edit.text().strip()
        if yp and Path(yp).is_file():
            with contextlib.suppress(OSError, ValueError, TypeError):
                self._schema = load_class_schema_from_yaml(yp)

    def run_validation(self) -> None:
        img_dir = self.images_edit.text().strip()
        lbl_dir = self.labels_edit.text().strip()
        if not img_dir or not lbl_dir:
            self.status_label.setText("Set both Images Dir and Labels Dir first.")
            return
        self._maybe_load_yaml_schema()
        schema = self._schema if self._schema.classes else None
        self.validate_btn.setEnabled(False)
        self.status_label.setText("Validating dataset...")
        self._jobs.submit(
            "dataset_validate",
            validate_dataset,
            img_dir,
            lbl_dir,
            schema=schema,
            check_image_integrity=True,
            on_result=self.display_health_report,
            on_error=lambda msg, _tb: self.status_label.setText(f"Validation failed: {msg}"),
            on_finished=lambda _n: self.validate_btn.setEnabled(True),
        )

    def display_health_report(self, report: DatasetHealthReport) -> None:
        state = "HEALTHY" if report.is_healthy else "ISSUES FOUND"
        self.summary_label.setText(
            f"{state} · {report.total_images} images ({report.annotated_images} annotated, "
            f"{report.unannotated_images} unannotated) · {report.annotation_count} instances · "
            f"{len(report.images_without_labels)} missing · {len(report.orphan_labels)} orphan · "
            f"{len(report.malformed_lines)} malformed · {len(report.corrupted_images)} corrupt"
        )
        self.stats_table.setRowCount(len(report.class_counts))
        xs: list[int] = []
        heights: list[int] = []
        for row, (cid, cnt) in enumerate(report.class_counts.items()):
            self.stats_table.setItem(row, 0, QTableWidgetItem(str(cid)))
            self.stats_table.setItem(row, 1, QTableWidgetItem(self._schema.name_for(cid)))
            self.stats_table.setItem(row, 2, QTableWidgetItem(str(cnt)))
            xs.append(cid)
            heights.append(cnt)

        self.plot_widget.clear()
        if xs:
            bar = pg.BarGraphItem(x=xs, height=heights, width=0.6, brush="#FF6B1A")
            self.plot_widget.addItem(bar)

        notes: list[str] = []
        if report.format_distribution:
            fmts = ", ".join(f"{k}:{v}" for k, v in sorted(report.format_distribution.items()))
            notes.append(f"Formats: {fmts}")
        if report.image_dimensions:
            dims = ", ".join(f"{k}:{v}" for k, v in list(report.image_dimensions.items())[:4])
            notes.append(f"Sizes: {dims}")
        if report.malformed_lines:
            notes.append(f"Malformed: {', '.join(report.malformed_lines[:4])}")
        if report.invalid_class_indices:
            notes.append(f"Invalid class IDs: {', '.join(report.invalid_class_indices[:4])}")
        if report.corrupted_images:
            notes.append(f"Corrupt images: {', '.join(report.corrupted_images[:4])}")
        if report.duplicate_stems:
            notes.append(f"Duplicate stems: {', '.join(report.duplicate_stems[:4])}")
        if report.empty_labels:
            notes.append(f"Empty labels: {len(report.empty_labels)}")
        self.issues_label.setText(" | ".join(notes))
        self.status_label.setText("Validation complete.")

    def run_duplicate_scan(self) -> None:
        img_dir = self.images_edit.text().strip()
        if not img_dir:
            self.status_label.setText("Set Images Dir first.")
            return
        self.dup_btn.setEnabled(False)
        self.status_label.setText("Scanning for exact duplicate images (SHA-256)...")
        self._jobs.submit(
            "dataset_duplicates",
            find_duplicate_images,
            img_dir,
            on_result=self._on_duplicates_found,
            on_error=lambda msg, _tb: self.status_label.setText(f"Duplicate scan failed: {msg}"),
            on_finished=lambda _n: self.dup_btn.setEnabled(True),
        )

    def _on_duplicates_found(self, groups: list[list[Path]]) -> None:
        if not groups:
            self.issues_label.setText("No duplicate images found.")
            self.status_label.setText("Duplicate scan complete: 0 groups.")
            return
        preview = "; ".join(" == ".join(p.name for p in g[:3]) for g in groups[:5])
        self.issues_label.setText(f"Duplicate groups ({len(groups)}): {preview}")
        self.status_label.setText(f"Found {len(groups)} duplicate image group(s).")

    # ------------------------------------------------------------------
    # Browse & Preview (paged)
    # ------------------------------------------------------------------

    def refresh_browse_list(self) -> None:
        img_dir = Path(self.images_edit.text().strip())
        if not img_dir.is_dir():
            self._browse_files = []
            self._browse_page = 0
            self._render_browse_page()
            return
        self._browse_files = sorted(
            p
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        self._browse_page = 0
        self._render_browse_page()

    def _step_page(self, delta: int) -> None:
        total_pages = max(1, (len(self._browse_files) + _PAGE_SIZE - 1) // _PAGE_SIZE)
        self._browse_page = max(0, min(total_pages - 1, self._browse_page + delta))
        self._render_browse_page()

    def _render_browse_page(self) -> None:
        self.browse_list.clear()
        total = len(self._browse_files)
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE) if total else 0
        if total == 0:
            self.page_label.setText("Page 0 / 0 (0 images)")
            return
        start = self._browse_page * _PAGE_SIZE
        end = min(total, start + _PAGE_SIZE)
        for p in self._browse_files[start:end]:
            self.browse_list.addItem(p.name)
        self.page_label.setText(f"Page {self._browse_page + 1} / {total_pages} ({total} images)")

    def _on_browse_selected(self, row: int) -> None:
        if row < 0:
            return
        idx = self._browse_page * _PAGE_SIZE + row
        if idx >= len(self._browse_files):
            return
        img_path = self._browse_files[idx]
        try:
            img = read_image(img_path)
        except (OSError, ValueError) as exc:
            self.preview_label.setText(f"Failed to read image:\n{exc}")
            return

        h, w = img.shape[:2]
        lbl_dir = Path(self.labels_edit.text().strip())
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        ann_count = 0
        if lbl_path.is_file():
            self._maybe_load_yaml_schema()
            try:
                records = load_yolo_labels(lbl_path, w, h)
                ann_count = len(records)
                for rec in records:
                    name = self._schema.name_for(rec.class_id)
                    if isinstance(rec.shape, BBox):
                        img = draw_bbox(img, rec.shape, label=name, in_place=True)
                    elif isinstance(rec.shape, Polygon):
                        img = draw_polygon(img, rec.shape, fill_alpha=0.2, in_place=True)
            except ValueError as exc:
                self.preview_info.setText(f"{img_path.name} ({w}x{h}) · Label error: {exc}")
                return

        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)
        self.preview_info.setText(f"{img_path.name} · {w}x{h} · {ann_count} annotation(s)")

    # ------------------------------------------------------------------
    # Split & Sample / Copy / Move
    # ------------------------------------------------------------------

    def run_split(self) -> DatasetOpResult | None:
        """Synchronous split entry point (preserved for direct callers and tests)."""
        src = self.split_src_edit.text().strip()
        dst = self.split_out_edit.text().strip()
        if not src or not dst:
            self.status_label.setText("Set Source and Output Dataset Root first.")
            return None
        try:
            res = reorganize_dataset_split(
                src,
                dst,
                train_ratio=float(self.train_ratio_spin.value()),
                test_ratio=float(self.test_ratio_spin.value()),
                val_dir_name=self.val_name_combo.currentText(),
                seed=int(self.split_seed_spin.value()),
                stratified=self.stratified_check.isChecked(),
                group_separator=self.group_sep_edit.text().strip() or None,
                overwrite=self.split_overwrite_check.isChecked(),
            )
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Split Failed", str(exc))
            return None
        self.status_label.setText(f"Split complete: {res.counts_by_split}")
        return res

    def _on_run_split_clicked(self) -> None:
        src = self.split_src_edit.text().strip()
        dst = self.split_out_edit.text().strip()
        if not src or not dst:
            self.status_label.setText("Set Source and Output Dataset Root first.")
            return
        if (
            self.split_overwrite_check.isChecked()
            and QMessageBox.question(
                self,
                "Confirm Overwrite",
                f"Existing files under {dst} may be overwritten. Continue?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return

        cancel_evt = threading.Event()
        self._active_cancel_event = cancel_evt
        self.split_run_btn.setEnabled(False)
        self.split_cancel_btn.setEnabled(True)
        self.status_label.setText("Splitting dataset...")

        def _done(res: DatasetOpResult) -> None:
            msg = "Split cancelled." if res.cancelled else f"Split complete: {res.counts_by_split}"
            self.status_label.setText(msg)

        self._active_job = self._jobs.submit(
            "dataset_split",
            reorganize_dataset_split,
            src,
            dst,
            train_ratio=float(self.train_ratio_spin.value()),
            test_ratio=float(self.test_ratio_spin.value()),
            val_dir_name=self.val_name_combo.currentText(),
            seed=int(self.split_seed_spin.value()),
            stratified=self.stratified_check.isChecked(),
            group_separator=self.group_sep_edit.text().strip() or None,
            overwrite=self.split_overwrite_check.isChecked(),
            cancel_event=cancel_evt,
            on_result=_done,
            on_error=lambda msg, _tb: QMessageBox.warning(self, "Split Failed", msg),
            on_finished=lambda _n: self._finish_split_ui(),
        )

    def _finish_split_ui(self) -> None:
        self.split_run_btn.setEnabled(True)
        self.split_cancel_btn.setEnabled(False)
        self._active_cancel_event = None
        self._active_job = None

    def _cancel_active_job(self) -> None:
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._active_job is not None:
            self._active_job.cancel()
        self.status_label.setText("Cancelling dataset operation...")

    def run_conditional_sample(self) -> DatasetOpResult | None:
        src_img = self.images_edit.text().strip()
        src_lbl = self.labels_edit.text().strip()
        out_root = self.sample_out_edit.text().strip()
        if not src_img or not src_lbl or not out_root:
            self.status_label.setText("Set Images Dir, Labels Dir, and Output Folder first.")
            return None
        res = conditional_sample_copy(
            src_img,
            src_lbl,
            Path(out_root) / "images",
            Path(out_root) / "labels",
            int(self.sample_size_spin.value()),
            int(self.sample_class_spin.value()),
            seed=int(self.sample_seed_spin.value()),
            overwrite=self.sample_overwrite_check.isChecked(),
        )
        self.status_label.setText(
            f"Copied {res.processed} sampled pair(s) (skipped {res.skipped}) to {out_root}."
        )
        return res

    def _run_copy_or_move(self, *, move: bool) -> None:
        src_img = self.images_edit.text().strip()
        src_lbl = self.labels_edit.text().strip()
        out_root = self.pair_out_edit.text().strip()
        if not src_img or not src_lbl or not out_root:
            self.status_label.setText("Set Images Dir, Labels Dir, and Destination Root first.")
            return
        if move:
            ans = QMessageBox.question(
                self,
                "Confirm Move Pairs",
                f"Moving will REMOVE source files from {src_img} and {src_lbl} "
                f"after moving to {out_root}. Continue?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        limit = int(self.pair_limit_spin.value()) or None
        fn = move_images_and_labels if move else copy_images_and_labels
        verb = "Moved" if move else "Copied"
        self.status_label.setText(f"{'Moving' if move else 'Copying'} pairs...")
        self._jobs.submit(
            "dataset_copy_move",
            fn,
            src_img,
            src_lbl,
            Path(out_root) / "images",
            Path(out_root) / "labels",
            sample_size=limit,
            overwrite=self.pair_overwrite_check.isChecked(),
            on_result=lambda res: self.status_label.setText(
                f"{verb} {res.processed} pair(s), skipped {res.skipped}."
            ),
            on_error=lambda msg, _tb: QMessageBox.warning(self, f"{verb} Failed", msg),
        )

    # ------------------------------------------------------------------
    # Modify & Convert handlers
    # ------------------------------------------------------------------

    def _on_merge_datasets(self) -> None:
        roots = [p.strip() for p in self.merge_roots_edit.text().split(",") if p.strip()]
        out_root = self.merge_out_edit.text().strip()
        if len(roots) < 2 or not out_root:
            QMessageBox.information(
                self,
                "Merge Datasets",
                "Provide at least 2 comma-separated source roots and output.",
            )
            return
        self.status_label.setText("Merging datasets...")
        self._jobs.submit(
            "dataset_merge",
            merge_datasets,
            roots,
            out_root,
            prefix_on_collision=self.merge_prefix_chk.isChecked(),
            on_result=lambda res: self.status_label.setText(
                f"Merged {res.processed} pair(s), skipped {res.skipped}."
            ),
            on_error=lambda msg, _tb: QMessageBox.warning(self, "Merge Failed", msg),
        )

    def _on_filter_dataset(self) -> None:
        src_img = self.images_edit.text().strip()
        src_lbl = self.labels_edit.text().strip()
        out_root = self.filter_out_edit.text().strip()
        if not src_img or not src_lbl or not out_root:
            self.status_label.setText("Set Images Dir, Labels Dir, and Filter Output Root first.")
            return
        try:
            keep = set(_parse_int_list(self.filter_classes_edit.text())) or None
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Class IDs", str(exc))
            return
        res = filter_dataset(
            src_img,
            src_lbl,
            Path(out_root) / "images",
            Path(out_root) / "labels",
            keep_classes=keep,
            drop_unannotated=self.filter_drop_empty_chk.isChecked(),
        )
        self.status_label.setText(f"Filtered dataset: kept {res.processed}, skipped {res.skipped}.")

    def _on_remap_classes(self) -> None:
        src_lbl = self.labels_edit.text().strip()
        out_lbl = self.remap_out_labels_edit.text().strip()
        if not src_lbl or not out_lbl:
            self.status_label.setText("Set Labels Dir and Output Labels Dir first.")
            return
        if (
            Path(src_lbl).resolve() == Path(out_lbl).resolve()
            and QMessageBox.question(
                self,
                "Confirm In-Place Remap",
                f"This will overwrite label files in {src_lbl}. Continue?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            id_map = _parse_taxonomy_map(self.remap_map_edit.text())
            remove_ids = set(_parse_int_list(self.remap_remove_edit.text())) or None
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Mapping", str(exc))
            return
        tax = TaxonomyMap(name="remap", id_map=id_map, drop_unmapped=False) if id_map else None
        res = remap_dataset_classes(src_lbl, out_lbl, taxonomy_map=tax, remove_classes=remove_ids)
        self.status_label.setText(f"Remapped {res.processed} label file(s).")

    def _on_delete_stems(self) -> None:
        img_dir = self.images_edit.text().strip()
        lbl_dir = self.labels_edit.text().strip()
        stems = [s.strip() for s in self.delete_stems_edit.text().split(",") if s.strip()]
        if not stems or not img_dir or not lbl_dir:
            self.status_label.setText("Set Images Dir, Labels Dir, and at least one stem.")
            return
        ans = QMessageBox.question(
            self,
            "Confirm Permanent Deletion",
            f"Permanently delete files for {len(stems)} stem(s)? This cannot be undone.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        res = remove_images_and_labels(
            img_dir,
            lbl_dir,
            stems,
            delete_images=self.del_img_chk.isChecked(),
            delete_labels=self.del_lbl_chk.isChecked(),
        )
        self.refresh_browse_list()
        self.status_label.setText(f"Deleted {res.processed} file(s).")

    def _on_yolo_to_coco(self) -> None:
        img_dir = self.images_edit.text().strip()
        lbl_dir = self.labels_edit.text().strip()
        if not img_dir or not lbl_dir:
            self.status_label.setText("Set Images Dir and Labels Dir first.")
            return
        out_json, _ = QFileDialog.getSaveFileName(
            self, "Export COCO JSON", "annotations.json", "JSON (*.json)"
        )
        if not out_json:
            return
        self._maybe_load_yaml_schema()
        path = yolo_to_coco_json(img_dir, lbl_dir, self._schema, out_json)
        self.status_label.setText(f"Exported COCO JSON to {path}")

    def _on_coco_to_yolo(self) -> None:
        coco_path = self.coco_json_edit.text().strip()
        out_lbl = self.coco_out_labels_edit.text().strip()
        if not coco_path or not out_lbl:
            self.status_label.setText("Set COCO JSON Path and Output Labels Dir first.")
            return
        res = coco_json_to_yolo(coco_path, out_lbl)
        self.status_label.setText(f"Converted COCO JSON to {res.processed} YOLO label file(s).")

    # ------------------------------------------------------------------
    # YAML helpers
    # ------------------------------------------------------------------

    def _apply_inline_classes(self) -> None:
        try:
            self._schema = _parse_class_definitions(self.yaml_classes_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Classes", str(exc))
            return
        names = ", ".join(f"{c.class_id}:{c.name}" for c in self._schema.sorted_classes())
        self.yaml_info_label.setText(f"Defined {len(self._schema.classes)} classes — {names}")

    def _load_yaml(self) -> None:
        yp = self.yaml_edit.text().strip()
        if not yp:
            self._pick_file(self.yaml_edit, "YAML (*.yaml *.yml)")
            yp = self.yaml_edit.text().strip()
        if not yp:
            return
        try:
            self._schema = load_class_schema_from_yaml(yp)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "YAML Load Failed", str(exc))
            return
        names = ", ".join(f"{c.class_id}:{c.name}" for c in self._schema.sorted_classes())
        self.yaml_classes_edit.setText(names)
        self.yaml_info_label.setText(f"Loaded {len(self._schema.classes)} classes — {names}")

    def _save_yaml(self) -> None:
        if not self._schema.classes:
            QMessageBox.information(self, "No Classes", "Load or define classes first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save data.yaml", "data.yaml", "YAML (*.yaml *.yml)"
        )
        if not out:
            return
        save_data_yaml(
            out, schema=self._schema, val_path=f"{self.val_name_combo.currentText()}/images"
        )
        self.status_label.setText(f"Saved data.yaml to {out}")


# Preserve Any usage cleanly for type checkers if referenced externally
_UNUSED: Any = None
