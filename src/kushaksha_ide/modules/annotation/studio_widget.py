# SPDX-License-Identifier: Apache-2.0

"""Manual Annotation Studio widget (zero DL dependencies, explicit save default)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orangecv.annotation.class_map import load_class_schema_from_yaml
from orangecv.annotation.session import AnnotationStore
from orangecv.annotation.yolo_codec import load_yolo_labels
from orangecv.core.types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    ClassSchema,
    Polygon,
    SavePolicy,
)
from orangecv.datasets.ops import contains_class
from orangecv.media.sources import FrameSource, ImageFolderSource, VideoSource
from orangecv.media.timecode import parse_time_to_seconds
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .canvas_scene import AnnotationScene
from .canvas_view import AnnotationCanvasView, AnnotationTool
from .class_manager_widget import ClassManagerWidget
from .timeline_bar import TimelineBar
from .undo_commands import (
    AddRecordCommand,
    ChangeClassCommand,
    ClearFrameCommand,
    DeleteRecordCommand,
    ReplaceFrameRecordsCommand,
    UpdateShapeCommand,
)


class AnnotationStudioWidget(QWidget):
    """Independent manual bbox + polygon annotation studio backed by OrangeCV."""

    def __init__(
        self,
        *,
        save_policy: SavePolicy | None = None,
        schema: ClassSchema | None = None,
        ai_panel_factory: Callable[[AnnotationStudioWidget], QWidget] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.save_policy = save_policy if save_policy is not None else SavePolicy()
        self.store = AnnotationStore(save_policy=self.save_policy)
        self.undo_stack = QUndoStack(self)
        self._ai_panel_factory = ai_panel_factory
        self._ai_panel: QWidget | None = None

        self._source: FrameSource | None = None
        self._is_video = False
        self._label_dir: Path | None = None
        self._visible_indices: list[int] = []
        self._visible_pos = 0
        self._current_frame_id: str | None = None
        self._current_img_w = 0
        self._current_img_h = 0
        self._show_labels = True
        self._filter_class_id: int | None = None

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_playback)

        self.scene: AnnotationScene
        self.canvas_view: AnnotationCanvasView
        self._build_ui(schema)
        self._setup_shortcuts()
        self._update_status_pills()

    def _build_ui(self, schema: ClassSchema | None) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)
        open_img_btn = QPushButton("Open Images")
        open_img_btn.clicked.connect(self._open_images_dialog)
        open_vid_btn = QPushButton("Open Video")
        open_vid_btn.clicked.connect(self._open_video_dialog)
        lbl_dir_btn = QPushButton("Label Dir")
        lbl_dir_btn.clicked.connect(self._choose_label_dir_dialog)
        bar.addWidget(open_img_btn)
        bar.addWidget(open_vid_btn)
        bar.addWidget(lbl_dir_btn)

        bar.addSpacing(8)
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_buttons: dict[AnnotationTool, QPushButton] = {}
        for tool, label in (
            (AnnotationTool.SELECT, "Select [V]"),
            (AnnotationTool.BBOX, "BBox [R]"),
            (AnnotationTool.POLYGON, "Polygon [P]"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c=False, t=tool: self.set_tool(t))
            self._tool_group.addButton(btn)
            self._tool_buttons[tool] = btn
            bar.addWidget(btn)
        self._tool_buttons[AnnotationTool.BBOX].setChecked(True)

        bar.addSpacing(8)
        fit_btn = QPushButton("Fit")
        fit_btn.clicked.connect(lambda: self.canvas_view.fit_to_view())
        zoom_in_btn = QPushButton("+")
        zoom_in_btn.clicked.connect(lambda: self.canvas_view.zoom_by(1.2))
        zoom_out_btn = QPushButton("-")
        zoom_out_btn.clicked.connect(lambda: self.canvas_view.zoom_by(1.0 / 1.2))
        self.labels_btn = QPushButton("Labels: ON")
        self.labels_btn.clicked.connect(self._toggle_labels)
        bar.addWidget(zoom_out_btn)
        bar.addWidget(zoom_in_btn)
        bar.addWidget(fit_btn)
        bar.addWidget(self.labels_btn)

        bar.addStretch()
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo_stack.undo)
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.clicked.connect(self.undo_stack.redo)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear_current_frame)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self.save_current_frame)
        self.save_all_btn = QPushButton("Save All")
        self.save_all_btn.clicked.connect(self.save_all_dirty)
        bar.addWidget(self.undo_btn)
        bar.addWidget(self.redo_btn)
        bar.addWidget(clear_btn)
        bar.addWidget(self.save_btn)
        bar.addWidget(self.save_all_btn)
        root.addLayout(bar)

        # Center splitter: Canvas | Right Panel
        splitter = QSplitter(Qt.Orientation.Horizontal)

        canvas_container = QWidget()
        canvas_layout = QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(4)

        self.scene = AnnotationScene(self)
        self.canvas_view = AnnotationCanvasView(self.scene)
        self.canvas_view.bbox_created.connect(self._on_bbox_created)
        self.canvas_view.polygon_created.connect(self._on_polygon_created)
        self.canvas_view.record_delete_requested.connect(self._on_delete_requested)
        self.canvas_view.cursor_moved.connect(self._on_cursor_moved)
        self.canvas_view.selection_changed_ids.connect(self._sync_selection_to_list)
        canvas_layout.addWidget(self.canvas_view, stretch=1)

        info_row = QHBoxLayout()
        self.coord_label = QLabel("x: —  y: —  zoom: 100%")
        self.coord_label.setObjectName("MutedLabel")
        self.unsaved_label = QLabel("All changes saved")
        self.unsaved_label.setObjectName("StatusPill")
        self.source_label = QLabel("No media loaded")
        self.source_label.setObjectName("MutedLabel")
        info_row.addWidget(self.source_label)
        info_row.addStretch()
        info_row.addWidget(self.coord_label)
        info_row.addWidget(self.unsaved_label)
        canvas_layout.addLayout(info_row)
        splitter.addWidget(canvas_container)

        # Right sidebar: tabbed Manual (Classes + Frame Annotations) | Optional AI Assist
        side = QFrame()
        side.setObjectName("Card")
        side.setMinimumWidth(260)
        side_outer = QVBoxLayout(side)
        side_outer.setContentsMargins(8, 8, 8, 8)
        self.side_tabs = QTabWidget()

        manual_tab = QWidget()
        side_layout = QVBoxLayout(manual_tab)
        side_layout.setContentsMargins(6, 6, 6, 6)
        side_layout.setSpacing(10)

        self.class_manager = ClassManagerWidget(schema=schema)
        self.class_manager.active_class_changed.connect(self._on_active_class_changed)
        self.class_manager.schema_changed.connect(self._on_schema_changed)
        self.class_manager.relabel_requested.connect(self._relabel_selected)
        side_layout.addWidget(self.class_manager, stretch=3)

        ann_header = QLabel("Frame Annotations")
        ann_header.setObjectName("SectionTitle")
        side_layout.addWidget(ann_header)

        self.ann_list = QListWidget()
        self.ann_list.itemClicked.connect(self._on_ann_list_clicked)
        side_layout.addWidget(self.ann_list, stretch=2)

        del_sel_btn = QPushButton("Delete Selected")
        del_sel_btn.clicked.connect(self.delete_selected_annotations)
        side_layout.addWidget(del_sel_btn)

        self.side_tabs.addTab(manual_tab, "Manual")
        if self._ai_panel_factory is not None:
            self._ai_placeholder = QWidget()
            self.side_tabs.addTab(self._ai_placeholder, "AI Assist (Opt)")
            self.side_tabs.currentChanged.connect(self._maybe_init_ai_tab)
        side_outer.addWidget(self.side_tabs)

        splitter.addWidget(side)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, stretch=1)

        # Timeline
        self.timeline = TimelineBar()
        self.timeline.index_requested.connect(self.goto_visible_index)
        self.timeline.play_toggled.connect(self._toggle_playback)
        self.timeline.goto_requested.connect(self._goto_dialog)
        self.timeline.filter_class_changed.connect(self._on_filter_class_changed)
        self.timeline.update_class_filter(self.class_manager.schema)
        root.addWidget(self.timeline)

        self.canvas_view.set_active_color(self.class_manager.active_color())

    def _setup_shortcuts(self) -> None:
        def _bind(seq: str, fn) -> None:
            action = QAction(self)
            action.setShortcut(QKeySequence(seq))
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.triggered.connect(fn)
            self.addAction(action)

        _bind("V", lambda: self.set_tool(AnnotationTool.SELECT))
        _bind("R", lambda: self.set_tool(AnnotationTool.BBOX))
        _bind("P", lambda: self.set_tool(AnnotationTool.POLYGON))
        _bind("Ctrl+S", self.save_current_frame)
        _bind("S", self.save_current_frame)
        _bind("Ctrl+Shift+S", self.save_all_dirty)
        _bind("Ctrl+Z", self.undo_stack.undo)
        _bind("U", self.undo_stack.undo)
        _bind("Ctrl+Y", self.undo_stack.redo)
        _bind("E", self.clear_current_frame)
        _bind("C", self.class_manager.cycle_next_class)
        _bind("Left", lambda: self.goto_visible_index(self._visible_pos - 1))
        _bind("Right", lambda: self.goto_visible_index(self._visible_pos + 1))
        _bind("A", lambda: self.goto_visible_index(self._visible_pos - 1))
        _bind("D", lambda: self.goto_visible_index(self._visible_pos + 1))
        _bind("G", self._goto_dialog)
        _bind("H", self._toggle_labels)
        _bind("Space", self._toggle_playback)
        _bind("Ctrl+0", lambda: self.canvas_view.fit_to_view())
        for idx in range(10):
            _bind(str(idx), lambda i=idx: self.class_manager.select_by_index(i))

    # ------------------------------------------------------------------
    # Public API (used by MainWindow & tests)
    # ------------------------------------------------------------------

    def set_save_policy(self, policy: SavePolicy) -> None:
        self.save_policy = policy
        self.store.save_policy = policy

    def set_tool(self, tool: AnnotationTool) -> None:
        self.canvas_view.set_tool(tool)
        btn = self._tool_buttons.get(tool)
        if btn is not None:
            btn.setChecked(True)

    def has_unsaved_changes(self) -> bool:
        return self.store.has_unsaved_changes()

    def confirm_discard_or_save(self, *, action_label: str = "closing") -> bool:
        """Return True if it is safe to proceed; False if user cancelled."""
        if not self.has_unsaved_changes() or not self.save_policy.confirm_discard:
            return True
        count = len(self.store.dirty_frame_ids())
        reply = QMessageBox.question(
            self,
            "Unsaved Annotations",
            f"You have {count} frame(s) with unsaved changes before {action_label}.\n"
            "Save changes now?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return False
        if reply == QMessageBox.StandardButton.Save:
            saved = self.save_all_dirty()
            return bool(saved) or not self.has_unsaved_changes()
        return True

    def open_image_folder(
        self,
        folder: str | Path,
        *,
        label_dir: str | Path | None = None,
    ) -> None:
        if not self.confirm_discard_or_save(action_label="opening a new folder"):
            return
        self._close_source()
        source = ImageFolderSource(folder)
        self._source = source
        self._is_video = False
        self.store = AnnotationStore(save_policy=self.save_policy)
        self.undo_stack.clear()

        if label_dir is not None:
            self._label_dir = Path(label_dir)
        else:
            sibling = Path(folder).parent / "labels"
            self._label_dir = sibling if sibling.is_dir() else Path(folder) / "labels"

        # Auto-import data.yaml if present alongside folder and schema is empty
        if not self.class_manager.schema.classes:
            for candidate in (Path(folder).parent / "data.yaml", Path(folder) / "data.yaml"):
                if candidate.is_file():
                    with contextlib.suppress(OSError, ValueError, TypeError):
                        self.class_manager.set_schema(load_class_schema_from_yaml(candidate))
                    break

        self.source_label.setText(f"Images: {Path(folder).name} ({len(source)})")
        self._rebuild_visible_indices()
        if self._visible_indices:
            self.goto_visible_index(0, fit=True)

    def open_video(
        self,
        video_path: str | Path,
        *,
        label_dir: str | Path | None = None,
    ) -> None:
        if not self.confirm_discard_or_save(action_label="opening a new video"):
            return
        self._close_source()
        source = VideoSource(video_path)
        self._source = source
        self._is_video = True
        self.store = AnnotationStore(save_policy=self.save_policy)
        self.undo_stack.clear()
        self._label_dir = (
            Path(label_dir)
            if label_dir is not None
            else Path(video_path).parent / f"{Path(video_path).stem}_labels"
        )
        self.source_label.setText(f"Video: {Path(video_path).name} ({len(source)} frames)")
        self._rebuild_visible_indices()
        if self._visible_indices:
            self.goto_visible_index(0, fit=True)

    def set_label_dir(self, label_dir: str | Path) -> None:
        self._label_dir = Path(label_dir)

    def goto_visible_index(self, visible_pos: int, *, fit: bool = False) -> None:
        if self._source is None or not self._visible_indices:
            return
        pos = max(0, min(len(self._visible_indices) - 1, visible_pos))
        self._visible_pos = pos
        src_index = self._visible_indices[pos]

        frame_bgr = self._source.get_frame(src_index)
        meta = self._source.get_meta(src_index)
        self._current_frame_id = meta.frame_id
        self._current_img_w = meta.width
        self._current_img_h = meta.height

        if self.store.get_frame(meta.frame_id) is None:
            loaded: list[AnnotationRecord] = []
            if self._label_dir is not None:
                lbl_path = self._label_dir / f"{meta.frame_id}.txt"
                if lbl_path.is_file():
                    loaded = load_yolo_labels(lbl_path, meta.width, meta.height)
            self.store.set_frame(meta.frame_id, meta.width, meta.height, loaded, mark_dirty=False)

        self.scene.set_image(frame_bgr)
        if fit:
            self.canvas_view.fit_to_view()
        self._sync_frame_ui(meta.frame_id)
        frame = self.store.get_frame(meta.frame_id)
        self.timeline.set_position(
            pos,
            timestamp_ms=meta.timestamp_ms,
            dirty=bool(frame and frame.dirty),
        )

    def save_current_frame(self) -> Path | None:
        if self._current_frame_id is None:
            return None
        if self._label_dir is None:
            self._choose_label_dir_dialog()
            if self._label_dir is None:
                return None
        out = self.store.save_frame(self._current_frame_id, self._label_dir)
        self._update_status_pills()
        return out

    def save_all_dirty(self) -> list[Path]:
        if not self.store.has_unsaved_changes():
            return []
        if self._label_dir is None:
            self._choose_label_dir_dialog()
            if self._label_dir is None:
                return []
        saved = self.store.save_all_dirty(self._label_dir)
        self._update_status_pills()
        return saved

    def clear_current_frame(self) -> None:
        if self._current_frame_id is None:
            return
        frame = self.store.get_frame(self._current_frame_id)
        if frame is None or not frame.records:
            return
        self.undo_stack.push(
            ClearFrameCommand(
                self.store,
                self._current_frame_id,
                list(frame.records),
                self._after_command_sync,
            )
        )

    def delete_selected_annotations(self) -> None:
        if self._current_frame_id is None:
            return
        for rid in list(self.scene.selected_record_ids()):
            self._on_delete_requested(rid)

    def close_media(self) -> None:
        self._close_source()

    def current_image(self) -> Any:
        if self._source is None or not self._visible_indices:
            return None
        return self._source.get_frame(self._visible_indices[self._visible_pos])

    def current_records(self) -> list[AnnotationRecord]:
        if self._current_frame_id is None:
            return []
        frame = self.store.get_frame(self._current_frame_id)
        return list(frame.records) if frame is not None else []

    def apply_ai_records(
        self,
        records: list[AnnotationRecord],
        label: str = "Apply AI Annotations",
    ) -> None:
        if self._current_frame_id is None:
            return
        frame = self.store.get_frame(self._current_frame_id)
        prev = list(frame.records) if frame is not None else []
        self.undo_stack.push(
            ReplaceFrameRecordsCommand(
                self.store,
                self._current_frame_id,
                prev,
                records,
                self._after_command_sync,
                label=label,
            )
        )

    def _maybe_init_ai_tab(self, index: int) -> None:
        if self._ai_panel is not None or self._ai_panel_factory is None:
            return
        if self.side_tabs.widget(index) is not self._ai_placeholder:
            return
        panel = self._ai_panel_factory(self)
        self._ai_panel = panel
        self.side_tabs.removeTab(index)
        self.side_tabs.insertTab(index, panel, "AI Assist (Opt)")
        self.side_tabs.setCurrentIndex(index)

    # ------------------------------------------------------------------
    # Internal handlers
    # ------------------------------------------------------------------

    def _close_source(self) -> None:
        self._play_timer.stop()
        self.timeline.set_playing(False)
        if self._source is not None:
            self._source.close()
            self._source = None
        self._current_frame_id = None
        self.scene.clear_image()
        self.ann_list.clear()

    def _rebuild_visible_indices(self) -> None:
        if self._source is None:
            self._visible_indices = []
        elif self._filter_class_id is not None and not self._is_video and self._label_dir:
            filtered: list[int] = []
            for idx in range(len(self._source)):
                meta = self._source.get_meta(idx)
                frame = self.store.get_frame(meta.frame_id)
                if frame is not None:
                    if any(r.class_id == self._filter_class_id for r in frame.records):
                        filtered.append(idx)
                elif contains_class(
                    self._label_dir / f"{meta.frame_id}.txt", self._filter_class_id
                ):
                    filtered.append(idx)
            self._visible_indices = filtered
        else:
            self._visible_indices = list(range(len(self._source)))
        self.timeline.configure(len(self._visible_indices), is_video=self._is_video)

    def _require_active_class(self) -> int | None:
        cid = self.class_manager.active_class_id()
        if cid is None:
            QMessageBox.information(
                self,
                "No Active Class",
                "Create or import at least one class in the Class Manager before annotating.",
            )
            return None
        return cid

    def _on_bbox_created(self, box: BBox) -> None:
        if self._current_frame_id is None:
            return
        cid = self._require_active_class()
        if cid is None:
            return
        rec = AnnotationRecord(class_id=cid, shape=box, source=AnnotationSource.MANUAL)
        self.undo_stack.push(
            AddRecordCommand(self.store, self._current_frame_id, rec, self._after_command_sync)
        )

    def _on_polygon_created(self, poly: Polygon) -> None:
        if self._current_frame_id is None:
            return
        cid = self._require_active_class()
        if cid is None:
            return
        rec = AnnotationRecord(class_id=cid, shape=poly, source=AnnotationSource.MANUAL)
        self.undo_stack.push(
            AddRecordCommand(self.store, self._current_frame_id, rec, self._after_command_sync)
        )

    def _on_delete_requested(self, record_id: str) -> None:
        if self._current_frame_id is None:
            return
        frame = self.store.get_frame(self._current_frame_id)
        if frame is None:
            return
        target = next((r for r in frame.records if r.record_id == record_id), None)
        if target is not None:
            self.undo_stack.push(
                DeleteRecordCommand(
                    self.store, self._current_frame_id, target, self._after_command_sync
                )
            )

    def _on_geometry_committed(
        self, record_id: str, old_shape: BBox | Polygon, new_shape: BBox | Polygon
    ) -> None:
        if self._current_frame_id is None:
            return
        self.undo_stack.push(
            UpdateShapeCommand(
                self.store,
                self._current_frame_id,
                record_id,
                old_shape,
                new_shape,
                self._after_command_sync,
            )
        )

    def _relabel_selected(self, new_class_id: int) -> None:
        if self._current_frame_id is None:
            return
        frame = self.store.get_frame(self._current_frame_id)
        if frame is None:
            return
        for rid in self.scene.selected_record_ids():
            rec = next((r for r in frame.records if r.record_id == rid), None)
            if rec is not None and rec.class_id != new_class_id:
                self.undo_stack.push(
                    ChangeClassCommand(
                        self.store,
                        self._current_frame_id,
                        rid,
                        rec.class_id,
                        new_class_id,
                        self._after_command_sync,
                    )
                )

    def _after_command_sync(self, frame_id: str) -> None:
        if self.save_policy.autosave_enabled and self._label_dir is not None:
            self.store.save_frame(frame_id, self._label_dir)
        if frame_id == self._current_frame_id:
            self._sync_frame_ui(frame_id)
        self._update_status_pills()

    def _sync_frame_ui(self, frame_id: str) -> None:
        frame = self.store.get_frame(frame_id)
        records = frame.records if frame is not None else []
        self.scene.sync_records(
            records,
            self.class_manager.schema,
            show_labels=self._show_labels,
            editable=self.canvas_view.tool == AnnotationTool.SELECT,
            on_geometry_commit=self._on_geometry_committed,
        )
        self.ann_list.clear()
        for rec in records:
            kind = "Box" if isinstance(rec.shape, BBox) else "Poly"
            name = self.class_manager.schema.name_for(rec.class_id)
            item = QListWidgetItem(f"[{kind}] {rec.class_id}: {name} ({rec.source.value})")
            item.setData(Qt.ItemDataRole.UserRole, rec.record_id)
            self.ann_list.addItem(item)
        self._update_status_pills()

    def _sync_selection_to_list(self, record_ids: list[str]) -> None:
        id_set = set(record_ids)
        self.ann_list.blockSignals(True)
        for i in range(self.ann_list.count()):
            item = self.ann_list.item(i)
            item.setSelected(item.data(Qt.ItemDataRole.UserRole) in id_set)
        self.ann_list.blockSignals(False)

    def _on_ann_list_clicked(self, item: QListWidgetItem) -> None:
        rid = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(rid, str):
            self.scene.select_record(rid)

    def _on_active_class_changed(self, _class_id: int) -> None:
        self.canvas_view.set_active_color(self.class_manager.active_color())

    def _on_schema_changed(self) -> None:
        self.canvas_view.set_active_color(self.class_manager.active_color())
        self.timeline.update_class_filter(self.class_manager.schema)
        if self._current_frame_id is not None:
            self._sync_frame_ui(self._current_frame_id)

    def _on_filter_class_changed(self, class_id: int | None) -> None:
        self._filter_class_id = class_id
        self._rebuild_visible_indices()
        if self._visible_indices:
            self.goto_visible_index(0, fit=True)

    def _toggle_labels(self) -> None:
        self._show_labels = not self._show_labels
        self.labels_btn.setText("Labels: ON" if self._show_labels else "Labels: OFF")
        if self._current_frame_id is not None:
            self._sync_frame_ui(self._current_frame_id)

    def _on_cursor_moved(self, x: float, y: float, zoom_pct: float) -> None:
        self.coord_label.setText(f"x: {x:.0f}  y: {y:.0f}  zoom: {zoom_pct:.0f}%")

    def _update_status_pills(self) -> None:
        dirty_ids = self.store.dirty_frame_ids()
        if dirty_ids:
            self.unsaved_label.setText(f"● {len(dirty_ids)} unsaved")
        else:
            self.unsaved_label.setText("All changes saved")
        cur_dirty = bool(self._current_frame_id and self._current_frame_id in dirty_ids)
        self.timeline.set_dirty(cur_dirty)
        self.undo_btn.setEnabled(self.undo_stack.canUndo())
        self.redo_btn.setEnabled(self.undo_stack.canRedo())

    def _toggle_playback(self) -> None:
        if not self._is_video or not isinstance(self._source, VideoSource):
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.timeline.set_playing(False)
        else:
            interval = max(16, int(1000.0 / max(1.0, self._source.fps)))
            self._play_timer.start(interval)
            self.timeline.set_playing(True)

    def _advance_playback(self) -> None:
        if self._visible_pos + 1 >= len(self._visible_indices):
            self._play_timer.stop()
            self.timeline.set_playing(False)
            return
        self.goto_visible_index(self._visible_pos + 1)

    def _goto_dialog(self) -> None:
        if not self._visible_indices:
            return
        if self._is_video and isinstance(self._source, VideoSource):
            text, ok = QInputDialog.getText(
                self, "Go To Time", "Enter seconds, MM:SS, or HH:MM:SS:"
            )
            if not ok:
                return
            secs = parse_time_to_seconds(text)
            if secs is None:
                return
            idx = int(round(secs * self._source.fps))
            self.goto_visible_index(idx)
        else:
            val, ok = QInputDialog.getInt(
                self,
                "Go To Frame",
                f"Frame number (1-{len(self._visible_indices)}):",
                self._visible_pos + 1,
                1,
                len(self._visible_indices),
            )
            if ok:
                self.goto_visible_index(val - 1)

    def _open_images_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Image Folder")
        if folder:
            try:
                self.open_image_folder(folder)
            except (FileNotFoundError, ValueError, OSError) as exc:
                QMessageBox.warning(self, "Open Failed", str(exc))

    def _open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video File", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.webm)"
        )
        if path:
            try:
                self.open_video(path)
            except (FileNotFoundError, OSError) as exc:
                QMessageBox.warning(self, "Open Failed", str(exc))

    def _choose_label_dir_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Label Directory")
        if folder:
            self._label_dir = Path(folder)
