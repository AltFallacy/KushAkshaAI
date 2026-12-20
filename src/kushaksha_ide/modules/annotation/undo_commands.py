# SPDX-License-Identifier: Apache-2.0

"""QUndoStack commands keeping AnnotationStore and AnnotationScene synchronized."""

from __future__ import annotations

from collections.abc import Callable

from orangecv.annotation.session import AnnotationStore
from orangecv.core.types import AnnotationRecord, BBox, Polygon
from PySide6.QtGui import QUndoCommand

SyncCallback = Callable[[str], None]


def _find_record(store: AnnotationStore, frame_id: str, record_id: str) -> AnnotationRecord | None:
    frame = store.get_frame(frame_id)
    if frame is None:
        return None
    for rec in frame.records:
        if rec.record_id == record_id:
            return rec
    return None


class AddRecordCommand(QUndoCommand):
    """Adds a new AnnotationRecord to a frame."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        record: AnnotationRecord,
        on_sync: SyncCallback,
    ) -> None:
        super().__init__("Add Annotation")
        self._store = store
        self._frame_id = frame_id
        self._record = record
        self._on_sync = on_sync

    def redo(self) -> None:
        frame = self._store.get_frame(self._frame_id)
        if frame is None:
            return
        if all(r.record_id != self._record.record_id for r in frame.records):
            self._store.add_record(self._frame_id, self._record)
        self._on_sync(self._frame_id)

    def undo(self) -> None:
        self._store.remove_record(self._frame_id, self._record.record_id)
        self._on_sync(self._frame_id)


class DeleteRecordCommand(QUndoCommand):
    """Removes an AnnotationRecord from a frame (undoable)."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        record: AnnotationRecord,
        on_sync: SyncCallback,
    ) -> None:
        super().__init__("Delete Annotation")
        self._store = store
        self._frame_id = frame_id
        self._record = record
        self._on_sync = on_sync

    def redo(self) -> None:
        self._store.remove_record(self._frame_id, self._record.record_id)
        self._on_sync(self._frame_id)

    def undo(self) -> None:
        frame = self._store.get_frame(self._frame_id)
        if frame is not None and all(r.record_id != self._record.record_id for r in frame.records):
            self._store.add_record(self._frame_id, self._record)
        self._on_sync(self._frame_id)


class UpdateShapeCommand(QUndoCommand):
    """Updates the geometry of an existing bbox or polygon."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        record_id: str,
        old_shape: BBox | Polygon,
        new_shape: BBox | Polygon,
        on_sync: SyncCallback,
    ) -> None:
        super().__init__("Edit Annotation Geometry")
        self._store = store
        self._frame_id = frame_id
        self._record_id = record_id
        self._old_shape = old_shape
        self._new_shape = new_shape
        self._on_sync = on_sync

    def _apply(self, shape: BBox | Polygon) -> None:
        frame = self._store.get_frame(self._frame_id)
        rec = _find_record(self._store, self._frame_id, self._record_id)
        if frame is not None and rec is not None:
            rec.shape = shape
            frame.mark_dirty()
        self._on_sync(self._frame_id)

    def redo(self) -> None:
        self._apply(self._new_shape)

    def undo(self) -> None:
        self._apply(self._old_shape)


class ChangeClassCommand(QUndoCommand):
    """Reassigns the class ID of an existing annotation."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        record_id: str,
        old_class_id: int,
        new_class_id: int,
        on_sync: SyncCallback,
    ) -> None:
        super().__init__("Change Annotation Class")
        self._store = store
        self._frame_id = frame_id
        self._record_id = record_id
        self._old_class_id = old_class_id
        self._new_class_id = new_class_id
        self._on_sync = on_sync

    def _apply(self, class_id: int) -> None:
        frame = self._store.get_frame(self._frame_id)
        rec = _find_record(self._store, self._frame_id, self._record_id)
        if frame is not None and rec is not None:
            rec.class_id = class_id
            frame.mark_dirty()
        self._on_sync(self._frame_id)

    def redo(self) -> None:
        self._apply(self._new_class_id)

    def undo(self) -> None:
        self._apply(self._old_class_id)


class ClearFrameCommand(QUndoCommand):
    """Removes all annotations from a frame (fully undoable)."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        previous_records: list[AnnotationRecord],
        on_sync: SyncCallback,
    ) -> None:
        super().__init__("Clear Frame Annotations")
        self._store = store
        self._frame_id = frame_id
        self._previous_records = list(previous_records)
        self._on_sync = on_sync

    def redo(self) -> None:
        self._store.clear_frame(self._frame_id)
        self._on_sync(self._frame_id)

    def undo(self) -> None:
        frame = self._store.get_frame(self._frame_id)
        if frame is not None:
            frame.records = list(self._previous_records)
            frame.mark_dirty()
        self._on_sync(self._frame_id)


class ReplaceFrameRecordsCommand(QUndoCommand):
    """Replaces a frame's annotation records (used by optional AI auto-annotation)."""

    def __init__(
        self,
        store: AnnotationStore,
        frame_id: str,
        previous_records: list[AnnotationRecord],
        new_records: list[AnnotationRecord],
        on_sync: SyncCallback,
        label: str = "Apply AI Annotations",
    ) -> None:
        super().__init__(label)
        self._store = store
        self._frame_id = frame_id
        self._previous_records = list(previous_records)
        self._new_records = list(new_records)
        self._on_sync = on_sync

    def redo(self) -> None:
        frame = self._store.get_frame(self._frame_id)
        if frame is not None:
            frame.records = list(self._new_records)
            frame.mark_dirty()
        self._on_sync(self._frame_id)

    def undo(self) -> None:
        frame = self._store.get_frame(self._frame_id)
        if frame is not None:
            frame.records = list(self._previous_records)
            frame.mark_dirty()
        self._on_sync(self._frame_id)
