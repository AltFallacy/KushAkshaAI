# SPDX-License-Identifier: Apache-2.0

"""In-memory annotation session store with explicit dirty tracking and Save/Save All."""

from __future__ import annotations

from pathlib import Path

from ..core.types import AnnotationRecord, FrameAnnotations, SavePolicy
from .yolo_codec import save_yolo_labels


class AnnotationStore:
    """Tracks per-frame annotations with explicit save semantics by default."""

    def __init__(self, save_policy: SavePolicy | None = None) -> None:
        self.save_policy = save_policy if save_policy is not None else SavePolicy()
        self._frames: dict[str, FrameAnnotations] = {}

    def get_frame(self, frame_id: str) -> FrameAnnotations | None:
        return self._frames.get(frame_id)

    def set_frame(
        self,
        frame_id: str,
        width: int,
        height: int,
        records: list[AnnotationRecord],
        *,
        mark_dirty: bool = False,
    ) -> FrameAnnotations:
        frame = FrameAnnotations(
            frame_id=frame_id,
            width=width,
            height=height,
            records=list(records),
            dirty=mark_dirty,
        )
        self._frames[frame_id] = frame
        return frame

    def add_record(self, frame_id: str, record: AnnotationRecord) -> None:
        frame = self._require(frame_id)
        frame.records.append(record)
        frame.mark_dirty()

    def remove_record(self, frame_id: str, record_id: str) -> AnnotationRecord | None:
        frame = self._require(frame_id)
        for idx, rec in enumerate(frame.records):
            if rec.record_id == record_id:
                removed = frame.records.pop(idx)
                frame.mark_dirty()
                return removed
        return None

    def clear_frame(self, frame_id: str) -> None:
        frame = self._require(frame_id)
        if frame.records:
            frame.records.clear()
            frame.mark_dirty()

    def dirty_frame_ids(self) -> list[str]:
        return [fid for fid, frame in self._frames.items() if frame.dirty]

    def has_unsaved_changes(self) -> bool:
        return any(frame.dirty for frame in self._frames.values())

    def filter_frame_ids_by_class(self, class_id: int) -> list[str]:
        """Return frame IDs containing at least one record of class_id (safe in video mode)."""
        return [
            fid
            for fid, frame in self._frames.items()
            if any(rec.class_id == class_id for rec in frame.records)
        ]

    def save_frame(self, frame_id: str, label_dir: str | Path) -> Path:
        frame = self._require(frame_id)
        out_path = Path(label_dir) / f"{frame.frame_id}.txt"
        save_yolo_labels(out_path, frame.records, frame.width, frame.height, atomic=True)
        frame.mark_saved()
        return out_path

    def save_all_dirty(self, label_dir: str | Path) -> list[Path]:
        saved: list[Path] = []
        for fid in self.dirty_frame_ids():
            saved.append(self.save_frame(fid, label_dir))
        return saved

    def _require(self, frame_id: str) -> FrameAnnotations:
        frame = self._frames.get(frame_id)
        if frame is None:
            raise KeyError(f"Frame {frame_id!r} is not loaded in AnnotationStore")
        return frame
