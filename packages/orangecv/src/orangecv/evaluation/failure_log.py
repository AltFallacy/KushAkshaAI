# SPDX-License-Identifier: Apache-2.0

"""Failure review event logging with deduplicated frame image snapshots."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .temporal import TemporalObjectMetrics


@dataclass(slots=True)
class FailureEvent:
    event_type: str
    frame_idx: int | None = None
    frame_id: str | None = None
    track_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    snapshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.event_type}
        if self.frame_idx is not None:
            payload["frame_idx"] = self.frame_idx
        if self.frame_id is not None:
            payload["frame_id"] = self.frame_id
        if self.track_id is not None:
            payload["track_id"] = self.track_id
        if self.snapshot_path is not None:
            payload["snapshot_path"] = self.snapshot_path
        payload.update(self.details)
        return payload


class FailureLogger:
    """Collects per-frame and temporal failure events without duplicate disk writes."""

    def __init__(self, output_dir: str | Path | None = None, *, save_frames: bool = False) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.save_frames = bool(save_frames and self.output_dir is not None)
        self.events: list[FailureEvent] = []
        self._saved_snapshots: dict[int, str] = {}
        self.frames_dir: Path | None = None
        if self.save_frames and self.output_dir is not None:
            self.frames_dir = self.output_dir / "failure_frames"
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def log_frame_event(
        self,
        event_type: str,
        frame_idx: int,
        frame_id: str,
        details: dict[str, Any],
        *,
        annotated_frame: np.ndarray | None = None,
    ) -> FailureEvent:
        snap_path = self._saved_snapshots.get(frame_idx)
        if (
            snap_path is None
            and self.save_frames
            and annotated_frame is not None
            and self.frames_dir
        ):
            fname = f"frame_{frame_idx:06d}_{frame_id}.jpg"
            fpath = self.frames_dir / fname
            cv2.imwrite(str(fpath), annotated_frame)
            snap_path = str(fpath)
            self._saved_snapshots[frame_idx] = snap_path

        event = FailureEvent(
            event_type=event_type,
            frame_idx=frame_idx,
            frame_id=str(frame_id),
            details=dict(details),
            snapshot_path=snap_path,
        )
        self.events.append(event)
        return event

    def log_temporal_failures(
        self,
        temporal_metrics: Sequence[TemporalObjectMetrics],
        *,
        flicker_thresh: int = 4,
        jitter_thresh: float = 50.0,
    ) -> None:
        for obj in temporal_metrics:
            if obj.flicker_count >= flicker_thresh:
                self.events.append(
                    FailureEvent(
                        event_type="flicker",
                        track_id=obj.track_id,
                        details={
                            "cls_id": obj.class_id,
                            "flicker_count": obj.flicker_count,
                            "consistency": obj.consistency,
                        },
                    )
                )
            if obj.center_jitter_var >= jitter_thresh:
                self.events.append(
                    FailureEvent(
                        event_type="high_jitter",
                        track_id=obj.track_id,
                        details={
                            "cls_id": obj.class_id,
                            "center_jitter_var": obj.center_jitter_var,
                        },
                    )
                )

    def get_summary(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for ev in self.events:
            counts[ev.event_type] += 1
        return dict(counts)
