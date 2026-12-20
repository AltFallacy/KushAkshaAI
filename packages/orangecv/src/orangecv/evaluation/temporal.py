# SPDX-License-Identifier: Apache-2.0

"""Temporal stability tracker fixing legacy eval_pipeline's FN continuity bug."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.geometry import compute_iou
from ..core.types import BBox


def _box_tuple(item: Any) -> tuple[float, float, float, float]:
    box = (
        item["box"]
        if isinstance(item, dict)
        else (item.shape if hasattr(item, "shape") else item.box)
    )
    if isinstance(box, BBox):
        b = box.normalized()
        return (b.x1, b.y1, b.x2, b.y2)
    if hasattr(box, "bounding_box"):
        b = box.bounding_box()
        return (b.x1, b.y1, b.x2, b.y2)
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def _cls_id(item: Any) -> int:
    if isinstance(item, dict):
        val = item.get("cls_id", item.get("class_id", 0))
        return int(0 if val is None else val)
    return int(item.class_id)


def _track_id(item: Any) -> int | None:
    tid = item.get("track_id") if isinstance(item, dict) else item.track_id
    return int(tid) if tid is not None else None


@dataclass(slots=True)
class TemporalObjectMetrics:
    track_id: str
    class_id: int | None
    frames_visible: int
    frames_detected: int
    consistency: float
    flicker_count: int
    center_jitter_var: float
    max_persist_streak: int
    missed_frames: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "cls_id": self.class_id,
            "frames_visible": self.frames_visible,
            "frames_detected": self.frames_detected,
            "consistency": self.consistency,
            "flicker_count": self.flicker_count,
            "center_jitter_var": self.center_jitter_var,
            "max_persist_streak": self.max_persist_streak,
            "missed_frames": list(self.missed_frames),
        }


class ObjectTracker:
    """Maintains per-object temporal history across frames.

    Unlike legacy `eval_pipeline.py` (which assigned synthetic IDs to every FN
    and never recorded `False` on real tracks), missed GT boxes are matched back
    to recently active tracks via class + IoU proximity so `consistency` and
    `flicker_count` accurately reflect dropped detections.
    """

    def __init__(self, *, missed_iou_thresh: float = 0.30, max_gap_frames: int = 5) -> None:
        self._missed_iou_thresh = float(missed_iou_thresh)
        self._max_gap_frames = max(1, int(max_gap_frames))
        self.history: dict[str, dict[str, Any]] = {}
        self._last_seen: dict[str, tuple[int, int, tuple[float, float, float, float]]] = {}

    def _init_entry(self, key: str, class_id: int | None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "frames_visible": 0,
            "frames_detected": 0,
            "bboxes": [],
            "centers": [],
            "missed_frames": [],
            "detected_flags": [],
            "cls_id": class_id,
        }
        self.history[key] = entry
        return entry

    def update(self, frame_idx: int, tp_preds: Sequence[Any], fn_gts: Sequence[Any]) -> None:
        seen_track_keys: set[str] = set()

        for p in tp_preds:
            tid = _track_id(p)
            if tid is None:
                continue
            key = str(tid)
            seen_track_keys.add(key)
            entry = self.history.get(key) or self._init_entry(key, _cls_id(p))
            box = _box_tuple(p)
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

            entry["frames_visible"] += 1
            entry["frames_detected"] += 1
            entry["bboxes"].append(box)
            entry["centers"].append((cx, cy))
            entry["detected_flags"].append(True)
            entry["cls_id"] = _cls_id(p)
            self._last_seen[key] = (frame_idx, _cls_id(p), box)

        # Associate missed GT boxes with active tracks that were NOT detected this frame
        claimed_tracks: set[str] = set()
        for fn_idx, g in enumerate(fn_gts):
            g_cls = _cls_id(g)
            g_box = _box_tuple(g)
            best_key: str | None = None
            best_iou = self._missed_iou_thresh

            for key, (last_frame, last_cls, last_box) in self._last_seen.items():
                if key in seen_track_keys or key in claimed_tracks:
                    continue
                if (frame_idx - last_frame) > self._max_gap_frames:
                    continue
                if last_cls != g_cls:
                    continue
                iou = compute_iou(g_box, last_box)
                if iou >= best_iou:
                    best_iou = iou
                    best_key = key

            if best_key is not None:
                claimed_tracks.add(best_key)
                entry = self.history[best_key]
                entry["frames_visible"] += 1
                entry["missed_frames"].append(frame_idx)
                entry["detected_flags"].append(False)
            else:
                syn_key = f"fn_{frame_idx}_{fn_idx}"
                entry = self._init_entry(syn_key, g_cls)
                entry["frames_visible"] += 1
                entry["missed_frames"].append(frame_idx)
                entry["detected_flags"].append(False)

    def compute_temporal_metrics(self) -> list[TemporalObjectMetrics]:
        results: list[TemporalObjectMetrics] = []
        for tid, h in self.history.items():
            flags: list[bool] = h["detected_flags"]
            centers: list[tuple[float, float]] = h["centers"]

            consistency = (
                h["frames_detected"] / h["frames_visible"] if h["frames_visible"] > 0 else 0.0
            )
            flicker = sum(1 for i in range(1, len(flags)) if flags[i] != flags[i - 1])

            if len(centers) >= 2:
                disps = [
                    float(np.linalg.norm(np.array(centers[i]) - np.array(centers[i - 1])))
                    for i in range(1, len(centers))
                ]
                jitter_var = float(np.var(disps))
            else:
                jitter_var = 0.0

            max_streak = cur_streak = 0
            for flag in flags:
                if flag:
                    cur_streak += 1
                    max_streak = max(max_streak, cur_streak)
                else:
                    cur_streak = 0

            results.append(
                TemporalObjectMetrics(
                    track_id=str(tid),
                    class_id=h["cls_id"],
                    frames_visible=int(h["frames_visible"]),
                    frames_detected=int(h["frames_detected"]),
                    consistency=round(consistency, 4),
                    flicker_count=flicker,
                    center_jitter_var=round(jitter_var, 4),
                    max_persist_streak=max_streak,
                    missed_frames=list(h["missed_frames"]),
                )
            )
        return results
