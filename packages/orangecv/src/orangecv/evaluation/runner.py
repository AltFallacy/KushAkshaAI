# SPDX-License-Identifier: Apache-2.0

"""Callable headless evaluation pipeline orchestrator."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..annotation.yolo_codec import load_yolo_labels
from ..core.types import ClassSchema, Detection
from ..media.sources import FrameSource
from ..media.writer import VideoWriterContext
from .export import export_results
from .failure_log import FailureEvent, FailureLogger
from .matching import match_predictions_to_gt
from .metrics import (
    accumulate_class_metrics,
    accumulate_overall_metrics,
    accumulate_size_metrics,
    build_per_class_frame_metrics,
    build_per_size_frame_metrics,
    compute_frame_metrics,
    filter_predictions_by_conf,
)
from .temporal import ObjectTracker, TemporalObjectMetrics
from .visualize import draw_eval_frame


@dataclass(slots=True)
class EvaluationConfig:
    iou_thresh: float = 0.50
    conf_thresh: float | None = 0.25
    class_aware: bool = True
    process_every_n: int = 1
    small_thresh: float = 0.005
    medium_thresh: float = 0.050
    fp_alert_thresh: int = 3
    flicker_thresh: int = 4
    jitter_thresh: float = 50.0
    save_failure_frames: bool = False
    save_video_path: str | None = None
    output_dir: str | None = None


@dataclass(slots=True)
class EvaluationReport:
    overall: dict[str, Any]
    per_class: dict[str, dict[str, Any]]
    per_size: dict[str, dict[str, Any]]
    temporal: list[TemporalObjectMetrics]
    failure_events: list[FailureEvent]
    per_frame: list[dict[str, Any]] = field(default_factory=list)
    export_dir: str | None = None


PredictFn = Callable[[np.ndarray], list[Detection]]


def evaluate_sequence(
    source: FrameSource,
    predict_fn: PredictFn,
    *,
    gt_dir: str | Path | None = None,
    schema: ClassSchema | None = None,
    config: EvaluationConfig | None = None,
    progress_cb: Callable[[int, str], Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> EvaluationReport:
    """Evaluate predictions across a FrameSource with optional GT matching & export."""
    cfg = config if config is not None else EvaluationConfig()
    total = len(source)
    step = max(1, int(cfg.process_every_n))

    tracker = ObjectTracker()
    failure_logger = FailureLogger(cfg.output_dir, save_frames=cfg.save_failure_frames)
    per_frame_results: list[dict[str, Any]] = []
    writer: VideoWriterContext | None = None

    try:
        for idx in range(0, total, step):
            if cancel_event is not None and cancel_event.is_set():
                break

            frame = source.get_frame(idx)
            meta = source.get_meta(idx)
            frame_area = float(meta.width * meta.height)

            raw_preds = predict_fn(frame)
            preds = filter_predictions_by_conf(raw_preds, cfg.conf_thresh)

            gts = []
            if gt_dir is not None:
                lbl_path = Path(gt_dir) / f"{meta.frame_id}.txt"
                if lbl_path.is_file():
                    gts = load_yolo_labels(lbl_path, meta.width, meta.height)

            match = match_predictions_to_gt(
                preds, gts, iou_thresh=cfg.iou_thresh, class_aware=cfg.class_aware
            )
            tp_count = len(match.tp_pairs)
            fp_count = len(match.fp_idxs) + len(match.dup_idxs)
            fn_count = len(match.fn_idxs)
            fm = compute_frame_metrics(tp_count, fp_count, fn_count)

            per_class_fm = build_per_class_frame_metrics(
                match.tp_pairs, match.fp_idxs, match.fn_idxs, match.dup_idxs, preds, gts, schema
            )
            per_size_fm = build_per_size_frame_metrics(
                match.tp_pairs,
                match.fp_idxs,
                match.fn_idxs,
                match.dup_idxs,
                preds,
                gts,
                frame_area,
                small_thresh=cfg.small_thresh,
                medium_thresh=cfg.medium_thresh,
            )

            per_frame_results.append(
                {
                    "frame_idx": idx,
                    "frame_id": meta.frame_id,
                    **fm,
                    "per_class": per_class_fm,
                    "per_size": per_size_fm,
                    "dup_count": len(match.dup_idxs),
                }
            )

            tp_preds = [preds[pi] for pi, _ in match.tp_pairs]
            fn_gts = [gts[gi] for gi in match.fn_idxs]
            tracker.update(idx, tp_preds, fn_gts)

            ann_frame: np.ndarray | None = None
            need_vis = cfg.save_video_path is not None or cfg.save_failure_frames
            if need_vis:
                ann_frame = draw_eval_frame(
                    frame,
                    gts,
                    preds,
                    match.tp_pairs,
                    match.fp_idxs,
                    match.fn_idxs,
                    match.dup_idxs,
                    schema,
                    fm,
                )

            if fp_count >= cfg.fp_alert_thresh:
                failure_logger.log_frame_event(
                    "high_fp",
                    idx,
                    meta.frame_id,
                    {"fp_count": fp_count, "tp_count": tp_count},
                    annotated_frame=ann_frame,
                )
            if fn_count > 0:
                failure_logger.log_frame_event(
                    "fn_event",
                    idx,
                    meta.frame_id,
                    {"fn_count": fn_count},
                    annotated_frame=ann_frame,
                )
            if match.dup_idxs:
                failure_logger.log_frame_event(
                    "duplicate",
                    idx,
                    meta.frame_id,
                    {"dup_count": len(match.dup_idxs)},
                    annotated_frame=ann_frame,
                )

            if cfg.save_video_path is not None and ann_frame is not None:
                if writer is None:
                    writer = VideoWriterContext(cfg.save_video_path, meta.width, meta.height)
                writer.write(ann_frame)

            if progress_cb is not None:
                pct = int(((idx + 1) / max(1, total)) * 100)
                progress_cb(pct, f"Frame {idx + 1}/{total}")
    finally:
        if writer is not None:
            writer.close()

    overall = accumulate_overall_metrics(per_frame_results)
    per_class = accumulate_class_metrics(per_frame_results)
    per_size = accumulate_size_metrics(per_frame_results)
    overall["per_size"] = per_size
    temporal = tracker.compute_temporal_metrics()
    failure_logger.log_temporal_failures(
        temporal, flicker_thresh=cfg.flicker_thresh, jitter_thresh=cfg.jitter_thresh
    )

    export_dir_str: str | None = None
    if cfg.output_dir is not None:
        exported = export_results(
            cfg.output_dir,
            overall=overall,
            per_video={"sequence": {**overall, "failure_summary": failure_logger.get_summary()}},
            per_class=per_class,
            temporal=[t.to_dict() for t in temporal],
            failure_events=[e.to_dict() for e in failure_logger.events],
        )
        export_dir_str = str(exported)

    return EvaluationReport(
        overall=overall,
        per_class=per_class,
        per_size=per_size,
        temporal=temporal,
        failure_events=failure_logger.events,
        per_frame=per_frame_results,
        export_dir=export_dir_str,
    )
