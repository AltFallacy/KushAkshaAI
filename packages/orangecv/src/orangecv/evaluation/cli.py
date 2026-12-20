# SPDX-License-Identifier: Apache-2.0

"""Headless CLI runner for running evaluation/inference inside any Python venv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2

from ..annotation.class_map import load_class_schema_from_yaml
from ..annotation.yolo_codec import load_yolo_labels
from ..core.types import ClassSchema
from ..media.sources import SingleImageSource, VideoSource, open_media_source
from ..models.yolo_adapter import YOLOAdapter
from .failure_log import FailureEvent
from .matching import match_predictions_to_gt
from .metrics import compute_frame_metrics, filter_predictions_by_conf
from .runner import EvaluationConfig, EvaluationReport, evaluate_sequence
from .temporal import TemporalObjectMetrics
from .visualize import draw_eval_frame


def serialize_report(
    report: EvaluationReport,
    *,
    preview_path: str | None = None,
    preview_fps: float = 30.0,
) -> dict[str, Any]:
    """Serialize EvaluationReport into a JSON-compatible dict."""
    temporal_dicts = [
        {
            "track_id": t.track_id,
            "class_id": t.class_id,
            "frames_visible": t.frames_visible,
            "frames_detected": t.frames_detected,
            "consistency": t.consistency,
            "flicker_count": t.flicker_count,
            "center_jitter_var": t.center_jitter_var,
            "max_persist_streak": t.max_persist_streak,
            "missed_frames": list(t.missed_frames),
        }
        for t in report.temporal
    ]
    event_dicts = [
        {
            "event_type": e.event_type,
            "frame_idx": e.frame_idx,
            "frame_id": e.frame_id,
            "track_id": e.track_id,
            "details": dict(e.details),
            "snapshot_path": e.snapshot_path,
        }
        for e in report.failure_events
    ]
    return {
        "overall": report.overall,
        "per_class": report.per_class,
        "per_size": report.per_size,
        "temporal": temporal_dicts,
        "failure_events": event_dicts,
        "per_frame": report.per_frame,
        "export_dir": report.export_dir,
        "preview_path": preview_path,
        "preview_fps": preview_fps,
    }


def deserialize_report(payload: dict[str, Any]) -> tuple[EvaluationReport, str | None, float]:
    """Reconstruct EvaluationReport + optional preview metadata from JSON dict."""
    temporal = [
        TemporalObjectMetrics(
            track_id=str(t["track_id"]),
            class_id=t.get("class_id"),
            frames_visible=int(t["frames_visible"]),
            frames_detected=int(t["frames_detected"]),
            consistency=float(t["consistency"]),
            flicker_count=int(t["flicker_count"]),
            center_jitter_var=float(t["center_jitter_var"]),
            max_persist_streak=int(t["max_persist_streak"]),
            missed_frames=[int(x) for x in t.get("missed_frames", [])],
        )
        for t in payload.get("temporal", [])
    ]
    events = [
        FailureEvent(
            event_type=str(e["event_type"]),
            frame_idx=e.get("frame_idx"),
            frame_id=e.get("frame_id"),
            track_id=e.get("track_id"),
            details=dict(e.get("details", {})),
            snapshot_path=e.get("snapshot_path"),
        )
        for e in payload.get("failure_events", [])
    ]
    report = EvaluationReport(
        overall=dict(payload.get("overall", {})),
        per_class=dict(payload.get("per_class", {})),
        per_size=dict(payload.get("per_size", {})),
        temporal=temporal,
        failure_events=events,
        per_frame=list(payload.get("per_frame", [])),
        export_dir=payload.get("export_dir"),
    )
    return report, payload.get("preview_path"), float(payload.get("preview_fps") or 30.0)


def _emit_progress(pct: int, msg: str) -> None:
    print(f"KUSHAKSHA_PROGRESS {json.dumps({'pct': int(pct), 'msg': str(msg)})}", flush=True)


def run_from_config(cfg_data: dict[str, Any], report_out: str | Path) -> dict[str, Any]:
    media_path = str(cfg_data["media_path"])
    model_path = str(cfg_data["model_path"])
    gt_dir = cfg_data.get("gt_dir") or None
    yaml_path = cfg_data.get("yaml_path") or None
    out_dir = cfg_data.get("output_dir") or None
    preview_path = cfg_data.get("preview_path") or None
    device: str | int = cfg_data.get("device", 0)
    use_track = bool(cfg_data.get("use_track", True))
    iou_thresh = float(cfg_data.get("iou_thresh", 0.50))
    conf_thresh = float(cfg_data.get("conf_thresh", 0.25))
    class_aware = bool(cfg_data.get("class_aware", True))

    schema: ClassSchema | None = None
    if yaml_path and Path(yaml_path).is_file():
        schema = load_class_schema_from_yaml(yaml_path)

    source = open_media_source(media_path)
    preview_fps = float(source.fps) if isinstance(source, VideoSource) and source.fps > 0 else 10.0
    if isinstance(source, VideoSource):
        preview_fps = float(source.fps or 30.0)

    is_single_image = isinstance(source, SingleImageSource)
    video_save_path = None if is_single_image else preview_path

    eval_cfg = EvaluationConfig(
        iou_thresh=iou_thresh,
        conf_thresh=conf_thresh,
        class_aware=class_aware,
        save_video_path=video_save_path,
        output_dir=out_dir,
    )

    adapter = YOLOAdapter()
    try:
        adapter.load(model_path, device=device, half=(device != "cpu"))
        # If no class schema YAML was supplied, read class names from the model when present
        if schema is None and hasattr(adapter, "_model") and adapter._model is not None:
            names = getattr(adapter._model, "names", None)
            if isinstance(names, dict):
                from ..core.types import ClassDefinition

                schema = ClassSchema(
                    name="model",
                    classes={
                        int(k): ClassDefinition(class_id=int(k), name=str(v))
                        for k, v in names.items()
                    },
                )

        def _predict(img):
            if use_track and not is_single_image:
                return adapter.track(img, conf=conf_thresh)
            return adapter.predict(img, conf=conf_thresh)

        report = evaluate_sequence(
            source,
            _predict,
            gt_dir=gt_dir,
            schema=schema,
            config=eval_cfg,
            progress_cb=_emit_progress,
        )

        # For single image files, render and write a lossless PNG preview directly
        actual_preview = preview_path
        if is_single_image and preview_path is not None:
            frame = source.get_frame(0)
            meta = source.get_meta(0)
            preds = filter_predictions_by_conf(_predict(frame), conf_thresh)
            gts = []
            if gt_dir is not None:
                lbl_path = Path(gt_dir) / f"{meta.frame_id}.txt"
                if lbl_path.is_file():
                    gts = load_yolo_labels(lbl_path, meta.width, meta.height)
            match = match_predictions_to_gt(
                preds, gts, iou_thresh=iou_thresh, class_aware=class_aware
            )
            fm = compute_frame_metrics(
                len(match.tp_pairs),
                len(match.fp_idxs) + len(match.dup_idxs),
                len(match.fn_idxs),
            )
            vis = draw_eval_frame(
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
            p_out = Path(preview_path)
            p_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p_out), vis)
            actual_preview = str(p_out)

        payload = serialize_report(report, preview_path=actual_preview, preview_fps=preview_fps)
        out_p = Path(report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload), encoding="utf-8")
        return payload
    finally:
        source.close()
        adapter.unload()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OrangeCV headless evaluation runner")
    parser.add_argument("--config", required=True, help="Path to JSON run config")
    parser.add_argument("--report-out", required=True, help="Path to output JSON report")
    args = parser.parse_args(argv)
    cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_from_config(cfg_data, args.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
