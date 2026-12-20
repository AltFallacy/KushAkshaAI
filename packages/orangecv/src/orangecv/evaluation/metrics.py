# SPDX-License-Identifier: Apache-2.0

"""Detection metrics: P/R/F1, per-class breakdown, and small/medium/large analysis."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ..core.config import FilterConfig
from ..core.types import BBox, ClassSchema


def _cls_id(item: Any) -> int:
    if isinstance(item, dict):
        val = item.get("cls_id", item.get("class_id", 0))
        return int(0 if val is None else val)
    return int(item.class_id)


def _conf(item: Any) -> float:
    if isinstance(item, dict):
        val = item.get("conf", item.get("confidence", 1.0))
        return float(1.0 if val is None else val)
    return float(item.confidence)


def _area(item: Any) -> float:
    if isinstance(item, dict):
        if "area" in item:
            return float(item["area"])
        box = item["box"]
        if isinstance(box, BBox):
            return box.normalized().area
        return max(0.0, float(box[2] - box[0]) * float(box[3] - box[1]))
    shape = item.shape if hasattr(item, "shape") else item.box
    box = shape if isinstance(shape, BBox) else shape.bounding_box()
    return box.normalized().area


def compute_frame_metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def filter_predictions_by_conf(
    preds: Sequence[Any],
    conf_thresh: float | None,
    *,
    filter_config: FilterConfig | None = None,
) -> list[Any]:
    if conf_thresh is None:
        cfg = filter_config if filter_config is not None else FilterConfig()
        return [p for p in preds if _conf(p) >= cfg.min_conf_for(_cls_id(p))]
    return [p for p in preds if _conf(p) >= float(conf_thresh)]


def categorize_by_size(
    area_px: float,
    frame_area: float,
    *,
    small_thresh: float = 0.005,
    medium_thresh: float = 0.050,
) -> str:
    ratio = area_px / frame_area if frame_area > 0 else 0.0
    if ratio < small_thresh:
        return "small"
    if ratio < medium_thresh:
        return "medium"
    return "large"


def build_per_class_frame_metrics(
    tp_pairs: Sequence[tuple[int, int]],
    fp_idxs: Sequence[int],
    fn_idxs: Sequence[int],
    dup_idxs: Sequence[int],
    preds: Sequence[Any],
    gts: Sequence[Any],
    schema: ClassSchema | None = None,
) -> dict[str, dict[str, int]]:
    def _name(cid: int) -> str:
        return schema.name_for(cid) if schema is not None else f"class_{cid}"

    per_class: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for pi, _gi in tp_pairs:
        per_class[_name(_cls_id(preds[pi]))]["tp"] += 1
    for pi in fp_idxs:
        per_class[_name(_cls_id(preds[pi]))]["fp"] += 1
    for pi in dup_idxs:
        per_class[_name(_cls_id(preds[pi]))]["fp"] += 1
    for gi in fn_idxs:
        per_class[_name(_cls_id(gts[gi]))]["fn"] += 1
    return dict(per_class)


def build_per_size_frame_metrics(
    tp_pairs: Sequence[tuple[int, int]],
    fp_idxs: Sequence[int],
    fn_idxs: Sequence[int],
    dup_idxs: Sequence[int],
    preds: Sequence[Any],
    gts: Sequence[Any],
    frame_area: float,
    *,
    small_thresh: float = 0.005,
    medium_thresh: float = 0.050,
) -> dict[str, dict[str, int]]:
    per_size = {sz: {"tp": 0, "fp": 0, "fn": 0} for sz in ("small", "medium", "large")}
    for _pi, gi in tp_pairs:
        sz = categorize_by_size(
            _area(gts[gi]), frame_area, small_thresh=small_thresh, medium_thresh=medium_thresh
        )
        per_size[sz]["tp"] += 1
    for pi in [*fp_idxs, *dup_idxs]:
        sz = categorize_by_size(
            _area(preds[pi]), frame_area, small_thresh=small_thresh, medium_thresh=medium_thresh
        )
        per_size[sz]["fp"] += 1
    for gi in fn_idxs:
        sz = categorize_by_size(
            _area(gts[gi]), frame_area, small_thresh=small_thresh, medium_thresh=medium_thresh
        )
        per_size[sz]["fn"] += 1
    return per_size


def accumulate_overall_metrics(per_frame_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(r["tp"]) for r in per_frame_results)
    fp = sum(int(r["fp"]) for r in per_frame_results)
    fn = sum(int(r["fn"]) for r in per_frame_results)
    metrics = compute_frame_metrics(tp, fp, fn)
    metrics["total_frames_evaluated"] = len(per_frame_results)
    return metrics


def accumulate_class_metrics(
    per_frame_results: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    acc: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for frame_res in per_frame_results:
        for cls_name, counts in frame_res.get("per_class", {}).items():
            acc[cls_name]["tp"] += int(counts["tp"])
            acc[cls_name]["fp"] += int(counts["fp"])
            acc[cls_name]["fn"] += int(counts["fn"])
    return {name: compute_frame_metrics(c["tp"], c["fp"], c["fn"]) for name, c in acc.items()}


def accumulate_size_metrics(
    per_frame_results: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    acc = {sz: {"tp": 0, "fp": 0, "fn": 0} for sz in ("small", "medium", "large")}
    for frame_res in per_frame_results:
        for sz, counts in frame_res.get("per_size", {}).items():
            acc[sz]["tp"] += int(counts["tp"])
            acc[sz]["fp"] += int(counts["fp"])
            acc[sz]["fn"] += int(counts["fn"])
    return {sz: compute_frame_metrics(c["tp"], c["fp"], c["fn"]) for sz, c in acc.items()}
