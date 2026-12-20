# SPDX-License-Identifier: Apache-2.0

"""IoU-based prediction-to-GT matching (supports class-aware and class-agnostic modes)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.geometry import compute_iou
from ..core.types import BBox


@dataclass(slots=True)
class MatchResult:
    tp_pairs: list[tuple[int, int]]  # (pred_idx, gt_idx)
    fp_idxs: list[int]
    fn_idxs: list[int]
    dup_idxs: list[int]


def _box_of(item: Any) -> Any:
    if isinstance(item, dict):
        return item["box"]
    shape = item.shape if hasattr(item, "shape") else item.box
    return shape if isinstance(shape, BBox) else shape.bounding_box()


def _cls_of(item: Any) -> int:
    if isinstance(item, dict):
        val = item.get("cls_id", item.get("class_id", 0))
        return int(0 if val is None else val)
    return int(item.class_id)


def match_predictions_to_gt(
    preds: Sequence[Any],
    gts: Sequence[Any],
    *,
    iou_thresh: float = 0.50,
    class_aware: bool = True,
) -> MatchResult:
    """Greedy 1-to-1 IoU matching with duplicate detection tagging."""
    if not preds:
        return MatchResult([], [], list(range(len(gts))), [])
    if not gts:
        return MatchResult([], list(range(len(preds))), [], [])

    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        p_box = _box_of(p)
        p_cls = _cls_of(p)
        for gi, g in enumerate(gts):
            if class_aware and p_cls != _cls_of(g):
                continue
            iou_val = compute_iou(p_box, _box_of(g))
            if iou_val >= iou_thresh:
                candidates.append((iou_val, pi, gi))

    candidates.sort(key=lambda item: -item[0])

    matched_preds: set[int] = set()
    matched_gts: set[int] = set()
    tp_pairs: list[tuple[int, int]] = []
    dup_idxs: list[int] = []

    for _iou_val, pi, gi in candidates:
        if gi in matched_gts:
            if pi not in matched_preds:
                dup_idxs.append(pi)
                matched_preds.add(pi)
        elif pi not in matched_preds:
            tp_pairs.append((pi, gi))
            matched_preds.add(pi)
            matched_gts.add(gi)

    fp_idxs = [pi for pi in range(len(preds)) if pi not in matched_preds]
    fn_idxs = [gi for gi in range(len(gts)) if gi not in matched_gts]
    return MatchResult(tp_pairs=tp_pairs, fp_idxs=fp_idxs, fn_idxs=fn_idxs, dup_idxs=dup_idxs)
