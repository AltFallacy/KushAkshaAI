# SPDX-License-Identifier: Apache-2.0

"""Headless OpenCV evaluation overlay drawer (migrated from eval_pipeline.py)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from ..core.drawing import draw_bbox
from ..core.types import BBox, ClassSchema

VIZ_GT = (0, 255, 0)
VIZ_TP = (255, 255, 0)
VIZ_FP = (0, 0, 255)
VIZ_FN = (0, 165, 255)
VIZ_DUPLICATE = (255, 0, 255)


def _box_of(item: Any) -> Any:
    if isinstance(item, dict):
        return item["box"]
    shape = item.shape if hasattr(item, "shape") else item.box
    return shape if isinstance(shape, BBox) else shape.bounding_box()


def _cls_id(item: Any) -> int:
    if isinstance(item, dict):
        val = item.get("cls_id", item.get("class_id", 0))
        return int(0 if val is None else val)
    return int(item.class_id)


def draw_eval_frame(
    frame: np.ndarray,
    gts: Sequence[Any],
    preds: Sequence[Any],
    tp_pairs: Sequence[tuple[int, int]],
    fp_idxs: Sequence[int],
    fn_idxs: Sequence[int],
    dup_idxs: Sequence[int],
    schema: ClassSchema | None,
    frame_metrics: dict[str, Any],
) -> np.ndarray:
    vis = frame.copy()

    def _name(cid: int) -> str:
        return schema.name_for(cid) if schema is not None else f"class_{cid}"

    fn_set = set(fn_idxs)
    for gi, g in enumerate(gts):
        color = VIZ_FN if gi in fn_set else VIZ_GT
        prefix = "FN" if gi in fn_set else "GT"
        draw_bbox(
            vis,
            _box_of(g),
            label=f"{prefix}:{_name(_cls_id(g))}",
            color=color,
            thickness=1,
            in_place=True,
        )

    matched_preds = {pi for pi, _ in tp_pairs}
    dup_set = set(dup_idxs)
    for pi, p in enumerate(preds):
        conf = float(p.get("conf", 0.0) if isinstance(p, dict) else p.confidence)
        tid = p.get("track_id") if isinstance(p, dict) else p.track_id
        lbl = f"{_name(_cls_id(p))} {conf:.2f}"
        if tid is not None:
            lbl += f" T{tid}"
        if pi in dup_set:
            draw_bbox(vis, _box_of(p), label=f"DUP:{lbl}", color=VIZ_DUPLICATE, in_place=True)
        elif pi in matched_preds:
            draw_bbox(vis, _box_of(p), label=f"TP:{lbl}", color=VIZ_TP, in_place=True)
        else:
            draw_bbox(vis, _box_of(p), label=f"FP:{lbl}", color=VIZ_FP, in_place=True)

    overlay = [
        f"TP:{frame_metrics['tp']} FP:{frame_metrics['fp']} FN:{frame_metrics['fn']}",
        (
            f"P:{frame_metrics['precision']:.2f} "
            f"R:{frame_metrics['recall']:.2f} "
            f"F1:{frame_metrics['f1']:.2f}"
        ),
    ]
    for li, line in enumerate(overlay):
        cv2.putText(
            vis,
            line,
            (10, 25 + li * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis
