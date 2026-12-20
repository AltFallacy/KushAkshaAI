# SPDX-License-Identifier: Apache-2.0

"""IoU-based annotation merge & deduplication (ported from Main.py:427-432)."""

from __future__ import annotations

from collections.abc import Sequence

from ..core.geometry import compute_iou
from ..core.types import AnnotationRecord, BBox, Polygon


def _shape_bbox(shape: BBox | Polygon) -> BBox:
    return shape if isinstance(shape, BBox) else shape.bounding_box()


def merge_annotations(
    existing: Sequence[AnnotationRecord],
    incoming: Sequence[AnnotationRecord],
    *,
    iou_threshold: float = 0.50,
    match_same_class_only: bool = False,
) -> list[AnnotationRecord]:
    """Merge incoming records into existing ones, suppressing duplicates by IoU."""
    merged = list(existing)
    for rec in incoming:
        rec_box = _shape_bbox(rec.shape)
        is_dup = False
        for cur in merged:
            if match_same_class_only and cur.class_id != rec.class_id:
                continue
            if compute_iou(_shape_bbox(cur.shape), rec_box) >= iou_threshold:
                is_dup = True
                break
        if not is_dup:
            merged.append(rec)
    return merged
