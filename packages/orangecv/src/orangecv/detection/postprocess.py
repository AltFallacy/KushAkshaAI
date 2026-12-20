# SPDX-License-Identifier: Apache-2.0

"""Taxonomy-independent detection post-processing (migrated from detection_core.py)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..core.config import FilterConfig
from ..core.types import BBox, Detection, TaxonomyMap
from .filters import is_valid_detection


def _to_numpy(tensor_or_array: Any) -> Any:
    if hasattr(tensor_or_array, "cpu"):
        return tensor_or_array.cpu().numpy()
    return tensor_or_array


def process_detections(
    results: Iterable[Any],
    model_names: Mapping[int, str],
    *,
    taxonomy_map: TaxonomyMap | None = None,
    filter_config: FilterConfig | None = None,
    ocr_service: Any = None,
    frame: Any = None,
) -> list[Detection]:
    """Convert Ultralytics-compatible Results objects into typed Detection records.

    Always casts confidences to native Python floats (JSON-safe) and keeps
    OCR / taxonomy mapping strictly optional.
    """
    detections: list[Detection] = []

    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue

        coords = _to_numpy(boxes.xyxy)
        if len(coords) == 0:
            continue
        confs = _to_numpy(boxes.conf)
        clses = _to_numpy(boxes.cls)

        is_track = bool(getattr(boxes, "is_track", False))
        raw_ids = getattr(boxes, "id", None)
        track_ids = _to_numpy(raw_ids) if is_track and raw_ids is not None else [None] * len(coords)

        for xyxy, conf_raw, raw_cls, track_raw in zip(
            coords, confs, clses, track_ids, strict=False
        ):
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            raw_cls_id = int(raw_cls)
            conf = float(conf_raw)
            track_id = int(track_raw) if track_raw is not None else None

            if taxonomy_map is not None:
                mapped = taxonomy_map.map_id(raw_cls_id)
                if mapped is None:
                    continue
                cls_id = mapped
            else:
                cls_id = raw_cls_id

            w, h = x2 - x1, y2 - y1
            if not is_valid_detection(cls_id, conf, w, h, filter_config=filter_config):
                continue

            raw_name = model_names.get(raw_cls_id, f"class_{raw_cls_id}")
            meta: dict[str, Any] = {"raw_class_id": raw_cls_id}
            if ocr_service is not None and track_id is not None:
                cached = ocr_service.get_cached(track_id)
                if cached is not None:
                    meta["ocr_text"] = cached
                elif frame is not None and not ocr_service.is_pending(track_id):
                    ocr_service.submit(track_id, frame, (int(x1), int(y1), int(x2), int(y2)))

            detections.append(
                Detection(
                    box=BBox(x1, y1, x2, y2),
                    class_id=cls_id,
                    confidence=conf,
                    label=f"{raw_name} {conf:.2f}",
                    track_id=track_id,
                    metadata=meta,
                )
            )

    return detections
