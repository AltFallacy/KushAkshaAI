# SPDX-License-Identifier: Apache-2.0

"""YOLO detection (5-column) and segmentation polygon (>5-column) label codec.

Improvements over legacy Main.py:
- Supports both bounding boxes AND segmentation polygons (fixes ValueError crash).
- Tolerates float class IDs (preserving fns.py behavior).
- Supports optional TaxonomyMap remapping during load/save.
- Atomic writes (temp file + os.replace) prevent corruption on crash.
- Zero hardcoded dataset classes.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from ..core.types import AnnotationRecord, AnnotationSource, BBox, Polygon, TaxonomyMap


def load_yolo_labels(
    label_path: str | Path,
    img_w: int,
    img_h: int,
    *,
    taxonomy_map: TaxonomyMap | None = None,
    source: AnnotationSource = AnnotationSource.EXISTING,
) -> list[AnnotationRecord]:
    """Load normalized YOLO bbox and/or polygon labels into AnnotationRecord objects."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
    p = Path(label_path)
    if not p.is_file():
        return []

    records: list[AnnotationRecord] = []
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) < 5:
            raise ValueError(f"Malformed YOLO line {line_no} in {p}: expected >=5 values")

        raw_cid = int(float(parts[0]))
        if taxonomy_map is not None:
            mapped = taxonomy_map.map_id(raw_cid)
            if mapped is None:
                continue
            cls_id = mapped
        else:
            cls_id = raw_cid

        coords = [float(v) for v in parts[1:]]
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            shape: BBox | Polygon = BBox.from_yolo_norm(cx, cy, bw, bh, img_w, img_h)
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            shape = Polygon.from_yolo_norm(coords, img_w, img_h)
        else:
            raise ValueError(
                f"Malformed YOLO geometry at line {line_no} in {p}: "
                f"got {len(coords)} coordinates (expected 4 or even >=6)"
            )

        records.append(AnnotationRecord(class_id=cls_id, shape=shape, source=source))
    return records


def save_yolo_labels(
    label_path: str | Path,
    records: Sequence[AnnotationRecord],
    img_w: int,
    img_h: int,
    *,
    taxonomy_map: TaxonomyMap | None = None,
    atomic: bool = True,
) -> Path:
    """Write AnnotationRecord items to normalized YOLO .txt format (det & seg)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
    p = Path(label_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for rec in records:
        cls_id = rec.class_id
        if taxonomy_map is not None:
            mapped = taxonomy_map.map_id(cls_id)
            if mapped is None:
                continue
            cls_id = mapped

        if isinstance(rec.shape, BBox):
            cx, cy, bw, bh = rec.shape.to_yolo_norm(img_w, img_h)
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        elif isinstance(rec.shape, Polygon):
            flat = rec.shape.to_yolo_norm(img_w, img_h)
            coord_str = " ".join(f"{val:.6f}" for val in flat)
            lines.append(f"{cls_id} {coord_str}")
        else:
            raise TypeError(f"Unsupported shape type: {type(rec.shape).__name__}")

    content = ("\n".join(lines) + "\n") if lines else ""
    if atomic:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, p)
    else:
        p.write_text(content, encoding="utf-8")
    return p
