# SPDX-License-Identifier: Apache-2.0

"""Dataset integrity validator (orphans, malformed lines, YAML checks, image health)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..core.io import read_image
from ..core.types import ClassSchema
from ..media.sources import list_image_files


@dataclass(slots=True)
class DatasetHealthReport:
    total_images: int = 0
    total_labels: int = 0
    annotation_count: int = 0
    annotated_images: int = 0
    unannotated_images: int = 0
    images_without_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    empty_labels: list[str] = field(default_factory=list)
    malformed_lines: list[str] = field(default_factory=list)
    corrupted_images: list[str] = field(default_factory=list)
    invalid_class_indices: list[str] = field(default_factory=list)
    duplicate_stems: list[str] = field(default_factory=list)
    class_counts: dict[int, int] = field(default_factory=dict)
    format_distribution: dict[str, int] = field(default_factory=dict)
    image_dimensions: dict[str, int] = field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        return not (
            self.images_without_labels
            or self.orphan_labels
            or self.malformed_lines
            or self.corrupted_images
            or self.invalid_class_indices
            or self.duplicate_stems
        )


def validate_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    *,
    schema: ClassSchema | None = None,
    check_image_integrity: bool = True,
) -> DatasetHealthReport:
    """Audit an images/labels directory pair without mutating any files."""
    img_paths = list_image_files(images_dir)
    lbl_root = Path(labels_dir)
    lbl_paths = (
        sorted(p for p in lbl_root.glob("*.txt") if p.is_file()) if lbl_root.is_dir() else []
    )

    stem_counter = Counter(p.stem for p in img_paths)
    dup_stems = sorted(s for s, cnt in stem_counter.items() if cnt > 1)

    img_stems = set(stem_counter.keys())
    lbl_stems = {p.stem for p in lbl_paths}
    counts: Counter[int] = Counter()
    fmt_counts: Counter[str] = Counter()
    dim_counts: Counter[str] = Counter()
    corrupted: list[str] = []

    for img_path in img_paths:
        fmt_counts[img_path.suffix.lower()] += 1
        if check_image_integrity:
            try:
                img = read_image(img_path)
                h, w = img.shape[:2]
                dim_counts[f"{w}x{h}"] += 1
            except (FileNotFoundError, OSError):
                corrupted.append(img_path.name)

    report = DatasetHealthReport(
        total_images=len(img_paths),
        total_labels=len(lbl_paths),
        images_without_labels=sorted(img_stems - lbl_stems),
        orphan_labels=sorted(lbl_stems - img_stems),
        corrupted_images=corrupted,
        duplicate_stems=dup_stems,
        format_distribution=dict(sorted(fmt_counts.items())),
        image_dimensions=dict(sorted(dim_counts.items())),
    )

    valid_class_ids = set(schema.classes.keys()) if schema and schema.classes else None
    non_empty_stems: set[str] = set()
    total_anns = 0

    for lbl_path in lbl_paths:
        lines = [
            ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not lines:
            report.empty_labels.append(lbl_path.name)
            continue
        non_empty_stems.add(lbl_path.stem)
        for idx, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) < 5:
                report.malformed_lines.append(f"{lbl_path.name}:{idx} (<5 cols)")
                continue
            try:
                cid = int(float(parts[0]))
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                report.malformed_lines.append(f"{lbl_path.name}:{idx} (non-numeric)")
                continue
            if len(coords) != 4 and (len(coords) < 6 or len(coords) % 2 != 0):
                report.malformed_lines.append(f"{lbl_path.name}:{idx} (bad geometry len)")
                continue
            if any(v < 0.0 or v > 1.0 for v in coords):
                report.malformed_lines.append(f"{lbl_path.name}:{idx} (out of [0,1] bounds)")
                continue
            if valid_class_ids is not None and cid not in valid_class_ids:
                report.invalid_class_indices.append(f"{lbl_path.name}:{idx} (class {cid})")
            counts[cid] += 1
            total_anns += 1

    report.annotation_count = total_anns
    report.annotated_images = len(img_stems & non_empty_stems)
    report.unannotated_images = max(0, len(img_stems) - report.annotated_images)
    report.class_counts = dict(sorted(counts.items()))
    return report
