# SPDX-License-Identifier: Apache-2.0

"""Hardened dataset file operations (zero DL dependencies, explicit overwrite safety).

Extends the 5 legacy `fns.py` functions with:
- Safe multi-dot stem handling (`Path.stem`) & supported image extension filtering.
- Reproducible RNG seeds, stratified splitting, and group-preserving splitting.
- Dataset creation, merging, filtering, class remapping/merging/removal,
  duplicate image detection, explicit file removal, and YOLO <-> COCO JSON conversion.
- Non-mutating overwrite guard (`overwrite=False` by default) & cancellation hooks.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import threading
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..annotation.yolo_codec import load_yolo_labels, save_yolo_labels
from ..core.io import get_image_metadata, read_image
from ..core.types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    ClassSchema,
    Polygon,
    TaxonomyMap,
)
from ..media.sources import list_image_files
from .yaml_io import save_data_yaml


@dataclass(slots=True)
class DatasetOpResult:
    processed: int = 0
    skipped: int = 0
    counts_by_split: dict[str, int] = field(default_factory=dict)
    skipped_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False


def contains_class(label_file: str | Path, target_class: int) -> bool:
    """Return True if target_class appears in a YOLO label file (int or float IDs)."""
    p = Path(label_file)
    if not p.is_file():
        return False
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if int(float(parts[0])) == int(target_class):
            return True
    return False


def _read_primary_class(label_file: Path) -> int | None:
    if not label_file.is_file():
        return None
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            try:
                return int(float(parts[0]))
            except ValueError:
                return None
    return None


def _safe_transfer_file(src: Path, dst: Path, *, move: bool, overwrite: bool) -> bool:
    if dst.exists() and not overwrite:
        return False
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))
    return True


def _transfer_pairs(
    src_images: str | Path,
    src_labels: str | Path,
    dst_images: str | Path,
    dst_labels: str | Path,
    *,
    move: bool,
    sample_size: int | None = None,
    overwrite: bool = False,
    progress_cb: Callable[[int, str], Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> DatasetOpResult:
    dst_img_dir = Path(dst_images)
    dst_lbl_dir = Path(dst_labels)
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    src_lbl_dir = Path(src_labels)

    img_paths = list_image_files(src_images)
    if sample_size is not None:
        img_paths = img_paths[: max(0, int(sample_size))]

    result = DatasetOpResult()
    total = max(1, len(img_paths))
    for idx, img_path in enumerate(img_paths):
        if cancel_event is not None and cancel_event.is_set():
            result.cancelled = True
            break
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        dst_img = dst_img_dir / img_path.name
        dst_lbl = dst_lbl_dir / lbl_path.name
        if not lbl_path.is_file():
            result.skipped += 1
            result.skipped_files.append(img_path.name)
            continue
        if (dst_img.exists() or dst_lbl.exists()) and not overwrite:
            result.skipped += 1
            result.skipped_files.append(f"{img_path.name} (exists)")
            continue
        _safe_transfer_file(img_path, dst_img, move=move, overwrite=overwrite)
        _safe_transfer_file(lbl_path, dst_lbl, move=move, overwrite=overwrite)
        result.processed += 1
        if progress_cb is not None:
            progress_cb(int(((idx + 1) / total) * 100), f"Processed {idx + 1}/{total}")
    return result


def move_images_and_labels(
    src_images: str | Path,
    src_labels: str | Path,
    dst_images: str | Path,
    dst_labels: str | Path,
    sample_size: int | None = None,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[int, str], Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> DatasetOpResult:
    return _transfer_pairs(
        src_images,
        src_labels,
        dst_images,
        dst_labels,
        move=True,
        sample_size=sample_size,
        overwrite=overwrite,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


def copy_images_and_labels(
    src_images: str | Path,
    src_labels: str | Path,
    dst_images: str | Path,
    dst_labels: str | Path,
    sample_size: int | None = None,
    *,
    overwrite: bool = False,
    progress_cb: Callable[[int, str], Any] | None = None,
    cancel_event: threading.Event | None = None,
) -> DatasetOpResult:
    return _transfer_pairs(
        src_images,
        src_labels,
        dst_images,
        dst_labels,
        move=False,
        sample_size=sample_size,
        overwrite=overwrite,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


def conditional_sample_copy(
    src_images: str | Path,
    src_labels: str | Path,
    dst_images: str | Path,
    dst_labels: str | Path,
    sample_size: int,
    target_class: int,
    *,
    seed: int | None = None,
    overwrite: bool = False,
) -> DatasetOpResult:
    """Randomly sample up to sample_size image/label pairs containing target_class."""
    dst_img_dir = Path(dst_images)
    dst_lbl_dir = Path(dst_labels)
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    src_lbl_dir = Path(src_labels)

    valid = [
        img_path
        for img_path in list_image_files(src_images)
        if contains_class(src_lbl_dir / f"{img_path.stem}.txt", target_class)
    ]
    rng = random.Random(seed)
    chosen = rng.sample(valid, min(max(0, int(sample_size)), len(valid)))

    result = DatasetOpResult()
    for img_path in chosen:
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        dst_img = dst_img_dir / img_path.name
        dst_lbl = dst_lbl_dir / lbl_path.name
        if (dst_img.exists() or dst_lbl.exists()) and not overwrite:
            result.skipped += 1
            result.skipped_files.append(f"{img_path.name} (exists)")
            continue
        shutil.copy2(img_path, dst_img)
        shutil.copy2(lbl_path, dst_lbl)
        result.processed += 1
    return result


def reorganize_dataset_split(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    test_ratio: float = 0.0,
    val_dir_name: str = "valid",
    seed: int | None = None,
    stratified: bool = False,
    group_separator: str | None = None,
    overwrite: bool = False,
    cancel_event: threading.Event | None = None,
) -> DatasetOpResult:
    """Reshuffle dataset splits with optional stratification & group preservation."""
    if train_ratio <= 0 or test_ratio < 0 or train_ratio + test_ratio > 1.0:
        raise ValueError("Invalid split ratios: require train_ratio > 0, test_ratio >= 0, sum <= 1")

    src_root = Path(dataset_dir)
    dst_root = Path(output_dir)

    all_items: list[tuple[Path, Path]] = []
    for split_name in ("train", "valid", "val", "test"):
        img_dir = src_root / split_name / "images"
        lbl_dir = src_root / split_name / "labels"
        if img_dir.is_dir():
            for img_path in list_image_files(img_dir):
                all_items.append((img_path, lbl_dir / f"{img_path.stem}.txt"))

    # Also support flat root/images + root/labels layout
    if not all_items and (src_root / "images").is_dir():
        img_dir = src_root / "images"
        lbl_dir = src_root / "labels"
        for img_path in list_image_files(img_dir):
            all_items.append((img_path, lbl_dir / f"{img_path.stem}.txt"))

    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, Path]]] = {"train": [], val_dir_name: []}
    if test_ratio > 0:
        splits["test"] = []

    if group_separator:
        groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
        for item in all_items:
            stem = item[0].stem
            gkey = stem.split(group_separator)[0] if group_separator in stem else stem
            groups[gkey].append(item)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        n_grp = len(group_keys)
        n_tr = int(n_grp * train_ratio)
        n_te = int(n_grp * test_ratio)
        for gk in group_keys[:n_tr]:
            splits["train"].extend(groups[gk])
        val_end = n_grp - n_te if n_te > 0 else n_grp
        for gk in group_keys[n_tr:val_end]:
            splits[val_dir_name].extend(groups[gk])
        if n_te > 0:
            for gk in group_keys[val_end:]:
                splits["test"].extend(groups[gk])
    elif stratified:
        buckets: dict[int | None, list[tuple[Path, Path]]] = defaultdict(list)
        for item in all_items:
            buckets[_read_primary_class(item[1])].append(item)
        for items in buckets.values():
            rng.shuffle(items)
            n = len(items)
            n_tr = int(n * train_ratio)
            n_te = int(n * test_ratio)
            splits["train"].extend(items[:n_tr])
            val_end = n - n_te if n_te > 0 else n
            splits[val_dir_name].extend(items[n_tr:val_end])
            if n_te > 0:
                splits["test"].extend(items[val_end:])
    else:
        rng.shuffle(all_items)
        total = len(all_items)
        n_train = int(total * train_ratio)
        n_test = int(total * test_ratio)
        splits["train"] = all_items[:n_train]
        val_end = total - n_test if n_test > 0 else total
        splits[val_dir_name] = all_items[n_train:val_end]
        if n_test > 0:
            splits["test"] = all_items[val_end:]

    result = DatasetOpResult()
    for split_name, items in splits.items():
        dst_img = dst_root / split_name / "images"
        dst_lbl = dst_root / split_name / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        copied_in_split = 0
        for img_path, lbl_path in items:
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                break
            out_i = dst_img / img_path.name
            if out_i.exists() and not overwrite:
                result.skipped += 1
                result.skipped_files.append(f"{img_path.name} (exists)")
                continue
            shutil.copy2(img_path, out_i)
            if lbl_path.is_file():
                out_l = dst_lbl / lbl_path.name
                if not out_l.exists() or overwrite:
                    shutil.copy2(lbl_path, out_l)
            else:
                result.skipped += 1
                result.skipped_files.append(img_path.name)
            copied_in_split += 1
            result.processed += 1
        result.counts_by_split[split_name] = copied_in_split
        if result.cancelled:
            break
    return result


def create_dataset_structure(
    root_dir: str | Path,
    schema: ClassSchema,
    *,
    val_dir_name: str = "valid",
    include_test: bool = False,
) -> Path:
    """Create standard YOLO dataset directories and data.yaml."""
    root = Path(root_dir)
    splits = ["train", val_dir_name] + (["test"] if include_test else [])
    for split in splits:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
    return save_data_yaml(
        root / "data.yaml",
        schema=schema,
        train_path="train/images",
        val_path=f"{val_dir_name}/images",
        test_path="test/images" if include_test else None,
        root_path=str(root.resolve()),
    )


def merge_datasets(
    source_roots: Sequence[str | Path],
    output_root: str | Path,
    *,
    overwrite: bool = False,
    prefix_on_collision: bool = True,
    cancel_event: threading.Event | None = None,
) -> DatasetOpResult:
    """Merge multiple YOLO dataset roots into a single output dataset."""
    out = Path(output_root)
    result = DatasetOpResult()
    for src_idx, src in enumerate(source_roots):
        src_root = Path(src)
        pairs: list[tuple[str, Path, Path]] = []
        for split_name in ("train", "valid", "val", "test"):
            i_dir = src_root / split_name / "images"
            l_dir = src_root / split_name / "labels"
            if i_dir.is_dir():
                target_split = "valid" if split_name == "val" else split_name
                for ip in list_image_files(i_dir):
                    pairs.append((target_split, ip, l_dir / f"{ip.stem}.txt"))
        if not pairs and (src_root / "images").is_dir():
            for ip in list_image_files(src_root / "images"):
                pairs.append(("train", ip, src_root / "labels" / f"{ip.stem}.txt"))

        for split_name, img_path, lbl_path in pairs:
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                return result
            dst_i_dir = out / split_name / "images"
            dst_l_dir = out / split_name / "labels"
            dst_i_dir.mkdir(parents=True, exist_ok=True)
            dst_l_dir.mkdir(parents=True, exist_ok=True)

            out_stem = img_path.stem
            dst_img = dst_i_dir / img_path.name
            if dst_img.exists() and not overwrite:
                if prefix_on_collision:
                    out_stem = f"ds{src_idx}_{img_path.stem}"
                    dst_img = dst_i_dir / f"{out_stem}{img_path.suffix}"
                else:
                    result.skipped += 1
                    result.skipped_files.append(f"{img_path.name} (collision)")
                    continue
            shutil.copy2(img_path, dst_img)
            if lbl_path.is_file():
                shutil.copy2(lbl_path, dst_l_dir / f"{out_stem}.txt")
            result.processed += 1
            result.counts_by_split[split_name] = result.counts_by_split.get(split_name, 0) + 1
    return result


def filter_dataset(
    src_images: str | Path,
    src_labels: str | Path,
    dst_images: str | Path,
    dst_labels: str | Path,
    *,
    keep_classes: set[int] | None = None,
    drop_unannotated: bool = True,
    overwrite: bool = False,
) -> DatasetOpResult:
    """Copy images and filtered labels (optionally keeping only specific classes)."""
    dst_i = Path(dst_images)
    dst_l = Path(dst_labels)
    dst_i.mkdir(parents=True, exist_ok=True)
    dst_l.mkdir(parents=True, exist_ok=True)
    src_l = Path(src_labels)

    result = DatasetOpResult()
    for img_path in list_image_files(src_images):
        lbl_path = src_l / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            if drop_unannotated:
                result.skipped += 1
                result.skipped_files.append(img_path.name)
                continue
            kept_lines: list[str] = []
        else:
            raw_lines = [
                ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            if keep_classes is None:
                kept_lines = raw_lines
            else:
                kept_lines = [ln for ln in raw_lines if int(float(ln.split()[0])) in keep_classes]
            if drop_unannotated and not kept_lines:
                result.skipped += 1
                result.skipped_files.append(img_path.name)
                continue

        out_i = dst_i / img_path.name
        out_l = dst_l / f"{img_path.stem}.txt"
        if (out_i.exists() or out_l.exists()) and not overwrite:
            result.skipped += 1
            result.skipped_files.append(f"{img_path.name} (exists)")
            continue
        shutil.copy2(img_path, out_i)
        out_l.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
        result.processed += 1
    return result


def remap_dataset_classes(
    labels_dir: str | Path,
    output_labels_dir: str | Path,
    *,
    taxonomy_map: TaxonomyMap | None = None,
    remove_classes: set[int] | None = None,
) -> DatasetOpResult:
    """Remap, merge, or remove class IDs across all YOLO .txt files in a directory."""
    src_dir = Path(labels_dir)
    dst_dir = Path(output_labels_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    result = DatasetOpResult()
    if not src_dir.is_dir():
        return result

    for lbl_path in sorted(p for p in src_dir.glob("*.txt") if p.is_file()):
        new_lines: list[str] = []
        for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if remove_classes and cid in remove_classes:
                continue
            if taxonomy_map is not None:
                mapped = taxonomy_map.map_id(cid)
                if mapped is None:
                    continue
                cid = mapped
            new_lines.append(" ".join([str(cid), *parts[1:]]))

        out_path = dst_dir / lbl_path.name
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(("\n".join(new_lines) + "\n") if new_lines else "", encoding="utf-8")
        os.replace(tmp, out_path)
        result.processed += 1
    return result


def remove_images_and_labels(
    images_dir: str | Path,
    labels_dir: str | Path,
    stems: Sequence[str],
    *,
    delete_images: bool = True,
    delete_labels: bool = True,
) -> DatasetOpResult:
    """Explicitly delete selected image/label stems from disk."""
    img_by_stem = {p.stem: p for p in list_image_files(images_dir)}
    lbl_root = Path(labels_dir)
    result = DatasetOpResult()
    for stem in stems:
        removed_any = False
        if delete_images and stem in img_by_stem:
            img_by_stem[stem].unlink(missing_ok=True)
            removed_any = True
        if delete_labels:
            lbl_path = lbl_root / f"{stem}.txt"
            if lbl_path.is_file():
                lbl_path.unlink()
                removed_any = True
        if removed_any:
            result.processed += 1
        else:
            result.skipped += 1
            result.skipped_files.append(stem)
    return result


def find_duplicate_images(images_dir: str | Path) -> list[list[Path]]:
    """Group identical image files in a folder by SHA-256 content hash."""
    by_hash: dict[str, list[Path]] = defaultdict(list)
    for img_path in list_image_files(images_dir):
        h = hashlib.sha256(img_path.read_bytes()).hexdigest()
        by_hash[h].append(img_path)
    return [paths for paths in by_hash.values() if len(paths) > 1]


def yolo_to_coco_json(
    images_dir: str | Path,
    labels_dir: str | Path,
    schema: ClassSchema,
    output_json: str | Path,
) -> Path:
    """Export YOLO bbox/polygon dataset to COCO JSON format."""
    lbl_root = Path(labels_dir)
    categories = [
        {"id": c.class_id, "name": c.name, "supercategory": "object"}
        for c in schema.sorted_classes()
    ]
    images_out: list[dict[str, Any]] = []
    annotations_out: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(list_image_files(images_dir), start=1):
        img = read_image(img_path)
        meta = get_image_metadata(img, path=img_path)
        images_out.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": meta.width,
                "height": meta.height,
            }
        )
        lbl_path = lbl_root / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        for rec in load_yolo_labels(lbl_path, meta.width, meta.height):
            if isinstance(rec.shape, BBox):
                b = rec.shape.normalized()
                bbox = [round(b.x1, 2), round(b.y1, 2), round(b.width, 2), round(b.height, 2)]
                seg: list[list[float]] = []
                area = b.area
            elif isinstance(rec.shape, Polygon):
                b = rec.shape.bounding_box()
                bbox = [round(b.x1, 2), round(b.y1, 2), round(b.width, 2), round(b.height, 2)]
                flat = [round(coord, 2) for pt in rec.shape.points for coord in pt]
                seg = [flat]
                area = b.area
            else:
                continue
            annotations_out.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": rec.class_id,
                    "bbox": bbox,
                    "segmentation": seg,
                    "area": round(area, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"images": images_out, "annotations": annotations_out, "categories": categories},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def coco_json_to_yolo(
    coco_json: str | Path,
    output_labels_dir: str | Path,
) -> DatasetOpResult:
    """Convert a COCO JSON annotation file into normalized YOLO .txt labels."""
    payload = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    images_by_id = {int(im["id"]): im for im in payload.get("images", [])}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        grouped[int(ann["image_id"])].append(ann)

    out_dir = Path(output_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = DatasetOpResult()

    for img_id, im in images_by_id.items():
        w = int(im["width"])
        h = int(im["height"])
        stem = Path(str(im["file_name"])).stem
        records: list[AnnotationRecord] = []
        for ann in grouped.get(img_id, []):
            cid = int(ann["category_id"])
            seg = ann.get("segmentation")
            if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                coords = seg[0]
                pts = tuple(
                    (float(coords[i]), float(coords[i + 1])) for i in range(0, len(coords), 2)
                )
                records.append(
                    AnnotationRecord(
                        class_id=cid, shape=Polygon(pts), source=AnnotationSource.IMPORTED
                    )
                )
            elif "bbox" in ann and len(ann["bbox"]) == 4:
                x, y, bw, bh = (float(v) for v in ann["bbox"])
                records.append(
                    AnnotationRecord(
                        class_id=cid,
                        shape=BBox(x, y, x + bw, y + bh),
                        source=AnnotationSource.IMPORTED,
                    )
                )
        save_yolo_labels(out_dir / f"{stem}.txt", records, w, h, atomic=True)
        result.processed += 1
    return result
