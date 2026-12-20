"""Phase 8 tests for Dataset Manager completeness (OrangeCV backend + UI)."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
from orangecv.core.types import ClassDefinition, ClassSchema, TaxonomyMap
from orangecv.datasets import (
    coco_json_to_yolo,
    copy_images_and_labels,
    create_dataset_structure,
    filter_dataset,
    find_duplicate_images,
    merge_datasets,
    move_images_and_labels,
    remap_dataset_classes,
    remove_images_and_labels,
    reorganize_dataset_split,
    validate_dataset,
    yolo_to_coco_json,
)

from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.modules.dataset_manager.dataset_widget import DatasetManagerWidget


def _make_sample_image(path: Path, val: int = 128, w: int = 64, h: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), val, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _make_label(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_create_dataset_structure_and_validation(tmp_path: Path) -> None:
    schema = ClassSchema(
        name="demo",
        classes={
            0: ClassDefinition(0, "person"),
            1: ClassDefinition(1, "car"),
        },
    )
    ds_root = tmp_path / "ds"
    yaml_path = create_dataset_structure(ds_root, schema, val_dir_name="valid", include_test=True)
    assert yaml_path.is_file()
    assert (ds_root / "train" / "images").is_dir()
    assert (ds_root / "valid" / "labels").is_dir()
    assert (ds_root / "test" / "images").is_dir()

    _make_sample_image(ds_root / "train" / "images" / "a.png", val=100)
    _make_label(ds_root / "train" / "labels" / "a.txt", ["0 0.5 0.5 0.4 0.4"])
    _make_sample_image(ds_root / "train" / "images" / "b.png", val=150)
    _make_label(ds_root / "train" / "labels" / "b.txt", ["9 0.5 0.5 0.2 0.2"])
    # Corrupt image
    (ds_root / "train" / "images" / "bad.png").write_bytes(b"not_an_image")

    report = validate_dataset(
        ds_root / "train" / "images",
        ds_root / "train" / "labels",
        schema=schema,
        check_image_integrity=True,
    )
    assert report.total_images == 3
    assert report.annotated_images == 2
    assert report.annotation_count == 2
    assert "b.txt" in report.invalid_class_indices[0]
    assert "bad.png" in report.corrupted_images
    assert report.format_distribution.get(".png") == 3
    assert report.is_healthy is False


def test_copy_move_overwrite_and_cancel(tmp_path: Path) -> None:
    src_img = tmp_path / "src_img"
    src_lbl = tmp_path / "src_lbl"
    dst_img = tmp_path / "dst_img"
    dst_lbl = tmp_path / "dst_lbl"
    for i in range(4):
        _make_sample_image(src_img / f"im_{i}.png", val=50 + i)
        _make_label(src_lbl / f"im_{i}.txt", ["0 0.5 0.5 0.2 0.2"])

    res_copy = copy_images_and_labels(src_img, src_lbl, dst_img, dst_lbl)
    assert res_copy.processed == 4
    # Re-copy with overwrite=False skips all
    res_skip = copy_images_and_labels(src_img, src_lbl, dst_img, dst_lbl, overwrite=False)
    assert res_skip.processed == 0
    assert res_skip.skipped == 4

    # Cancellation stops immediately
    cancel = threading.Event()
    cancel.set()
    res_cancel = copy_images_and_labels(
        src_img, src_lbl, tmp_path / "dst2_img", tmp_path / "dst2_lbl", cancel_event=cancel
    )
    assert res_cancel.cancelled is True
    assert res_cancel.processed == 0

    # Move removes from source
    res_move = move_images_and_labels(src_img, src_lbl, tmp_path / "mv_img", tmp_path / "mv_lbl")
    assert res_move.processed == 4
    assert list(src_img.glob("*.png")) == []


def test_stratified_and_group_split_and_merge(tmp_path: Path) -> None:
    ds1 = tmp_path / "ds1"
    for seq in ("seqA", "seqB", "seqC", "seqD"):
        for f in (1, 2):
            stem = f"{seq}_frame_{f}"
            _make_sample_image(ds1 / "images" / f"{stem}.png", val=40 + f)
            cid = 0 if seq in ("seqA", "seqB") else 1
            _make_label(ds1 / "labels" / f"{stem}.txt", [f"{cid} 0.5 0.5 0.3 0.3"])

    out_split = tmp_path / "split_out"
    res = reorganize_dataset_split(
        ds1,
        out_split,
        train_ratio=0.5,
        test_ratio=0.0,
        val_dir_name="val",
        seed=7,
        stratified=True,
        group_separator="_frame_",
    )
    assert res.counts_by_split["train"] == 4
    assert res.counts_by_split["val"] == 4
    # Group integrity: both frames of each sequence land in the same split
    train_stems = {p.stem.split("_frame_")[0] for p in (out_split / "train" / "images").iterdir()}
    val_stems = {p.stem.split("_frame_")[0] for p in (out_split / "val" / "images").iterdir()}
    assert train_stems.isdisjoint(val_stems)

    # Merge two datasets with colliding stem
    ds2 = tmp_path / "ds2"
    _make_sample_image(ds2 / "images" / "seqA_frame_1.png", val=200)
    _make_label(ds2 / "labels" / "seqA_frame_1.txt", ["1 0.5 0.5 0.2 0.2"])
    merged = tmp_path / "merged"
    mres = merge_datasets([ds1, ds2], merged, prefix_on_collision=True)
    assert mres.processed == 9
    assert len(list(merged.rglob("*.png"))) == 9


def test_filter_remap_delete_duplicates_and_coco_roundtrip(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _make_sample_image(img_dir / "a.png", val=77)
    _make_sample_image(img_dir / "a_dup.png", val=77)  # identical pixel bytes -> identical PNG
    _make_sample_image(img_dir / "b.png", val=99)
    _make_label(lbl_dir / "a.txt", ["0 0.5 0.5 0.4 0.4", "1 0.2 0.2 0.1 0.1"])
    _make_label(lbl_dir / "b.txt", ["2 0.5 0.5 0.3 0.3"])

    dups = find_duplicate_images(img_dir)
    assert len(dups) == 1
    assert {p.name for p in dups[0]} == {"a.png", "a_dup.png"}

    # Filter keeping only class 0
    f_img = tmp_path / "f_img"
    f_lbl = tmp_path / "f_lbl"
    fres = filter_dataset(img_dir, lbl_dir, f_img, f_lbl, keep_classes={0}, drop_unannotated=True)
    assert fres.processed == 1
    assert (f_img / "a.png").is_file()
    assert not (f_img / "b.png").is_file()

    # Remap class 0 -> 5 and remove class 1
    rm_lbl = tmp_path / "rm_lbl"
    rres = remap_dataset_classes(
        lbl_dir,
        rm_lbl,
        taxonomy_map=TaxonomyMap(name="t", id_map={0: 5}, drop_unmapped=False),
        remove_classes={1},
    )
    assert rres.processed == 2
    assert (rm_lbl / "a.txt").read_text(encoding="utf-8").strip().startswith("5 ")

    # YOLO -> COCO -> YOLO roundtrip
    schema = ClassSchema(
        name="demo",
        classes={0: ClassDefinition(0, "person"), 2: ClassDefinition(2, "bike")},
    )
    coco_path = tmp_path / "out.json"
    yolo_to_coco_json(img_dir, lbl_dir, schema, coco_path)
    assert coco_path.is_file()
    c2y_lbl = tmp_path / "c2y_lbl"
    cres = coco_json_to_yolo(coco_path, c2y_lbl)
    assert cres.processed == 3

    # Remove stems
    dres = remove_images_and_labels(img_dir, lbl_dir, ["a_dup"])
    assert dres.processed == 1
    assert not (img_dir / "a_dup.png").is_file()


def test_dataset_manager_widget_browse_and_split(qtbot, tmp_path: Path) -> None:
    ds_root = tmp_path / "ui_ds"
    schema = ClassSchema(name="ui", classes={0: ClassDefinition(0, "box")})
    create_dataset_structure(ds_root, schema)
    for i in range(4):
        _make_sample_image(ds_root / "train" / "images" / f"img_{i}.png", val=120 + i)
        _make_label(ds_root / "train" / "labels" / f"img_{i}.txt", ["0 0.5 0.5 0.5 0.5"])

    w = DatasetManagerWidget(JobManager())
    qtbot.addWidget(w)
    w.load_dataset_root(ds_root)
    assert w.browse_list.count() == 4
    w.browse_list.setCurrentRow(0)
    assert "img_0.png" in w.preview_info.text()

    out_split = tmp_path / "ui_split"
    w.split_out_edit.setText(str(out_split))
    w.stratified_check.setChecked(True)
    res = w.run_split()
    assert res is not None
    assert sum(res.counts_by_split.values()) == 4
