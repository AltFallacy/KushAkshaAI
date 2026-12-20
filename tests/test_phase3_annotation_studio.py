"""Phase 3 tests: manual Annotation Studio (bbox, polygon, undo/redo, classes, save policy)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import orangecv as ocv
import pytest
from orangecv.core.types import BBox, ClassDefinition, ClassSchema, Polygon, SavePolicy
from PySide6.QtCore import Qt

from kushaksha_ide.modules.annotation.canvas_view import AnnotationTool
from kushaksha_ide.modules.annotation.studio_widget import AnnotationStudioWidget


def _make_sample_dataset(tmp_path: Path) -> tuple[Path, Path]:
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[40:120, 50:180] = (0, 180, 255)
    ocv.write_image(img_dir / "frame_001.png", img)
    ocv.write_image(img_dir / "frame_002.png", img)

    # Pre-existing YOLO bbox + polygon on frame_001
    (lbl_dir / "frame_001.txt").write_text(
        "2 0.500000 0.500000 0.200000 0.300000\n"
        "5 0.100000 0.100000 0.300000 0.100000 0.200000 0.400000\n",
        encoding="utf-8",
    )
    (tmp_path / "data.yaml").write_text(
        "names:\n  2: rover\n  5: crater\n",
        encoding="utf-8",
    )
    return img_dir, lbl_dir


def test_studio_loads_mixed_det_seg_and_auto_imports_yaml(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_sample_dataset(tmp_path)
    studio = AnnotationStudioWidget(save_policy=SavePolicy(autosave_enabled=False))
    qtbot.addWidget(studio)

    studio.open_image_folder(img_dir, label_dir=lbl_dir)
    assert studio.class_manager.schema.to_yolo_names() == {2: "rover", 5: "crater"}
    assert studio.ann_list.count() == 2
    assert not studio.has_unsaved_changes()
    assert studio.scene.image_width == 300
    assert studio.scene.image_height == 200
    studio.close_media()


def test_bbox_polygon_undo_redo_relabel_clear_and_explicit_save(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_sample_dataset(tmp_path)
    schema = ClassSchema(
        name="custom",
        classes={
            10: ClassDefinition(10, "bolt", "#FF6B35"),
            20: ClassDefinition(20, "nut", "#2EC4B6"),
        },
    )
    studio = AnnotationStudioWidget(
        save_policy=SavePolicy(autosave_enabled=False, confirm_discard=True),
        schema=schema,
    )
    qtbot.addWidget(studio)
    studio.open_image_folder(img_dir, label_dir=lbl_dir)
    studio.goto_visible_index(1)  # frame_002 (empty)
    assert studio.ann_list.count() == 0

    # Add bbox via canvas signal -> dirty flag set, file NOT written yet
    studio.class_manager.select_class_id(10)
    studio.canvas_view.bbox_created.emit(BBox(20, 30, 120, 130))
    assert studio.ann_list.count() == 1
    assert studio.has_unsaved_changes()
    out_lbl = lbl_dir / "frame_002.txt"
    assert not out_lbl.exists()

    # Add polygon
    studio.class_manager.select_class_id(20)
    studio.canvas_view.polygon_created.emit(Polygon(((10, 10), (80, 10), (45, 70))))
    assert studio.ann_list.count() == 2

    # Relabel selected bbox from class 10 -> 20
    studio.set_tool(AnnotationTool.SELECT)
    rec0 = studio.store.get_frame("frame_002").records[0]  # type: ignore[union-attr]
    studio.scene.select_record(rec0.record_id)
    studio._relabel_selected(20)
    assert studio.store.get_frame("frame_002").records[0].class_id == 20  # type: ignore[union-attr]

    # Undo relabel -> back to 10
    studio.undo_stack.undo()
    assert studio.store.get_frame("frame_002").records[0].class_id == 10  # type: ignore[union-attr]

    # Redo relabel -> 20
    studio.undo_stack.redo()
    assert studio.store.get_frame("frame_002").records[0].class_id == 20  # type: ignore[union-attr]

    # Clear frame & undo restores both annotations
    studio.clear_current_frame()
    assert studio.ann_list.count() == 0
    studio.undo_stack.undo()
    assert studio.ann_list.count() == 2

    # Explicit save writes YOLO det + seg cleanly and clears dirty flag
    saved_path = studio.save_current_frame()
    assert saved_path == out_lbl
    assert out_lbl.is_file()
    assert not studio.has_unsaved_changes()

    reloaded = ocv.annotation.load_yolo_labels(out_lbl, 300, 200)
    assert len(reloaded) == 2
    assert isinstance(reloaded[0].shape, BBox)
    assert isinstance(reloaded[1].shape, Polygon)
    studio.close_media()


def test_save_all_and_autosave_option(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_sample_dataset(tmp_path)
    schema = ClassSchema(name="s", classes={1: ClassDefinition(1, "obj", "#FF6B35")})
    studio = AnnotationStudioWidget(
        save_policy=SavePolicy(autosave_enabled=False),
        schema=schema,
    )
    qtbot.addWidget(studio)
    studio.open_image_folder(img_dir, label_dir=lbl_dir)
    studio.canvas_view.bbox_created.emit(BBox(5, 5, 40, 40))
    studio.goto_visible_index(1)
    studio.canvas_view.bbox_created.emit(BBox(10, 10, 60, 60))
    assert len(studio.store.dirty_frame_ids()) == 2

    saved = studio.save_all_dirty()
    assert len(saved) == 2
    assert not studio.has_unsaved_changes()

    # Optional autosave persists immediately when user enables it
    studio.set_save_policy(SavePolicy(autosave_enabled=True))
    studio.canvas_view.bbox_created.emit(BBox(100, 50, 160, 110))
    assert not studio.has_unsaved_changes()
    assert len(ocv.annotation.load_yolo_labels(lbl_dir / "frame_002.txt", 300, 200)) == 2
    studio.close_media()


def test_zoom_and_coordinate_mapping_preserve_image_coords(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_sample_dataset(tmp_path)
    studio = AnnotationStudioWidget()
    qtbot.addWidget(studio)
    studio.resize(800, 600)
    studio.open_image_folder(img_dir, label_dir=lbl_dir)
    studio.canvas_view.fit_to_view()
    studio.canvas_view.zoom_by(2.0)

    # Round-trip any image coordinate through viewport preserves accuracy
    scene_rect = studio.scene.sceneRect()
    assert scene_rect.width() == pytest.approx(300.0)
    assert scene_rect.height() == pytest.approx(200.0)
    vp = studio.canvas_view.mapFromScene(150.0, 100.0)
    back = studio.canvas_view.mapToScene(vp)
    assert back.x() == pytest.approx(150.0, abs=1.5)
    assert back.y() == pytest.approx(100.0, abs=1.5)
    assert studio.canvas_view.viewport().cursor().shape() == Qt.CursorShape.CrossCursor
    studio.close_media()


def test_class_filter_and_class_cycle(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_sample_dataset(tmp_path)
    studio = AnnotationStudioWidget()
    qtbot.addWidget(studio)
    studio.open_image_folder(img_dir, label_dir=lbl_dir)

    assert len(studio._visible_indices) == 2
    # Filter to class 5 (only present in frame_001)
    studio._on_filter_class_changed(5)
    assert len(studio._visible_indices) == 1
    assert studio._current_frame_id == "frame_001"

    studio.class_manager.select_class_id(2)
    studio.class_manager.cycle_next_class()
    assert studio.class_manager.active_class_id() == 5
    studio.close_media()


def test_annotation_studio_imports_zero_dl_frameworks() -> None:
    forbidden = ("torch", "ultralytics", "easyocr", "tensorrt", "pynvml", "pygame", "PyQt5")
    code = (
        "import os, sys; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "from kushaksha_ide.app import create_app; "
        "from kushaksha_ide.modules.annotation.studio_widget import AnnotationStudioWidget; "
        "app = create_app([]); "
        "w = AnnotationStudioWidget(); "
        f"bad = [m for m in {forbidden!r} "
        "if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "w.close_media(); "
        "assert not bad, f'Forbidden DL/GUI imports in Annotation Studio: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
