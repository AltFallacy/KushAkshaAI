"""Comprehensive synthetic unit tests for standalone OrangeCV (Phase 2)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orangecv as ocv
import pytest
from orangecv.core.config import ClassFilterRule, FilterConfig
from orangecv.core.types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    ClassDefinition,
    ClassSchema,
    Polygon,
    TaxonomyMap,
)


def _synthetic_scene(w: int = 160, h: int = 120) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[20:80, 30:110] = (0, 200, 255)  # yellow-ish rectangle (BGR)
    img[50:90, 90:140] = (255, 100, 0)  # blue rectangle (BGR)
    return img


# ---------------------------------------------------------------------------
# Image I/O, Validation & Color
# ---------------------------------------------------------------------------


def test_image_io_roundtrip_and_validation(tmp_path: Path) -> None:
    img = _synthetic_scene()
    out = tmp_path / "nested" / "sample.png"
    ocv.write_image(out, img)
    loaded = ocv.read_image(out)
    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)

    meta = ocv.get_image_metadata(loaded, path=out)
    assert meta.width == 160
    assert meta.height == 120
    assert meta.channels == 3
    assert meta.file_size_bytes is not None and meta.file_size_bytes > 0

    with pytest.raises(FileNotFoundError):
        ocv.read_image(tmp_path / "missing.png")
    with pytest.raises(ValueError):
        ocv.read_image(out, mode="invalid")
    with pytest.raises(ValueError):
        ocv.validate_image(np.empty((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError):
        ocv.validate_image(np.zeros((10, 10), dtype=np.uint8), allow_grayscale=False)


def test_color_conversions_and_tone_ops() -> None:
    img = _synthetic_scene()
    rgb = ocv.bgr_to_rgb(img)
    assert np.array_equal(ocv.rgb_to_bgr(rgb), img)
    hsv = ocv.bgr_to_hsv(img)
    assert hsv.shape == img.shape
    gray = ocv.bgr_to_gray(img)
    assert gray.ndim == 2
    lab = ocv.bgr_to_lab(img)
    assert lab.shape == img.shape

    bright = ocv.adjust_brightness_contrast(img, alpha=1.2, beta=10)
    assert bright.shape == img.shape
    gamma = ocv.apply_gamma(img, 1.5)
    assert gamma.shape == img.shape
    with pytest.raises(ValueError):
        ocv.apply_gamma(img, 0.0)
    with pytest.raises(ValueError):
        ocv.convert_color(img, "bgr", "cmyk")


# ---------------------------------------------------------------------------
# Image Processing & Drawing
# ---------------------------------------------------------------------------


def test_image_processing_operators() -> None:
    img = _synthetic_scene()
    assert ocv.resize(img, 80, 60).shape == (60, 80, 3)

    lb, scale, (px, py) = ocv.letterbox(img, 100, 100)
    assert lb.shape == (100, 100, 3)
    assert scale == pytest.approx(100 / 160)
    assert px == 0 and py > 0

    cropped = ocv.crop(img, 10, 10, 50, 40)
    assert cropped.shape == (30, 40, 3)
    assert ocv.rotate(img, 90, keep_bounds=True).shape == (160, 120, 3)
    assert ocv.flip(img, "horizontal").shape == img.shape
    assert ocv.blur(img, 3).shape == img.shape
    assert ocv.gaussian_blur(img, 5).shape == img.shape
    assert ocv.median_blur(img, 3).shape == img.shape
    assert ocv.bilateral_filter(img).shape == img.shape
    assert ocv.threshold(img, 100).ndim == 2
    assert ocv.adaptive_threshold(img, 11).ndim == 2
    assert ocv.morphology(img, "open", 3).shape == img.shape
    assert ocv.canny_edges(img).ndim == 2
    assert ocv.sobel_edges(img).ndim == 2

    with pytest.raises(ValueError):
        ocv.gaussian_blur(img, 4)
    with pytest.raises(ValueError):
        ocv.morphology(img, "bogus")


def test_drawing_primitives_and_top_edge_label_clamp() -> None:
    img = np.zeros((100, 140, 3), dtype=np.uint8)
    out = ocv.draw_bbox(img, BBox(5, 2, 60, 50), label="edge", color=(0, 165, 255))
    assert not np.array_equal(out, img)
    assert np.array_equal(img, np.zeros((100, 140, 3), dtype=np.uint8))  # non-mutating
    out = ocv.draw_circle(out, (80, 40), 10)
    out = ocv.draw_line(out, (0, 0), (139, 99))
    out = ocv.draw_polygon(out, [(10, 60), (50, 60), (30, 95)], fill_alpha=0.3)
    out = ocv.draw_keypoints(out, [(20.0, 20.0), (40.0, 30.0)])
    mask = np.zeros((100, 140), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    out = ocv.draw_mask_overlay(out, mask, alpha=0.5)
    assert out.shape == img.shape


# ---------------------------------------------------------------------------
# Geometry, Features & Stereo
# ---------------------------------------------------------------------------


def test_geometry_iou_masks_and_camera_models() -> None:
    assert ocv.compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert ocv.compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert ocv.compute_iou(BBox(0, 0, 10, 10), BBox(5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)
    assert ocv.compute_iou((0, 0, 0, 0), (0, 0, 0, 0)) == pytest.approx(0.0)

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 30:80] = 1
    assert ocv.mask_to_bbox(mask) == BBox(30.0, 20.0, 80.0, 60.0)
    polys = ocv.mask_to_polygons(mask)
    assert len(polys) == 1
    assert ocv.polygon_area(polys[0]) > 1500.0
    simp = ocv.polygon_simplify(polys[0], epsilon_ratio=0.01)
    assert len(simp.points) >= 3

    pts = np.array([[10.0, 20.0], [30.0, 40.0]])
    shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]])
    moved = ocv.transform_points(pts, shift)
    assert np.allclose(moved, np.array([[15.0, 17.0], [35.0, 37.0]]))

    cam = ocv.CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    assert cam.matrix().shape == (3, 3)
    ext = ocv.CameraExtrinsics(rotation=np.eye(3), translation=np.array([0.12, 0.0, 0.0]))
    assert ext.homogeneous().shape == (4, 4)


def test_feature_extraction_and_matching() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, size=(200, 200), dtype=np.uint8)
    kps1, desc1 = ocv.features.compute_descriptors(base, method="orb", max_features=100)
    kps2, desc2 = ocv.features.compute_descriptors(base, method="orb", max_features=100)
    assert len(kps1) > 0 and desc1 is not None and desc2 is not None
    matches = ocv.features.match_features(desc1, desc2, method="orb", ratio_test=0.75)
    assert len(matches) > 0
    assert ocv.features.detect_keypoints(base, method="fast", max_features=20) is not None

    binary = np.zeros((100, 100), dtype=np.uint8)
    binary[10:40, 10:40] = 255
    assert len(ocv.features.find_contours(binary, min_area=50.0)) == 1


def test_stereo_calibration_rectify_disparity_depth_and_cloud() -> None:
    left_cam = ocv.CameraIntrinsics(fx=400.0, fy=400.0, cx=80.0, cy=60.0)
    right_cam = ocv.CameraIntrinsics(fx=400.0, fy=400.0, cx=80.0, cy=60.0)
    ext = ocv.CameraExtrinsics(rotation=np.eye(3), translation=np.array([-0.1, 0.0, 0.0]))
    calib = ocv.stereo.StereoCalibration(
        left=left_cam, right=right_cam, extrinsics=ext, image_size=(160, 120)
    )
    assert calib.baseline_m == pytest.approx(0.1)

    rectifier = ocv.stereo.StereoRectifier(calib)
    left_img = _synthetic_scene()
    right_img = np.roll(left_img, shift=-4, axis=1)
    lr, rr = rectifier.rectify(left_img, right_img)
    assert lr.shape == left_img.shape and rr.shape == right_img.shape

    disp = ocv.stereo.compute_disparity_sgbm(lr, rr, num_disparities=32, block_size=5)
    assert disp.shape == (120, 160)
    assert disp.dtype == np.float32

    synth_disp = np.full((120, 160), 10.0, dtype=np.float32)
    depth = ocv.stereo.disparity_to_depth(synth_disp, focal_length_px=400.0, baseline_m=0.1)
    assert float(depth[0, 0]) == pytest.approx(4.0)

    xyz, rgb = ocv.stereo.reproject_to_point_cloud(synth_disp, rectifier.q, color_image=left_img)
    assert xyz.shape == (120 * 160, 3)
    assert rgb is not None and rgb.shape == (120 * 160, 3)


# ---------------------------------------------------------------------------
# Media, Annotation Codec, Merge & Session Store
# ---------------------------------------------------------------------------


def test_media_timecode_and_image_folder_source(tmp_path: Path) -> None:
    assert ocv.media.format_timestamp(125_000) == "02:05"
    assert ocv.media.parse_time_to_seconds("01:02:03") == pytest.approx(3723.0)
    assert ocv.media.parse_time_to_seconds("02:30") == pytest.approx(150.0)
    assert ocv.media.parse_time_to_seconds("bad") is None

    img = _synthetic_scene()
    ocv.write_image(tmp_path / "cam.01.frame_001.png", img)
    ocv.write_image(tmp_path / "cam.01.frame_002.jpg", img)
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    assert ocv.media.is_frame_folder(tmp_path)
    src = ocv.media.ImageFolderSource(tmp_path, cache_size=1)
    assert len(src) == 2
    assert src.get_meta(0).frame_id == "cam.01.frame_001"
    assert src.get_frame(0).shape == img.shape
    src.close()


def test_yolo_codec_det_seg_float_ids_and_session(tmp_path: Path) -> None:
    label_path = tmp_path / "cam.01.frame_001.txt"
    records = [
        AnnotationRecord(class_id=3, shape=BBox(20, 10, 100, 90), source=AnnotationSource.MANUAL),
        AnnotationRecord(
            class_id=7,
            shape=Polygon(((10, 10), (50, 10), (30, 60))),
            source=AnnotationSource.SEGMENTATION,
        ),
    ]
    ocv.annotation.save_yolo_labels(label_path, records, 200, 100, atomic=True)
    # Also test float class ID tolerance
    label_path.write_text(
        label_path.read_text(encoding="utf-8").replace("3 ", "3.0 ", 1), encoding="utf-8"
    )
    loaded = ocv.annotation.load_yolo_labels(label_path, 200, 100)
    assert len(loaded) == 2
    assert loaded[0].class_id == 3 and isinstance(loaded[0].shape, BBox)
    assert loaded[1].class_id == 7 and isinstance(loaded[1].shape, Polygon)

    # Remap on load
    tmap = TaxonomyMap(name="remap", id_map={3: 10}, drop_unmapped=True)
    remapped = ocv.annotation.load_yolo_labels(label_path, 200, 100, taxonomy_map=tmap)
    assert len(remapped) == 1 and remapped[0].class_id == 10

    # Merge deduplication
    dup = AnnotationRecord(class_id=3, shape=BBox(22, 12, 98, 88))
    distinct = AnnotationRecord(class_id=3, shape=BBox(140, 10, 190, 60))
    merged = ocv.annotation.merge_annotations([records[0]], [dup, distinct], iou_threshold=0.5)
    assert len(merged) == 2

    # Session store explicit dirty tracking
    store = ocv.annotation.AnnotationStore()
    assert store.save_policy.autosave_enabled is False
    store.set_frame("f1", 200, 100, records)
    assert not store.has_unsaved_changes()
    store.add_record("f1", distinct)
    assert store.dirty_frame_ids() == ["f1"]
    assert store.filter_frame_ids_by_class(7) == ["f1"]
    store.save_all_dirty(tmp_path / "out_labels")
    assert not store.has_unsaved_changes()


# ---------------------------------------------------------------------------
# Detection Filters, Postprocess, Traffic Light & Async OCR
# ---------------------------------------------------------------------------


def test_detection_filters_postprocess_tl_and_ocr() -> None:
    cfg = FilterConfig(
        default_min_conf=0.4,
        class_rules={
            0: ClassFilterRule(
                min_conf=0.25, min_height_px=30, min_aspect_ratio=0.2, max_aspect_ratio=1.2
            ),
            7: ClassFilterRule(min_conf=0.20, min_size_px=18),
        },
    )
    assert ocv.detection.is_valid_detection(0, 0.30, 20, 50, filter_config=cfg)
    assert not ocv.detection.is_valid_detection(0, 0.30, 20, 20, filter_config=cfg)  # too short
    assert not ocv.detection.is_valid_detection(7, 0.30, 10, 10, filter_config=cfg)  # too small

    fake_boxes = SimpleNamespace(
        xyxy=np.array([[10, 10, 30, 60], [0, 0, 10, 10]], dtype=np.float32),
        conf=np.array([0.85, 0.90], dtype=np.float32),
        cls=np.array([0, 7], dtype=np.float32),
        is_track=True,
        id=np.array([5, 6], dtype=np.float32),
    )
    dets = ocv.detection.process_detections(
        [SimpleNamespace(boxes=fake_boxes)], {0: "person", 7: "sign"}, filter_config=cfg
    )
    assert len(dets) == 1
    assert isinstance(dets[0].confidence, float)
    assert json.loads(json.dumps({"conf": dets[0].confidence}))["conf"] == pytest.approx(0.85)
    assert dets[0].track_id == 5

    # Traffic light HSV check (pure green ROI)
    red_bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    red_bgr[:, :] = (0, 0, 255)
    assert (
        ocv.detection.detect_traffic_light_color(ocv.bgr_to_hsv(red_bgr), (0, 0, 40, 40)) == "RED"
    )
    green_bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    green_bgr[:, :] = (0, 255, 0)
    assert (
        ocv.detection.detect_traffic_light_color(ocv.bgr_to_hsv(green_bgr), (0, 0, 40, 40))
        == "GREEN"
    )

    # Async OCR with injected fake reader (zero easyocr import)
    class _FakeReader:
        def readtext(self, _roi):
            return [([], "STOP", 0.99)]

    ocr = ocv.detection.AsyncOCRProcessor(_FakeReader())
    assert ocr.submit(11, red_bgr, (0, 0, 40, 40))
    deadline = time.time() + 2.0
    while ocr.is_pending(11) and time.time() < deadline:
        time.sleep(0.01)
    assert ocr.get_cached(11) == "STOP"
    ocr.shutdown()


# ---------------------------------------------------------------------------
# Dataset Ops, Validator & data.yaml
# ---------------------------------------------------------------------------


def test_dataset_ops_multidot_split_and_validator(tmp_path: Path) -> None:
    src_img = tmp_path / "src" / "images"
    src_lbl = tmp_path / "src" / "labels"
    src_img.mkdir(parents=True)
    src_lbl.mkdir(parents=True)
    img = _synthetic_scene(64, 64)

    for i in range(6):
        stem = f"cam.01.frame_{i:02d}"
        ocv.write_image(src_img / f"{stem}.png", img)
        cid = 1 if i % 2 == 0 else 2
        (src_lbl / f"{stem}.txt").write_text(f"{cid} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Copy preserves multi-dot stems
    dst_copy = tmp_path / "copied"
    res = ocv.datasets.copy_images_and_labels(
        src_img, src_lbl, dst_copy / "images", dst_copy / "labels"
    )
    assert res.processed == 6 and res.skipped == 0

    # Conditional sample with deterministic seed
    dst_sample = tmp_path / "sample"
    sres = ocv.datasets.conditional_sample_copy(
        src_img, src_lbl, dst_sample / "images", dst_sample / "labels", 2, 1, seed=42
    )
    assert sres.processed == 2

    # Move subset
    dst_move = tmp_path / "moved"
    mres = ocv.datasets.move_images_and_labels(
        dst_copy / "images", dst_copy / "labels", dst_move / "images", dst_move / "labels", 2
    )
    assert mres.processed == 2

    # Split into train/val/test
    split_src = tmp_path / "split_src" / "train"
    ocv.datasets.copy_images_and_labels(
        src_img, src_lbl, split_src / "images", split_src / "labels"
    )
    split_out = tmp_path / "split_out"
    split_res = ocv.datasets.reorganize_dataset_split(
        tmp_path / "split_src",
        split_out,
        train_ratio=0.5,
        test_ratio=0.25,
        val_dir_name="val",
        seed=123,
    )
    assert split_res.processed == 6
    assert set(split_res.counts_by_split) == {"train", "val", "test"}

    # Health validator detects healthy & unhealthy datasets
    healthy = ocv.datasets.validate_dataset(src_img, src_lbl)
    assert healthy.is_healthy
    assert healthy.class_counts == {1: 3, 2: 3}

    (src_lbl / "orphan.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")
    unhealthy = ocv.datasets.validate_dataset(src_img, src_lbl)
    assert not unhealthy.is_healthy
    assert "orphan" in unhealthy.orphan_labels
    assert any("out of [0,1] bounds" in m for m in unhealthy.malformed_lines)

    # data.yaml round-trip
    schema = ClassSchema(
        name="custom",
        classes={
            1: ClassDefinition(1, "bolt", "#FF6B35"),
            2: ClassDefinition(2, "nut", "#2EC4B6"),
        },
    )
    yaml_path = tmp_path / "data.yaml"
    ocv.datasets.save_data_yaml(yaml_path, schema=schema, test_path="test/images")
    reloaded_schema = ocv.annotation.load_class_schema_from_yaml(yaml_path)
    assert reloaded_schema.to_yolo_names() == {1: "bolt", 2: "nut"}
