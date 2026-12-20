"""Phase 6 tests: fixed ObjectTracker, class-aware matching, FailureLogger, InferenceLab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orangecv as ocv
import pytest
from orangecv.core.types import AnnotationRecord, BBox, ClassDefinition, ClassSchema, Detection
from orangecv.evaluation.failure_log import FailureLogger
from orangecv.evaluation.matching import match_predictions_to_gt
from orangecv.evaluation.runner import EvaluationConfig, evaluate_sequence
from orangecv.evaluation.temporal import ObjectTracker
from orangecv.media.sources import ImageFolderSource

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.modules.inference_lab.lab_widget import InferenceLabWidget


def test_class_aware_matching_and_duplicate_detection() -> None:
    preds = [
        Detection(box=BBox(10, 10, 50, 50), class_id=0, confidence=0.9),
        Detection(box=BBox(11, 11, 51, 51), class_id=0, confidence=0.7),  # duplicate
        Detection(box=BBox(100, 100, 140, 140), class_id=2, confidence=0.8),  # wrong class
    ]
    gts = [
        AnnotationRecord(class_id=0, shape=BBox(10, 10, 50, 50)),
        AnnotationRecord(class_id=1, shape=BBox(100, 100, 140, 140)),
    ]

    res_aware = match_predictions_to_gt(preds, gts, iou_thresh=0.5, class_aware=True)
    assert res_aware.tp_pairs == [(0, 0)]
    assert res_aware.dup_idxs == [1]
    assert res_aware.fp_idxs == [2]
    assert res_aware.fn_idxs == [1]

    res_agnostic = match_predictions_to_gt(preds, gts, iou_thresh=0.5, class_aware=False)
    assert len(res_agnostic.tp_pairs) == 2


def test_object_tracker_records_fn_flicker_and_consistency() -> None:
    tracker = ObjectTracker(missed_iou_thresh=0.3, max_gap_frames=3)
    tp_det = Detection(box=BBox(20, 20, 60, 60), class_id=1, confidence=0.9, track_id=42)
    gt_obj = AnnotationRecord(class_id=1, shape=BBox(21, 21, 61, 61))

    # Detected on frames 0, 1; missed on frame 2; detected on frame 3
    tracker.update(0, [tp_det], [])
    tracker.update(1, [tp_det], [])
    tracker.update(2, [], [gt_obj])
    tracker.update(3, [tp_det], [])

    metrics = tracker.compute_temporal_metrics()
    real = [m for m in metrics if m.track_id == "42"]
    assert len(real) == 1
    m = real[0]
    assert m.frames_visible == 4
    assert m.frames_detected == 3
    assert m.consistency == pytest.approx(0.75)
    assert m.flicker_count == 2  # True->False and False->True
    assert m.missed_frames == [2]
    assert m.max_persist_streak == 2


def test_failure_logger_deduplicates_snapshots(tmp_path: Path) -> None:
    logger = FailureLogger(tmp_path, save_frames=True)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    e1 = logger.log_frame_event("high_fp", 5, "f005", {"fp_count": 3}, annotated_frame=frame)
    e2 = logger.log_frame_event("fn_event", 5, "f005", {"fn_count": 1}, annotated_frame=frame)
    assert e1.snapshot_path == e2.snapshot_path
    assert len(list((tmp_path / "failure_frames").glob("*.jpg"))) == 1


def test_evaluate_sequence_and_lab_ui(qtbot, tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    gt_dir = tmp_path / "labels"
    out_dir = tmp_path / "eval_out"
    img_dir.mkdir()
    gt_dir.mkdir()

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(3):
        ocv.write_image(img_dir / f"f_{i:02d}.png", img)
        (gt_dir / f"f_{i:02d}.txt").write_text(
            "0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8"
        )

    schema = ClassSchema(name="test", classes={0: ClassDefinition(0, "obj", "#FF6B35")})
    call_idx = [0]

    def _fake_pred(_frame: np.ndarray) -> list[Detection]:
        i = call_idx[0]
        call_idx[0] += 1
        if i == 1:
            return []  # miss on frame 1
        return [Detection(box=BBox(30, 30, 70, 70), class_id=0, confidence=0.9, track_id=1)]

    src = ImageFolderSource(img_dir)
    report = evaluate_sequence(
        src,
        _fake_pred,
        gt_dir=gt_dir,
        schema=schema,
        config=EvaluationConfig(output_dir=str(out_dir), save_failure_frames=True),
    )
    src.close()
    assert report.overall["tp"] == 2
    assert report.overall["fn"] == 1
    assert (out_dir / "metrics_overall.json").is_file()
    assert (out_dir / "temporal_metrics.csv").is_file()

    # UI integration + double-click failure browser signal
    lab = InferenceLabWidget(CapabilityRegistry(), JobManager())
    qtbot.addWidget(lab)
    lab.media_edit.setText(str(img_dir))
    lab.gt_edit.setText(str(gt_dir))

    call_idx[0] = 0
    lab.run_evaluation(custom_predict_fn=_fake_pred)
    qtbot.waitUntil(lambda: lab.failure_table.rowCount() >= 1, timeout=3000)

    jumped: list[tuple[str, int]] = []
    lab.open_frame_requested.connect(lambda p, idx: jumped.append((p, idx)))
    lab.failure_table.itemDoubleClicked.emit(lab.failure_table.item(0, 0))
    assert jumped == [(str(img_dir), 1)]
