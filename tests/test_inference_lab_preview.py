# SPDX-License-Identifier: Apache-2.0

"""Tests for Inference Lab external-venv CLI helpers and Video/Image Preview tab."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from orangecv.evaluation.cli import deserialize_report, serialize_report
from orangecv.evaluation.failure_log import FailureEvent
from orangecv.evaluation.runner import EvaluationReport
from orangecv.evaluation.temporal import TemporalObjectMetrics
from orangecv.media.sources import SingleImageSource, VideoSource, open_media_source
from orangecv.media.writer import VideoWriterContext

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.modules.inference_lab.lab_widget import InferenceLabWidget


def test_open_media_source_handles_single_image_and_folder(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.full((64, 96, 3), 120, dtype=np.uint8))

    src = open_media_source(img_path)
    assert isinstance(src, SingleImageSource)
    assert len(src) == 1
    meta = src.get_meta(0)
    assert meta.width == 96 and meta.height == 64
    src.close()

    # Folder containing images
    folder_src = open_media_source(tmp_path)
    assert len(folder_src) == 1
    folder_src.close()


def test_report_json_roundtrip() -> None:
    rep = EvaluationReport(
        overall={"total_frames_evaluated": 2, "tp": 3, "fp": 1, "fn": 0, "f1": 0.857},
        per_class={
            "person": {"tp": 3, "fp": 1, "fn": 0, "precision": 0.75, "recall": 1.0, "f1": 0.857}
        },
        per_size={},
        temporal=[
            TemporalObjectMetrics(
                track_id="t1",
                class_id=0,
                frames_visible=2,
                frames_detected=2,
                consistency=1.0,
                flicker_count=0,
                center_jitter_var=1.5,
                max_persist_streak=2,
            )
        ],
        failure_events=[
            FailureEvent(event_type="high_fp", frame_idx=1, frame_id="f1", details={"fp": 1})
        ],
    )
    payload = serialize_report(rep, preview_path="/tmp/annotated.mp4", preview_fps=25.0)
    rebuilt, preview_path, preview_fps = deserialize_report(payload)
    assert rebuilt.overall["tp"] == 3
    assert rebuilt.temporal[0].track_id == "t1"
    assert rebuilt.failure_events[0].event_type == "high_fp"
    assert preview_path == "/tmp/annotated.mp4"
    assert preview_fps == 25.0


def test_inference_lab_preview_video_and_image(qtbot, tmp_path: Path) -> None:
    vid_path = tmp_path / "demo.mp4"
    with VideoWriterContext(vid_path, 64, 48, fps=10.0) as writer:
        for i in range(4):
            writer.write(np.full((48, 64, 3), i * 50, dtype=np.uint8))

    img_path = tmp_path / "frame.png"
    cv2.imwrite(str(img_path), np.full((48, 64, 3), 200, dtype=np.uint8))

    w = InferenceLabWidget(CapabilityRegistry(), JobManager())
    qtbot.addWidget(w)

    # Load video preview
    w.load_preview(vid_path, fps=10.0)
    assert w._preview_frame_count == 4
    assert w.play_btn.isEnabled() is True
    assert w.preview_slider.maximum() == 3
    w.preview_slider.setValue(2)
    assert "Frame 3 / 4" in w.preview_frame_label.text()
    w._stop_preview()
    assert "Frame 1 / 4" in w.preview_frame_label.text()

    # Load single image preview
    w.load_preview(img_path)
    assert w._preview_frame_count == 1
    assert w.play_btn.isEnabled() is False
    assert "Frame 1 / 1" in w.preview_frame_label.text()
    w._close_preview_cap()

    # Verify open_media_source opens mp4 as VideoSource
    vsrc = open_media_source(vid_path)
    assert isinstance(vsrc, VideoSource)
    vsrc.close()
