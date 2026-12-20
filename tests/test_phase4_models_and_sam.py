"""Phase 4 tests: ModelRegistry, YOLOAdapter, UltralyticsSAM3Backend, and SAM panel."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from orangecv.core.types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    Polygon,
    SegmentationBackend,
    SegmentationMask,
    SegmentationPrompt,
)
from orangecv.models.registry import ModelProfile, ModelRegistry
from orangecv.models.sam3_adapter import UltralyticsSAM3Backend, masks_to_annotations
from orangecv.models.yolo_adapter import YOLOAdapter, run_dual_detection

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.modules.sam_panel.sam_panel_widget import SAMPanelWidget


def test_model_registry_lazy_load_advisory_vram_and_release() -> None:
    calls: list[str] = []

    class _DummyModel:
        def __init__(self, key: str) -> None:
            self.key = key
            self.unloaded = False

        def unload(self) -> None:
            self.unloaded = True

    reg = ModelRegistry(vram_warning_fn=lambda req: "low vram" if req > 4000 else None)
    p1 = ModelProfile(key="m1", backend="yolo", checkpoint_path="a.pt", estimated_vram_mb=5000)
    p2 = ModelProfile(key="m2", backend="yolo", checkpoint_path="b.pt", estimated_vram_mb=1000)

    def loader(prof: ModelProfile) -> _DummyModel:
        calls.append(prof.key)
        return _DummyModel(prof.key)

    m1, warn1 = reg.acquire(p1, loader)
    assert warn1 == "low vram"
    assert calls == ["m1"]

    # Re-acquiring returns cached instance
    m1_again, warn_again = reg.acquire(p1, loader)
    assert m1_again is m1 and warn_again is None and calls == ["m1"]

    # Concurrent second model is allowed (user-controlled)
    m2, warn2 = reg.acquire(p2, loader)
    assert warn2 is None and set(reg.active_keys()) == {"m1", "m2"}

    assert reg.release("m1") is True
    assert m1.unloaded is True
    assert reg.release_all() == 1
    assert m2.unloaded is True
    assert reg.active_keys() == []


def test_yolo_adapter_requires_local_file_and_merges_dual(tmp_path: Path) -> None:
    adapter = YOLOAdapter()
    with pytest.raises(FileNotFoundError):
        adapter.load(str(tmp_path / "missing.pt"))

    ckpt1 = tmp_path / "primary.pt"
    ckpt2 = tmp_path / "secondary.pt"
    ckpt1.write_bytes(b"stub")
    ckpt2.write_bytes(b"stub")

    def _make_fake(cls_id: int, box: list[float]):
        def _factory(_path: str):
            boxes = SimpleNamespace(
                xyxy=np.array([box], dtype=np.float32),
                conf=np.array([0.8], dtype=np.float32),
                cls=np.array([cls_id], dtype=np.float32),
                is_track=False,
                id=None,
            )
            return SimpleNamespace(
                names={cls_id: f"c{cls_id}"},
                predict=lambda *_a, **_kw: [SimpleNamespace(boxes=boxes)],
            )

        return _factory

    a1 = YOLOAdapter(model_factory=_make_fake(1, [10, 10, 50, 50]))
    a2 = YOLOAdapter(model_factory=_make_fake(2, [12, 12, 52, 52]))  # overlaps a1
    a1.load(str(ckpt1), device="cpu", half=False)
    a2.load(str(ckpt2), device="cpu", half=False)

    existing = [
        AnnotationRecord(class_id=9, shape=BBox(100, 100, 140, 140), source=AnnotationSource.MANUAL)
    ]
    merged = run_dual_detection(
        np.zeros((200, 200, 3), dtype=np.uint8),
        primary=a1,
        secondary=a2,
        existing_records=existing,
        merge_iou_thresh=0.5,
    )
    # Existing + primary kept; overlapping secondary suppressed
    assert len(merged) == 2
    assert {r.class_id for r in merged} == {9, 1}


def test_sam3_backend_guards_download_stem_and_clip(tmp_path: Path) -> None:
    backend = UltralyticsSAM3Backend(clip_checker=lambda: False)
    assert isinstance(backend, SegmentationBackend)

    with pytest.raises(FileNotFoundError):
        backend.load(str(tmp_path / "sam3.pt"))

    bad_stem = tmp_path / "generic_model.pt"
    bad_stem.write_bytes(b"stub")
    with pytest.raises(ValueError, match="sam3"):
        backend.load(str(bad_stem))

    bad_ext = tmp_path / "sam3.onnx"
    bad_ext.write_bytes(b"stub")
    with pytest.raises(ValueError, match=".pt or .pth"):
        backend.load(str(bad_ext))

    good_ckpt = tmp_path / "sam3_hiera.pt"
    good_ckpt.write_bytes(b"stub")

    fake_mask = np.zeros((1, 100, 100), dtype=np.float32)
    fake_mask[0, 20:60, 30:70] = 1.0
    fake_result = SimpleNamespace(
        masks=SimpleNamespace(data=fake_mask),
        boxes=SimpleNamespace(conf=np.array([0.92], dtype=np.float32)),
    )
    fake_model = SimpleNamespace(predict=lambda **_kw: [fake_result])
    backend = UltralyticsSAM3Backend(
        interactive_factory=lambda _p: fake_model,
        clip_checker=lambda: False,
    )
    backend.load(str(good_ckpt), device="cpu", half=False)
    assert backend.is_loaded()

    # Interactive point prompt works without clip
    masks = backend.segment_image(
        np.zeros((100, 100, 3), dtype=np.uint8),
        SegmentationPrompt(points=[(40.0, 40.0)], point_labels=[1]),
    )
    assert len(masks) == 1
    assert masks[0].score == pytest.approx(0.92)

    # Text prompt blocked cleanly when clip missing (never runs pip install!)
    with pytest.raises(RuntimeError, match="clip"):
        backend.segment_image(
            np.zeros((100, 100, 3), dtype=np.uint8),
            SegmentationPrompt(text_prompts=["traffic cone"]),
        )

    # Mask -> polygon and bbox conversions
    poly_recs = masks_to_annotations(masks, class_id=4, as_polygon=True)
    bbox_recs = masks_to_annotations(masks, class_id=4, as_polygon=False)
    assert len(poly_recs) == 1 and isinstance(poly_recs[0].shape, Polygon)
    assert len(bbox_recs) == 1 and isinstance(bbox_recs[0].shape, BBox)

    backend.unload()
    assert not backend.is_loaded()


def test_sam_panel_runs_off_ui_thread_with_mock_backend(qtbot) -> None:
    class _FakeSegBackend:
        name = "fake_sam"
        supports_points = True
        supports_boxes = True
        supports_text = False
        supports_video = False

        def __init__(self) -> None:
            self._loaded = False

        def is_loaded(self) -> bool:
            return self._loaded

        def load(self, _path: str, device: str | int = 0, half: bool = True) -> None:
            self._loaded = True

        def unload(self) -> None:
            self._loaded = False

        def segment_image(self, _img, _prompt) -> list[SegmentationMask]:
            mask = np.zeros((80, 80), dtype=bool)
            mask[10:50, 10:50] = True
            return [SegmentationMask(mask=mask, score=0.88)]

    emitted: list[list[AnnotationRecord]] = []
    panel = SAMPanelWidget(
        CapabilityRegistry(),
        JobManager(),
        backend=_FakeSegBackend(),
        get_current_image=lambda: np.zeros((80, 80, 3), dtype=np.uint8),
        get_active_class_id=lambda: 7,
    )
    qtbot.addWidget(panel)
    panel.annotations_ready.connect(emitted.append)

    panel.run_segmentation(SegmentationPrompt(points=[(25.0, 25.0)], point_labels=[1]))
    qtbot.waitUntil(lambda: len(emitted) == 1, timeout=3000)
    assert len(emitted[0]) == 1
    assert emitted[0][0].class_id == 7
    assert isinstance(emitted[0][0].shape, Polygon)
    panel.unload_backend()
