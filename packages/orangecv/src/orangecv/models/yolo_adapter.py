# SPDX-License-Identifier: Apache-2.0

"""Optional Ultralytics YOLO adapter (lazy import, taxonomy-independent)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..annotation.merge import merge_annotations
from ..core.config import FilterConfig
from ..core.types import AnnotationRecord, AnnotationSource, Detection, TaxonomyMap
from ..detection.postprocess import process_detections

logger = logging.getLogger(__name__)


class YOLOAdapter:
    """Lazy wrapper around optional `ultralytics.YOLO` (zero import at module load)."""

    def __init__(self, *, model_factory: Callable[[str], Any] | None = None) -> None:
        self._model_factory = model_factory
        self._model: Any = None
        self.checkpoint_path: str = ""
        self.device: str | int = 0
        self.half: bool = True

    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def names(self) -> dict[int, str]:
        if self._model is None:
            return {}
        raw = getattr(self._model, "names", {})
        if isinstance(raw, dict):
            return {int(k): str(v) for k, v in raw.items()}
        if isinstance(raw, list):
            return {i: str(v) for i, v in enumerate(raw)}
        return {}

    def load(
        self,
        checkpoint_path: str,
        *,
        device: str | int = 0,
        half: bool = True,
        require_local_file: bool = True,
    ) -> None:
        path = Path(checkpoint_path).expanduser()
        if require_local_file and not path.is_file():
            raise FileNotFoundError(
                f"YOLO checkpoint not found locally: {path}. "
                "KushakshaAI does not auto-download weights unless explicitly requested."
            )

        if self._model_factory is not None:
            model = self._model_factory(str(path))
        else:
            from ultralytics import YOLO  # Lazy import by design

            model = YOLO(str(path))
            if hasattr(model, "to"):
                model.to(device)

        self._model = model
        self.checkpoint_path = str(path)
        self.device = device
        self.half = half

    def unload(self) -> None:
        self._model = None
        self.checkpoint_path = ""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def predict(
        self,
        image_bgr: Any,
        *,
        conf: float = 0.25,
        imgsz: int = 640,
        taxonomy_map: TaxonomyMap | None = None,
        filter_config: FilterConfig | None = None,
        ocr_service: Any = None,
    ) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("YOLO model is not loaded. Call load() first.")
        results = self._model.predict(
            image_bgr,
            conf=float(conf),
            imgsz=int(imgsz),
            device=self.device,
            half=bool(self.half),
            verbose=False,
        )
        return process_detections(
            results,
            self.names,
            taxonomy_map=taxonomy_map,
            filter_config=filter_config,
            ocr_service=ocr_service,
            frame=image_bgr,
        )

    def track(
        self,
        image_bgr: Any,
        *,
        conf: float = 0.25,
        imgsz: int = 640,
        tracker: str = "botsort.yaml",
        persist: bool = True,
        taxonomy_map: TaxonomyMap | None = None,
        filter_config: FilterConfig | None = None,
        ocr_service: Any = None,
    ) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("YOLO model is not loaded. Call load() first.")
        results = self._model.track(
            image_bgr,
            conf=float(conf),
            imgsz=int(imgsz),
            device=self.device,
            half=bool(self.half),
            tracker=tracker,
            persist=bool(persist),
            verbose=False,
        )
        return process_detections(
            results,
            self.names,
            taxonomy_map=taxonomy_map,
            filter_config=filter_config,
            ocr_service=ocr_service,
            frame=image_bgr,
        )


def detections_to_records(
    detections: Sequence[Detection],
    *,
    source: AnnotationSource = AnnotationSource.MODEL,
    tag: str | None = None,
) -> list[AnnotationRecord]:
    records: list[AnnotationRecord] = []
    for det in detections:
        meta = dict(det.metadata)
        if tag:
            meta["model_tag"] = tag
        records.append(
            AnnotationRecord(
                class_id=det.class_id,
                shape=det.box,
                source=source,
                confidence=det.confidence,
                track_id=det.track_id,
                metadata=meta,
            )
        )
    return records


def run_dual_detection(
    image_bgr: Any,
    *,
    primary: YOLOAdapter | None = None,
    secondary: YOLOAdapter | None = None,
    primary_class_filter: set[int] | None = None,
    secondary_class_filter: set[int] | None = None,
    primary_map: TaxonomyMap | None = None,
    secondary_map: TaxonomyMap | None = None,
    existing_records: Sequence[AnnotationRecord] = (),
    conf: float = 0.25,
    imgsz: int = 1280,
    merge_iou_thresh: float = 0.50,
    filter_config: FilterConfig | None = None,
) -> list[AnnotationRecord]:
    """Run optional primary and/or secondary YOLO models and merge via IoU dedup.

    Taxonomy-independent: class routing is passed explicitly by the caller rather
    than hardcoded to any legacy project.
    """
    incoming: list[AnnotationRecord] = []
    if primary is not None and primary.is_loaded():
        dets = primary.predict(
            image_bgr,
            conf=conf,
            imgsz=imgsz,
            taxonomy_map=primary_map,
            filter_config=filter_config,
        )
        if primary_class_filter is not None:
            dets = [d for d in dets if d.class_id in primary_class_filter]
        incoming.extend(detections_to_records(dets, tag="primary"))

    if secondary is not None and secondary.is_loaded():
        dets = secondary.predict(
            image_bgr,
            conf=conf,
            imgsz=imgsz,
            taxonomy_map=secondary_map,
            filter_config=filter_config,
        )
        if secondary_class_filter is not None:
            dets = [d for d in dets if d.class_id in secondary_class_filter]
        incoming.extend(detections_to_records(dets, tag="secondary"))

    return merge_annotations(existing_records, incoming, iou_threshold=merge_iou_thresh)
