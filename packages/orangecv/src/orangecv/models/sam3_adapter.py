# SPDX-License-Identifier: Apache-2.0

"""Modular Ultralytics SAM 3 backend implementing SegmentationBackend protocol.

Verified rules from docs/SAM3_VERIFICATION.md (ultralytics 8.4.48):
- NEVER auto-download SAM 3 checkpoints; local .pt/.pth file must exist.
- Checkpoint filename stem MUST contain "sam3" for Ultralytics SAM3Predictor routing.
- Interactive point/box prompting uses build_interactive_sam3 (no `clip` needed).
- Text/semantic prompting uses SAM3SemanticPredictor, which silently calls
  `check_requirements("git+https://github.com/ultralytics/CLIP.git")` if `clip`
  is absent — we explicitly guard against that.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.geometry import mask_to_bbox, mask_to_polygons
from ..core.types import (
    AnnotationRecord,
    AnnotationSource,
    SegmentationMask,
    SegmentationPrompt,
)

logger = logging.getLogger(__name__)


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "cpu"):
        return np.asarray(val.cpu().numpy())
    return np.asarray(val)


def masks_to_annotations(
    masks: Sequence[SegmentationMask],
    class_id: int,
    *,
    as_polygon: bool = True,
    epsilon_ratio: float = 0.004,
    min_area: float = 20.0,
) -> list[AnnotationRecord]:
    """Convert returned SegmentationMask objects into BBox or Polygon records."""
    records: list[AnnotationRecord] = []
    for seg in masks:
        arr = _to_numpy(seg.mask)
        if arr.ndim == 3:
            arr = arr[0]
        if as_polygon:
            polys = mask_to_polygons(arr, min_area=min_area, epsilon_ratio=epsilon_ratio)
            for poly in polys:
                records.append(
                    AnnotationRecord(
                        class_id=class_id,
                        shape=poly,
                        source=AnnotationSource.SEGMENTATION,
                        confidence=float(seg.score),
                        track_id=seg.track_id,
                        metadata={"label": seg.label} if seg.label else {},
                    )
                )
        else:
            box = seg.bbox if seg.bbox is not None else mask_to_bbox(arr)
            if box is not None:
                records.append(
                    AnnotationRecord(
                        class_id=class_id,
                        shape=box,
                        source=AnnotationSource.SEGMENTATION,
                        confidence=float(seg.score),
                        track_id=seg.track_id,
                        metadata={"label": seg.label} if seg.label else {},
                    )
                )
    return records


class UltralyticsSAM3Backend:
    """SegmentationBackend implementation backed by Ultralytics built-in SAM 3."""

    name = "ultralytics_sam3"
    supports_points = True
    supports_boxes = True
    supports_text = True
    supports_video = True

    def __init__(
        self,
        *,
        interactive_factory: Callable[[str], Any] | None = None,
        semantic_factory: Callable[[str, str | int, bool], Any] | None = None,
        clip_checker: Callable[[], bool] | None = None,
    ) -> None:
        self._interactive_factory = interactive_factory
        self._semantic_factory = semantic_factory
        self._clip_checker = clip_checker or (lambda: importlib.util.find_spec("clip") is not None)
        self._interactive_model: Any = None
        self._semantic_predictor: Any = None
        self._checkpoint_path: str = ""
        self._device: str | int = 0
        self._half: bool = True

    def is_loaded(self) -> bool:
        return self._interactive_model is not None or self._semantic_predictor is not None

    @staticmethod
    def validate_checkpoint(checkpoint_path: str) -> Path:
        p = Path(checkpoint_path).expanduser()
        if not checkpoint_path.strip() or not p.is_file():
            raise FileNotFoundError(
                f"SAM 3 checkpoint not found locally: {checkpoint_path!r}. "
                "KushakshaAI never auto-downloads SAM 3 weights."
            )
        if p.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError(f"SAM 3 checkpoint must be .pt or .pth, got {p.suffix!r}")
        if "sam3" not in p.stem.lower():
            raise ValueError(
                f"Checkpoint filename stem {p.stem!r} must contain 'sam3' for "
                "Ultralytics SAM3Predictor routing."
            )
        return p

    def load(self, checkpoint_path: str, device: str | int = 0, half: bool = True) -> None:
        path = self.validate_checkpoint(checkpoint_path)
        if self._interactive_factory is not None:
            model = self._interactive_factory(str(path))
        else:
            from ultralytics.models.sam import SAM  # Lazy import by design

            model = SAM(str(path))

        self._interactive_model = model
        self._checkpoint_path = str(path)
        self._device = device
        self._half = bool(half)

    def _ensure_semantic_predictor(self) -> Any:
        if self._semantic_predictor is not None:
            return self._semantic_predictor
        if not self._checkpoint_path:
            raise RuntimeError("SAM 3 backend is not loaded. Call load() first.")
        if not self._clip_checker():
            raise RuntimeError(
                "Text/semantic prompting requires the optional 'clip' package. "
                "Blocked automatic GitHub install triggered by Ultralytics. "
                "Install CLIP manually or use point/box prompts instead."
            )
        if self._semantic_factory is not None:
            pred = self._semantic_factory(self._checkpoint_path, self._device, self._half)
        else:
            from ultralytics.models.sam import SAM3SemanticPredictor  # Lazy import

            pred = SAM3SemanticPredictor(
                overrides={
                    "model": self._checkpoint_path,
                    "device": self._device,
                    "half": self._half,
                    "task": "segment",
                    "mode": "predict",
                }
            )
        self._semantic_predictor = pred
        return pred

    def unload(self) -> None:
        self._interactive_model = None
        self._semantic_predictor = None
        self._checkpoint_path = ""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def segment_image(
        self,
        image_bgr: Any,
        prompt: SegmentationPrompt,
    ) -> list[SegmentationMask]:
        if not self.is_loaded():
            raise RuntimeError("SAM 3 backend is not loaded. Call load() first.")

        try:
            if prompt.text_prompts:
                predictor = self._ensure_semantic_predictor()
                bboxes = (
                    [[b.x1, b.y1, b.x2, b.y2] for b in prompt.bboxes] if prompt.bboxes else None
                )
                results = predictor(
                    source=image_bgr,
                    bboxes=bboxes,
                    text=list(prompt.text_prompts),
                )
            else:
                if self._interactive_model is None:
                    raise RuntimeError("Interactive SAM 3 predictor is not loaded.")
                pts = [[p[0], p[1]] for p in prompt.points] if prompt.points else None
                lbls = list(prompt.point_labels) if prompt.point_labels else None
                bboxes = (
                    [[b.x1, b.y1, b.x2, b.y2] for b in prompt.bboxes] if prompt.bboxes else None
                )
                results = self._interactive_model.predict(
                    source=image_bgr,
                    points=pts,
                    labels=lbls,
                    bboxes=bboxes,
                    device=self._device,
                    half=self._half,
                    verbose=False,
                )
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                raise RuntimeError(
                    "CUDA out of memory during SAM 3 inference. "
                    "Unload competing GPU models or switch device to 'cpu'."
                ) from exc
            raise

        return self._parse_results(results)

    @staticmethod
    def _parse_results(results: Any) -> list[SegmentationMask]:
        output: list[SegmentationMask] = []
        for r in results or []:
            masks_obj = getattr(r, "masks", None)
            if masks_obj is None:
                continue
            data = _to_numpy(masks_obj.data)
            boxes_obj = getattr(r, "boxes", None)
            confs = (
                _to_numpy(boxes_obj.conf)
                if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None
                else None
            )
            for idx in range(len(data)):
                mask_2d = data[idx] > 0.5
                score = float(confs[idx]) if confs is not None and idx < len(confs) else 1.0
                output.append(
                    SegmentationMask(
                        mask=mask_2d,
                        score=score,
                        bbox=mask_to_bbox(mask_2d),
                    )
                )
        return output
