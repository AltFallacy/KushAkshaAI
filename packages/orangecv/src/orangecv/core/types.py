# SPDX-License-Identifier: Apache-2.0

"""Taxonomy-independent core data structures and protocols for OrangeCV.

All types here are pure Python / stdlib so they can be imported cleanly
without Qt, Pygame, PyTorch, or Ultralytics.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


def _validate_hex_color(color: str) -> str:
    """Validate and normalize a #RRGGBB hex color string."""
    value = color.strip()
    if not value.startswith("#"):
        value = f"#{value}"
    if len(value) != 7:
        raise ValueError(f"Color must be a 6-digit hex string (e.g. '#FF6B35'), got {color!r}")
    try:
        int(value[1:], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color: {color!r}") from exc
    return value.upper()


# ---------------------------------------------------------------------------
# Configurable Class Schema & Taxonomy Mapping
# ---------------------------------------------------------------------------

DEFAULT_CLASS_PALETTE: tuple[str, ...] = (
    "#FF6B35",
    "#2EC4B6",
    "#E71D36",
    "#3A86FF",
    "#FFBE0B",
    "#8338EC",
    "#06D6A0",
    "#FB5607",
    "#118AB2",
    "#EF476F",
)


@dataclass(slots=True)
class ClassDefinition:
    """A single user-defined class in a project or dataset schema."""

    class_id: int
    name: str
    color: str = "#FF6B35"
    description: str = ""
    shortcut: str | None = None

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError(f"class_id must be non-negative, got {self.class_id}")
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Class name cannot be empty")
        self.color = _validate_hex_color(self.color)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "name": self.name,
            "color": self.color,
            "description": self.description,
            "shortcut": self.shortcut,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClassDefinition:
        return cls(
            class_id=int(data["class_id"]),
            name=str(data["name"]),
            color=str(data.get("color", "#FF6B35")),
            description=str(data.get("description", "")),
            shortcut=data.get("shortcut"),
        )


@dataclass(slots=True)
class ClassSchema:
    """Per-project or per-dataset collection of class definitions.

    Completely decoupled from any hardcoded dataset taxonomy.
    """

    name: str = "default"
    classes: dict[int, ClassDefinition] = field(default_factory=dict)

    def add_class(self, definition: ClassDefinition, *, overwrite: bool = False) -> None:
        if definition.class_id in self.classes and not overwrite:
            raise ValueError(
                f"Class ID {definition.class_id} already exists in schema {self.name!r}"
            )
        self.classes[definition.class_id] = definition

    def remove_class(self, class_id: int) -> ClassDefinition | None:
        return self.classes.pop(class_id, None)

    def get(self, class_id: int) -> ClassDefinition | None:
        return self.classes.get(class_id)

    def name_for(self, class_id: int, fallback: str | None = None) -> str:
        entry = self.classes.get(class_id)
        if entry is not None:
            return entry.name
        return fallback if fallback is not None else f"class_{class_id}"

    def color_for(self, class_id: int, fallback: str = "#FF6B35") -> str:
        entry = self.classes.get(class_id)
        return entry.color if entry is not None else fallback

    def sorted_classes(self) -> list[ClassDefinition]:
        return [self.classes[cid] for cid in sorted(self.classes)]

    @classmethod
    def from_yolo_names(
        cls,
        names: dict[Any, Any] | list[Any],
        *,
        schema_name: str = "imported",
    ) -> ClassSchema:
        """Create a ClassSchema from a YOLO data.yaml `names` dict or list."""
        schema = cls(name=schema_name)
        items: list[tuple[int, str]]
        if isinstance(names, dict):
            items = [(int(k), str(v)) for k, v in names.items()]
        elif isinstance(names, list):
            items = [(idx, str(val)) for idx, val in enumerate(names)]
        else:
            raise TypeError(f"YOLO `names` must be dict or list, got {type(names).__name__}")

        for idx, (cid, cname) in enumerate(sorted(items, key=lambda pair: pair[0])):
            color = DEFAULT_CLASS_PALETTE[idx % len(DEFAULT_CLASS_PALETTE)]
            schema.add_class(ClassDefinition(class_id=cid, name=cname, color=color), overwrite=True)
        return schema

    def to_yolo_names(self) -> dict[int, str]:
        return {cid: self.classes[cid].name for cid in sorted(self.classes)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "classes": [c.to_dict() for c in self.sorted_classes()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClassSchema:
        schema = cls(name=str(data.get("name", "default")))
        for item in data.get("classes", []):
            schema.add_class(ClassDefinition.from_dict(item), overwrite=True)
        return schema


@dataclass(slots=True)
class TaxonomyMap:
    """Explicit mapping from a source dataset taxonomy to a target taxonomy.

    Used during annotation import/export and model-output remapping so the
    core annotation engine stays free of hardcoded class mappings.
    """

    name: str
    id_map: dict[int, int] = field(default_factory=dict)
    drop_unmapped: bool = True

    def map_id(self, source_class_id: int) -> int | None:
        if source_class_id in self.id_map:
            return self.id_map[source_class_id]
        return None if self.drop_unmapped else source_class_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "id_map": {str(k): int(v) for k, v in sorted(self.id_map.items())},
            "drop_unmapped": self.drop_unmapped,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaxonomyMap:
        raw_map = data.get("id_map", {})
        return cls(
            name=str(data["name"]),
            id_map={int(k): int(v) for k, v in raw_map.items()},
            drop_unmapped=bool(data.get("drop_unmapped", True)),
        )


# ---------------------------------------------------------------------------
# Annotation Shapes & Records
# ---------------------------------------------------------------------------


class AnnotationSource(StrEnum):
    MANUAL = "manual"
    EXISTING = "existing"
    MODEL = "model"
    SEGMENTATION = "segmentation"
    IMPORTED = "imported"


@dataclass(frozen=True, slots=True)
class BBox:
    """Axis-aligned bounding box in pixel coordinates `(x1, y1, x2, y2)`."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def normalized(self) -> BBox:
        return BBox(
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    def clip_to(self, img_w: int, img_h: int) -> BBox:
        b = self.normalized()
        return BBox(
            x1=max(0.0, min(float(img_w), b.x1)),
            y1=max(0.0, min(float(img_h), b.y1)),
            x2=max(0.0, min(float(img_w), b.x2)),
            y2=max(0.0, min(float(img_h), b.y2)),
        )

    def to_yolo_norm(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        if img_w <= 0 or img_h <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
        b = self.clip_to(img_w, img_h)
        cx = ((b.x1 + b.x2) / 2.0) / img_w
        cy = ((b.y1 + b.y2) / 2.0) / img_h
        bw = b.width / img_w
        bh = b.height / img_h
        return (cx, cy, bw, bh)

    @classmethod
    def from_yolo_norm(
        cls, cx: float, cy: float, bw: float, bh: float, img_w: int, img_h: int
    ) -> BBox:
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        return cls(x1, y1, x2, y2).clip_to(img_w, img_h)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "bbox",
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
        }


@dataclass(frozen=True, slots=True)
class Polygon:
    """Closed polygon in pixel coordinates `[(x1, y1), ...]`."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError(f"Polygon requires at least 3 points, got {len(self.points)}")

    def clip_to(self, img_w: int, img_h: int) -> Polygon:
        clipped = tuple(
            (max(0.0, min(float(img_w), float(x))), max(0.0, min(float(img_h), float(y))))
            for x, y in self.points
        )
        return Polygon(clipped)

    def bounding_box(self) -> BBox:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return BBox(min(xs), min(ys), max(xs), max(ys))

    def to_yolo_norm(self, img_w: int, img_h: int) -> list[float]:
        if img_w <= 0 or img_h <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
        poly = self.clip_to(img_w, img_h)
        coords: list[float] = []
        for x, y in poly.points:
            coords.append(x / img_w)
            coords.append(y / img_h)
        return coords

    @classmethod
    def from_yolo_norm(cls, flat_coords: list[float], img_w: int, img_h: int) -> Polygon:
        if len(flat_coords) < 6 or len(flat_coords) % 2 != 0:
            raise ValueError(
                f"YOLO polygon requires an even number of >= 6 coordinates, got {len(flat_coords)}"
            )
        pts = tuple(
            (float(flat_coords[i]) * img_w, float(flat_coords[i + 1]) * img_h)
            for i in range(0, len(flat_coords), 2)
        )
        return cls(pts).clip_to(img_w, img_h)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "polygon", "points": [[float(x), float(y)] for x, y in self.points]}


Shape = BBox | Polygon


@dataclass(slots=True)
class AnnotationRecord:
    """Single annotation instance decoupled from dataset-specific semantics."""

    class_id: int
    shape: Shape
    source: AnnotationSource = AnnotationSource.MANUAL
    confidence: float | None = None
    track_id: int | None = None
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "class_id": int(self.class_id),
            "shape": self.shape.to_dict(),
            "source": str(self.source),
            "confidence": float(self.confidence) if self.confidence is not None else None,
            "track_id": int(self.track_id) if self.track_id is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class FrameMeta:
    """Metadata describing an image file or video frame."""

    frame_id: str
    index: int
    width: int
    height: int
    source_path: str | None = None
    timestamp_ms: float | None = None


@dataclass(slots=True)
class FrameAnnotations:
    """Mutable annotation container for one frame with explicit dirty tracking."""

    frame_id: str
    width: int
    height: int
    records: list[AnnotationRecord] = field(default_factory=list)
    dirty: bool = False

    def mark_dirty(self) -> None:
        self.dirty = True

    def mark_saved(self) -> None:
        self.dirty = False


@dataclass(slots=True)
class SavePolicy:
    """Explicit save configuration — manual save is the safe default."""

    autosave_enabled: bool = False
    confirm_discard: bool = True
    write_batch_phase1_to_disk: bool = False


@dataclass(slots=True)
class Detection:
    """Toolkit-agnostic model detection result with JSON-safe native floats."""

    box: BBox
    class_id: int
    confidence: float
    label: str = ""
    track_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Modular Segmentation Backend Contract (SAM 3 & future backends)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SegmentationPrompt:
    """Backend-agnostic prompt bundle for interactive/semantic segmentation."""

    points: list[tuple[float, float]] | None = None
    point_labels: list[int] | None = None  # 1 = foreground, 0 = background
    bboxes: list[BBox] | None = None
    text_prompts: list[str] | None = None


@dataclass(slots=True)
class SegmentationMask:
    """Returned segmentation mask payload (mask is bool HxW ndarray or polygon)."""

    mask: Any  # numpy.ndarray[bool] kept as Any to avoid mandatory numpy import here
    score: float
    bbox: BBox | None = None
    label: str | None = None
    track_id: int | None = None


@runtime_checkable
class SegmentationBackend(Protocol):
    """Protocol implemented by SAM 3 and any future segmentation model."""

    name: str
    supports_points: bool
    supports_boxes: bool
    supports_text: bool
    supports_video: bool

    def is_loaded(self) -> bool: ...
    def load(self, checkpoint_path: str, device: str | int = 0, half: bool = True) -> None: ...
    def unload(self) -> None: ...
    def segment_image(
        self, image_bgr: Any, prompt: SegmentationPrompt
    ) -> list[SegmentationMask]: ...
