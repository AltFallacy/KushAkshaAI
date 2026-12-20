# SPDX-License-Identifier: Apache-2.0

"""Core data types, configuration schemas, geometry, and image operations."""

from .types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    ClassDefinition,
    ClassSchema,
    Detection,
    FrameAnnotations,
    FrameMeta,
    Polygon,
    SavePolicy,
    SegmentationBackend,
    SegmentationMask,
    SegmentationPrompt,
    TaxonomyMap,
)

__all__ = [
    "AnnotationRecord",
    "AnnotationSource",
    "BBox",
    "ClassDefinition",
    "ClassSchema",
    "Detection",
    "FrameAnnotations",
    "FrameMeta",
    "Polygon",
    "SavePolicy",
    "SegmentationBackend",
    "SegmentationMask",
    "SegmentationPrompt",
    "TaxonomyMap",
]
