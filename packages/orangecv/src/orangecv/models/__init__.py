# SPDX-License-Identifier: Apache-2.0

"""Optional model adapters and lazy ModelRegistry (zero mandatory DL imports)."""

from .registry import LoadedModelEntry, ModelProfile, ModelRegistry
from .sam3_adapter import UltralyticsSAM3Backend, masks_to_annotations
from .yolo_adapter import YOLOAdapter, run_dual_detection

__all__ = [
    "LoadedModelEntry",
    "ModelProfile",
    "ModelRegistry",
    "UltralyticsSAM3Backend",
    "YOLOAdapter",
    "masks_to_annotations",
    "run_dual_detection",
]
