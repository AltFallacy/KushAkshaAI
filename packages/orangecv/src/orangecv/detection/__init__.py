# SPDX-License-Identifier: Apache-2.0

"""Detection filtering, post-processing, color classification, and optional OCR."""

from .filters import is_valid_detection
from .ocr import AsyncOCRProcessor, process_ocr_sync, upscale_roi
from .postprocess import process_detections
from .traffic_light import TrafficLightRanges, detect_traffic_light_color

__all__ = [
    "AsyncOCRProcessor",
    "TrafficLightRanges",
    "detect_traffic_light_color",
    "is_valid_detection",
    "process_detections",
    "process_ocr_sync",
    "upscale_roi",
]
