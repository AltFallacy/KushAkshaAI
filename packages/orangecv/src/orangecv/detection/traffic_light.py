# SPDX-License-Identifier: Apache-2.0

"""Traffic-light HSV color detection (restored from legacy git HEAD:detection_core.py)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.types import BBox


@dataclass(frozen=True, slots=True)
class TrafficLightRanges:
    """Configurable HSV bounds for red/yellow/green signal classification."""

    red_lower_1: tuple[int, int, int] = (0, 100, 100)
    red_upper_1: tuple[int, int, int] = (10, 255, 255)
    red_lower_2: tuple[int, int, int] = (160, 100, 100)
    red_upper_2: tuple[int, int, int] = (180, 255, 255)
    yellow_lower: tuple[int, int, int] = (15, 100, 100)
    yellow_upper: tuple[int, int, int] = (35, 255, 255)
    green_lower: tuple[int, int, int] = (40, 100, 100)
    green_upper: tuple[int, int, int] = (90, 255, 255)
    min_pixel_ratio: float = 0.05
    min_pixel_count: int = 10


def detect_traffic_light_color(
    hsv_frame: np.ndarray,
    box: BBox | Sequence[float],
    *,
    ranges: TrafficLightRanges | None = None,
) -> str:
    """Classify dominant traffic-light color as 'RED', 'YELLOW', 'GREEN', or 'UNKNOWN'."""
    cfg = ranges if ranges is not None else TrafficLightRanges()
    h, w = hsv_frame.shape[:2]
    if isinstance(box, BBox):
        b = box.normalized()
        x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
    else:
        x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return "UNKNOWN"

    roi = hsv_frame[y1:y2, x1:x2]
    mask_red1 = cv2.inRange(roi, np.array(cfg.red_lower_1), np.array(cfg.red_upper_1))
    mask_red2 = cv2.inRange(roi, np.array(cfg.red_lower_2), np.array(cfg.red_upper_2))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_yellow = cv2.inRange(roi, np.array(cfg.yellow_lower), np.array(cfg.yellow_upper))
    mask_green = cv2.inRange(roi, np.array(cfg.green_lower), np.array(cfg.green_upper))

    red_count = cv2.countNonZero(mask_red)
    yellow_count = cv2.countNonZero(mask_yellow)
    green_count = cv2.countNonZero(mask_green)

    pixel_thresh = max(cfg.min_pixel_count, roi.shape[0] * roi.shape[1] * cfg.min_pixel_ratio)
    if red_count > pixel_thresh and red_count > yellow_count and red_count > green_count:
        return "RED"
    if yellow_count > pixel_thresh and yellow_count > green_count:
        return "YELLOW"
    if green_count > pixel_thresh:
        return "GREEN"
    return "UNKNOWN"
