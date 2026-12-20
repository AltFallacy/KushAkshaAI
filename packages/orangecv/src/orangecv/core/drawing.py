# SPDX-License-Identifier: Apache-2.0

"""Headless OpenCV drawing primitives with safe boundary clamping."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .io import validate_image
from .types import BBox, Polygon

ColorBGR = tuple[int, int, int]


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    color: ColorBGR = (255, 255, 255),
    bg_color: ColorBGR | None = None,
    font_scale: float = 0.55,
    thickness: int = 1,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    x, y = int(origin[0]), int(origin[1])
    if bg_color is not None:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        y_top = max(0, y - th - 4)
        cv2.rectangle(canvas, (x, y_top), (x + tw + 4, y_top + th + baseline + 4), bg_color, -1)
        y = y_top + th + 2
    cv2.putText(
        canvas,
        text,
        (x + 2 if bg_color else x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def draw_bbox(
    image: np.ndarray,
    box: BBox | Sequence[float],
    *,
    label: str | None = None,
    color: ColorBGR = (0, 165, 255),
    thickness: int = 2,
    text_color: ColorBGR = (255, 255, 255),
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    if isinstance(box, BBox):
        b = box.normalized()
        x1, y1, x2, y2 = int(round(b.x1)), int(round(b.y1)), int(round(b.x2)), int(round(b.y2))
    else:
        x1, y1, x2, y2 = (
            int(round(box[0])),
            int(round(box[1])),
            int(round(box[2])),
            int(round(box[3])),
        )
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    if label:
        # Clamp label above top edge so it never clips off-screen
        label_y = y1 - 4 if y1 >= 22 else y1 + 18
        draw_text(canvas, label, (x1, label_y), color=text_color, bg_color=color, in_place=True)
    return canvas


def draw_circle(
    image: np.ndarray,
    center: tuple[float, float],
    radius: int,
    *,
    color: ColorBGR = (0, 255, 0),
    thickness: int = 2,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    cv2.circle(
        canvas, (int(round(center[0])), int(round(center[1]))), int(radius), color, thickness
    )
    return canvas


def draw_line(
    image: np.ndarray,
    pt1: tuple[float, float],
    pt2: tuple[float, float],
    *,
    color: ColorBGR = (255, 255, 255),
    thickness: int = 2,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    p1 = (int(round(pt1[0])), int(round(pt1[1])))
    p2 = (int(round(pt2[0])), int(round(pt2[1])))
    cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
    return canvas


def draw_polygon(
    image: np.ndarray,
    polygon: Polygon | Sequence[tuple[float, float]],
    *,
    color: ColorBGR = (0, 255, 255),
    thickness: int = 2,
    closed: bool = True,
    fill_alpha: float = 0.0,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    pts_seq = polygon.points if isinstance(polygon, Polygon) else polygon
    pts = np.array(pts_seq, dtype=np.int32).reshape(-1, 1, 2)
    if fill_alpha > 0.0 and closed:
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], color)
        alpha = max(0.0, min(1.0, float(fill_alpha)))
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
    cv2.polylines(canvas, [pts], closed, color, thickness, cv2.LINE_AA)
    return canvas


def draw_keypoints(
    image: np.ndarray,
    keypoints: Sequence[cv2.KeyPoint] | Sequence[tuple[float, float]],
    *,
    color: ColorBGR = (255, 107, 26),
    radius: int = 3,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image)
    canvas = image if in_place else image.copy()
    for kp in keypoints:
        pt = kp.pt if isinstance(kp, cv2.KeyPoint) else kp
        cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), radius, color, -1, cv2.LINE_AA)
    return canvas


def draw_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color: ColorBGR = (255, 107, 26),
    alpha: float = 0.45,
    in_place: bool = False,
) -> np.ndarray:
    validate_image(image, allow_grayscale=False)
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match image shape {image.shape[:2]}"
        )
    canvas = image if in_place else image.copy()
    active = mask > 0
    if not np.any(active):
        return canvas
    a = max(0.0, min(1.0, float(alpha)))
    tint = np.array(color, dtype=np.float32)
    canvas[active] = np.clip(
        canvas[active].astype(np.float32) * (1.0 - a) + tint * a, 0, 255
    ).astype(np.uint8)
    return canvas
