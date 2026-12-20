# SPDX-License-Identifier: Apache-2.0

"""Geometry helpers, IoU, bbox/polygon/mask conversion, and camera models.

`compute_iou` preserves the canonical IoU math from legacy `detection_core.py`
and eliminates duplicate IoU functions across the codebase.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .types import BBox, Polygon


def compute_iou(
    box1: BBox | Sequence[float],
    box2: BBox | Sequence[float],
) -> float:
    """Compute Intersection-over-Union for two (x1, y1, x2, y2) boxes."""
    if isinstance(box1, BBox):
        a1, b1, a2, b2 = (
            box1.normalized().x1,
            box1.normalized().y1,
            box1.normalized().x2,
            box1.normalized().y2,
        )
    else:
        a1, b1, a2, b2 = float(box1[0]), float(box1[1]), float(box1[2]), float(box1[3])
    if isinstance(box2, BBox):
        c1, d1, c2, d2 = (
            box2.normalized().x1,
            box2.normalized().y1,
            box2.normalized().x2,
            box2.normalized().y2,
        )
    else:
        c1, d1, c2, d2 = float(box2[0]), float(box2[1]), float(box2[2]), float(box2[3])

    x1 = max(a1, c1)
    y1 = max(b1, d1)
    x2 = min(a2, c2)
    y2 = min(b2, d2)

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, a2 - a1) * max(0.0, b2 - b1)
    area2 = max(0.0, c2 - c1) * max(0.0, d2 - d1)
    union = area1 + area2 - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def clip_bbox(box: BBox, img_w: int, img_h: int) -> BBox:
    return box.clip_to(img_w, img_h)


def bbox_xyxy_to_xywh(box: BBox) -> tuple[float, float, float, float]:
    b = box.normalized()
    return (b.x1, b.y1, b.width, b.height)


def bbox_xywh_to_xyxy(x: float, y: float, w: float, h: float) -> BBox:
    return BBox(float(x), float(y), float(x + w), float(y + h))


def bbox_to_yolo_norm(box: BBox, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    return box.to_yolo_norm(img_w, img_h)


def yolo_norm_to_bbox(cx: float, cy: float, bw: float, bh: float, img_w: int, img_h: int) -> BBox:
    return BBox.from_yolo_norm(cx, cy, bw, bh, img_w, img_h)


def polygon_area(polygon: Polygon) -> float:
    """Compute polygon area using the shoelace formula."""
    pts = np.array(polygon.points, dtype=np.float32)
    return float(cv2.contourArea(pts))


def polygon_simplify(polygon: Polygon, epsilon_ratio: float = 0.005) -> Polygon:
    """Simplify a polygon via Douglas-Peucker approximation."""
    if epsilon_ratio < 0:
        raise ValueError(f"epsilon_ratio must be >= 0, got {epsilon_ratio}")
    pts = np.array(polygon.points, dtype=np.float32).reshape(-1, 1, 2)
    perimeter = cv2.arcLength(pts, closed=True)
    epsilon = float(epsilon_ratio) * perimeter
    approx = cv2.approxPolyDP(pts, epsilon, closed=True).reshape(-1, 2)
    if len(approx) < 3:
        return polygon
    return Polygon(tuple((float(x), float(y)) for x, y in approx))


def mask_to_polygons(
    mask: np.ndarray,
    *,
    min_area: float = 10.0,
    epsilon_ratio: float = 0.003,
) -> list[Polygon]:
    """Extract simplified polygons from a binary 2D segmentation mask."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {mask.shape}")
    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[Polygon] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, closed=True)
        approx = cv2.approxPolyDP(cnt, float(epsilon_ratio) * peri, closed=True).reshape(-1, 2)
        if len(approx) >= 3:
            polygons.append(Polygon(tuple((float(x), float(y)) for x, y in approx)))
    return polygons


def mask_to_bbox(mask: np.ndarray) -> BBox | None:
    """Return the tight bounding box enclosing non-zero mask pixels, or None."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    ys, xs = np.nonzero(mask > 0)
    if ys.size == 0:
        return None
    return BBox(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def transform_points(
    points: np.ndarray,
    matrix: np.ndarray,
) -> np.ndarray:
    """Apply a 2x3 affine or 3x3 homography transform to Nx2 points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected Nx2 points array, got shape {pts.shape}")
    mat = np.asarray(matrix, dtype=np.float64)
    reshaped = pts.reshape(-1, 1, 2)
    if mat.shape == (2, 3):
        return cv2.transform(reshaped, mat).reshape(-1, 2)
    if mat.shape == (3, 3):
        return cv2.perspectiveTransform(reshaped, mat).reshape(-1, 2)
    raise ValueError(f"Expected 2x3 or 3x3 transform matrix, got shape {mat.shape}")


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters and optional distortion coefficients."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...] = ()

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def distortion_array(self) -> np.ndarray:
        if not self.dist_coeffs:
            return np.zeros((5, 1), dtype=np.float64)
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)


@dataclass(frozen=True, slots=True)
class CameraExtrinsics:
    """Rigid-body camera extrinsics (3x3 rotation, 3-vector translation)."""

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=np.float64)
        t = np.asarray(self.translation, dtype=np.float64).reshape(3, 1)
        if r.shape != (3, 3):
            raise ValueError(f"Rotation must have shape (3, 3), got {r.shape}")
        if t.shape != (3, 1):
            raise ValueError(f"Translation must have 3 elements, got {t.shape}")

    def homogeneous(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.asarray(self.rotation, dtype=np.float64)
        mat[:3, 3] = np.asarray(self.translation, dtype=np.float64).reshape(3)
        return mat
