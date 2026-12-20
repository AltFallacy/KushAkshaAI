# SPDX-License-Identifier: Apache-2.0

"""Stereo camera calibration data structures and disparity/depth utilities."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core.color import bgr_to_gray
from ..core.geometry import CameraExtrinsics, CameraIntrinsics
from ..core.io import validate_image


@dataclass(slots=True)
class StereoCalibration:
    """Stereo camera rig calibration parameters."""

    left: CameraIntrinsics
    right: CameraIntrinsics
    extrinsics: CameraExtrinsics
    image_size: tuple[int, int]  # (width, height)

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.extrinsics.translation))


class StereoRectifier:
    """Computes and applies OpenCV stereo rectification maps."""

    def __init__(self, calibration: StereoCalibration, *, alpha: float = 0.0) -> None:
        self.calibration = calibration
        r1, r2, p1, p2, q, _roi1, _roi2 = cv2.stereoRectify(
            calibration.left.matrix(),
            calibration.left.distortion_array(),
            calibration.right.matrix(),
            calibration.right.distortion_array(),
            calibration.image_size,
            np.asarray(calibration.extrinsics.rotation, dtype=np.float64),
            np.asarray(calibration.extrinsics.translation, dtype=np.float64).reshape(3, 1),
            alpha=float(alpha),
        )
        self.r1, self.r2 = r1, r2
        self.p1, self.p2 = p1, p2
        self.q = q
        self._lmap1, self._lmap2 = cv2.initUndistortRectifyMap(
            calibration.left.matrix(),
            calibration.left.distortion_array(),
            r1,
            p1,
            calibration.image_size,
            cv2.CV_16SC2,
        )
        self._rmap1, self._rmap2 = cv2.initUndistortRectifyMap(
            calibration.right.matrix(),
            calibration.right.distortion_array(),
            r2,
            p2,
            calibration.image_size,
            cv2.CV_16SC2,
        )

    def rectify(
        self, left_image: np.ndarray, right_image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        validate_image(left_image)
        validate_image(right_image)
        left_rect = cv2.remap(left_image, self._lmap1, self._lmap2, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_image, self._rmap1, self._rmap2, cv2.INTER_LINEAR)
        return left_rect, right_rect


def compute_disparity_sgbm(
    left_rect: np.ndarray,
    right_rect: np.ndarray,
    *,
    num_disparities: int = 64,
    block_size: int = 5,
    min_disparity: int = 0,
) -> np.ndarray:
    """Compute float32 pixel disparity map using StereoSGBM."""
    left_g = bgr_to_gray(left_rect)
    right_g = bgr_to_gray(right_rect)
    if left_g.shape != right_g.shape:
        raise ValueError(f"Stereo pair shape mismatch: {left_g.shape} vs {right_g.shape}")
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError("num_disparities must be a positive multiple of 16")
    if block_size <= 0 or block_size % 2 == 0:
        raise ValueError("block_size must be a positive odd integer")

    matcher = cv2.StereoSGBM_create(  # type: ignore[attr-defined]
        minDisparity=int(min_disparity),
        numDisparities=int(num_disparities),
        blockSize=int(block_size),
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
    )
    disp = np.asarray(matcher.compute(left_g, right_g), dtype=np.float32) / 16.0
    return disp


def disparity_to_depth(
    disparity: np.ndarray,
    *,
    focal_length_px: float,
    baseline_m: float,
    min_disparity: float = 0.5,
) -> np.ndarray:
    """Convert pixel disparity map to metric depth (invalid pixels set to 0)."""
    if focal_length_px <= 0 or baseline_m <= 0:
        raise ValueError("focal_length_px and baseline_m must be positive")
    disp = np.asarray(disparity, dtype=np.float32)
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp >= min_disparity
    depth[valid] = (float(focal_length_px) * float(baseline_m)) / disp[valid]
    return depth


def reproject_to_point_cloud(
    disparity: np.ndarray,
    q_matrix: np.ndarray,
    *,
    color_image: np.ndarray | None = None,
    min_disparity: float = 0.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reproject disparity map to Nx3 XYZ points (and optional Nx3 RGB colors)."""
    disp = np.asarray(disparity, dtype=np.float32)
    q = np.asarray(q_matrix, dtype=np.float64)
    if q.shape != (4, 4):
        raise ValueError(f"Expected 4x4 Q matrix, got shape {q.shape}")
    pts_3d = cv2.reprojectImageTo3D(disp, q)
    valid = (disp >= min_disparity) & np.all(np.isfinite(pts_3d), axis=2)
    xyz = pts_3d[valid].astype(np.float32)
    if color_image is None:
        return xyz, None
    validate_image(color_image, allow_grayscale=False)
    rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
    return xyz, rgb[valid].astype(np.uint8)
