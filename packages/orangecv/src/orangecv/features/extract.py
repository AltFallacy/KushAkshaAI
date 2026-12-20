# SPDX-License-Identifier: Apache-2.0

"""Contours, keypoint detectors, descriptors, and feature matchers."""

from __future__ import annotations

import cv2
import numpy as np

from ..core.color import bgr_to_gray
from ..core.io import validate_image


def _create_detector(method: str, max_features: int = 500) -> cv2.Feature2D:
    name = method.lower()
    if name == "orb":
        return cv2.ORB_create(nfeatures=int(max_features))  # type: ignore[attr-defined,no-any-return]
    if name == "akaze":
        return cv2.AKAZE_create()  # type: ignore[attr-defined,no-any-return]
    if name == "brisk":
        return cv2.BRISK_create()  # type: ignore[attr-defined,no-any-return]
    if name == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT is unavailable in this OpenCV build.")
        return cv2.SIFT_create(nfeatures=int(max_features))  # type: ignore[no-any-return]
    raise ValueError(f"Unsupported feature method {method!r}; choose orb, akaze, brisk, or sift.")


def find_contours(
    binary_image: np.ndarray,
    *,
    min_area: float = 0.0,
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> list[np.ndarray]:
    """Find contours on a binary/grayscale image, optionally filtered by min area."""
    validate_image(binary_image)
    gray = bgr_to_gray(binary_image)
    contours, _ = cv2.findContours(gray, mode, method)
    if min_area > 0:
        return [c for c in contours if cv2.contourArea(c) >= min_area]
    return list(contours)


def detect_keypoints(
    image: np.ndarray,
    *,
    method: str = "orb",
    max_features: int = 500,
) -> list[cv2.KeyPoint]:
    gray = bgr_to_gray(image)
    if method.lower() == "fast":
        fast = cv2.FastFeatureDetector_create()  # type: ignore[attr-defined]
        return list(fast.detect(gray, None))[:max_features]
    detector = _create_detector(method, max_features=max_features)
    return list(detector.detect(gray, None))


def compute_descriptors(
    image: np.ndarray,
    *,
    method: str = "orb",
    max_features: int = 500,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    gray = bgr_to_gray(image)
    detector = _create_detector(method, max_features=max_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return list(keypoints), descriptors


def match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    *,
    method: str = "orb",
    ratio_test: float = 0.75,
) -> list[cv2.DMatch]:
    """Match two descriptor arrays with BFMatcher and optional Lowe ratio filtering."""
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return []
    norm = cv2.NORM_L2 if method.lower() == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn = matcher.knnMatch(desc1, desc2, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_test * n.distance:
                good.append(m)
    return sorted(good, key=lambda m: m.distance)
