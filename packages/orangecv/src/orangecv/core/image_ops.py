# SPDX-License-Identifier: Apache-2.0

"""Pure OpenCV image-processing operators for OrangeCV."""

from __future__ import annotations

import cv2
import numpy as np

from .color import bgr_to_gray
from .io import validate_image


def _ensure_odd_positive(val: int, name: str) -> int:
    k = int(val)
    if k <= 0 or k % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {val}")
    return k


def resize(
    image: np.ndarray,
    width: int,
    height: int,
    *,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError(f"Target size must be positive, got ({width}, {height})")
    return cv2.resize(image, (int(width), int(height)), interpolation=interpolation)


def letterbox(
    image: np.ndarray,
    target_w: int,
    target_h: int,
    *,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize preserving aspect ratio with padding. Returns (img, scale, (pad_x, pad_y))."""
    validate_image(image)
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target dimensions must be positive, got ({target_w}, {target_h})")
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    if image.ndim == 2:
        canvas = np.full((target_h, target_w), pad_color[0], dtype=image.dtype)
    else:
        canvas = np.full((target_h, target_w, image.shape[2]), pad_color, dtype=image.dtype)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, float(scale), (pad_x, pad_y)


def crop(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    validate_image(image)
    h, w = image.shape[:2]
    cx1, cx2 = max(0, min(w, int(x1))), max(0, min(w, int(x2)))
    cy1, cy2 = max(0, min(h, int(y1))), max(0, min(h, int(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        raise ValueError(f"Invalid crop box after clamping: ({cx1}, {cy1}, {cx2}, {cy2})")
    return image[cy1:cy2, cx1:cx2].copy()


def rotate(image: np.ndarray, angle_deg: float, *, keep_bounds: bool = False) -> np.ndarray:
    validate_image(image)
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    if not keep_bounds:
        return cv2.warpAffine(image, mat, (w, h))
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(image, mat, (new_w, new_h))


def flip(image: np.ndarray, mode: str = "horizontal") -> np.ndarray:
    validate_image(image)
    codes = {"horizontal": 1, "vertical": 0, "both": -1}
    if mode not in codes:
        raise ValueError(f"Unsupported flip mode {mode!r}; choose from {tuple(codes)}")
    return cv2.flip(image, codes[mode])


def blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    validate_image(image)
    if ksize <= 0:
        raise ValueError(f"ksize must be > 0, got {ksize}")
    return cv2.blur(image, (int(ksize), int(ksize)))


def gaussian_blur(image: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    validate_image(image)
    k = _ensure_odd_positive(ksize, "ksize")
    return cv2.GaussianBlur(image, (k, k), float(sigma))


def median_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    validate_image(image)
    k = _ensure_odd_positive(ksize, "ksize")
    return cv2.medianBlur(image, k)


def bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    validate_image(image)
    return cv2.bilateralFilter(image, int(d), float(sigma_color), float(sigma_space))


def threshold(
    image: np.ndarray,
    thresh: float = 127.0,
    max_val: float = 255.0,
    *,
    method: int = cv2.THRESH_BINARY,
) -> np.ndarray:
    gray = bgr_to_gray(image)
    _, out = cv2.threshold(gray, float(thresh), float(max_val), method)
    return out


def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 11,
    c: float = 2.0,
    *,
    max_val: float = 255.0,
    method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
) -> np.ndarray:
    gray = bgr_to_gray(image)
    k = _ensure_odd_positive(block_size, "block_size")
    if k < 3:
        raise ValueError(f"block_size must be >= 3, got {block_size}")
    return cv2.adaptiveThreshold(gray, float(max_val), method, cv2.THRESH_BINARY, k, float(c))


def morphology(
    image: np.ndarray,
    operation: str = "open",
    ksize: int = 5,
    *,
    iterations: int = 1,
) -> np.ndarray:
    validate_image(image)
    ops = {
        "erode": cv2.MORPH_ERODE,
        "dilate": cv2.MORPH_DILATE,
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "gradient": cv2.MORPH_GRADIENT,
        "tophat": cv2.MORPH_TOPHAT,
        "blackhat": cv2.MORPH_BLACKHAT,
    }
    if operation not in ops:
        raise ValueError(f"Unsupported morphology op {operation!r}; choose from {tuple(ops)}")
    if ksize <= 0:
        raise ValueError(f"ksize must be > 0, got {ksize}")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(ksize), int(ksize)))
    return cv2.morphologyEx(image, ops[operation], kernel, iterations=max(1, int(iterations)))


def canny_edges(
    image: np.ndarray,
    low_threshold: float = 50.0,
    high_threshold: float = 150.0,
) -> np.ndarray:
    gray = bgr_to_gray(image)
    return cv2.Canny(gray, float(low_threshold), float(high_threshold))


def sobel_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    gray = bgr_to_gray(image)
    k = _ensure_odd_positive(ksize, "ksize")
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.sqrt(gx * gx + gy * gy)
    return cv2.convertScaleAbs(mag)
