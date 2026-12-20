# SPDX-License-Identifier: Apache-2.0

"""Color-space conversion and tonal manipulation helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .io import validate_image

_CONVERSION_CODES: dict[tuple[str, str], int] = {
    ("bgr", "rgb"): cv2.COLOR_BGR2RGB,
    ("rgb", "bgr"): cv2.COLOR_RGB2BGR,
    ("bgr", "hsv"): cv2.COLOR_BGR2HSV,
    ("hsv", "bgr"): cv2.COLOR_HSV2BGR,
    ("bgr", "gray"): cv2.COLOR_BGR2GRAY,
    ("rgb", "gray"): cv2.COLOR_RGB2GRAY,
    ("gray", "bgr"): cv2.COLOR_GRAY2BGR,
    ("gray", "rgb"): cv2.COLOR_GRAY2RGB,
    ("bgr", "lab"): cv2.COLOR_BGR2LAB,
    ("lab", "bgr"): cv2.COLOR_LAB2BGR,
    ("bgra", "bgr"): cv2.COLOR_BGRA2BGR,
    ("rgba", "rgb"): cv2.COLOR_RGBA2RGB,
}


def convert_color(image: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Convert image between common color spaces (case-insensitive)."""
    validate_image(image)
    s, d = src.lower(), dst.lower()
    if s == d:
        return image.copy()
    key = (s, d)
    if key not in _CONVERSION_CODES:
        raise ValueError(f"Unsupported color conversion: {src!r} -> {dst!r}")
    return cv2.cvtColor(image, _CONVERSION_CODES[key])


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return convert_color(image, "bgr", "rgb")


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    return convert_color(image, "rgb", "bgr")


def bgr_to_hsv(image: np.ndarray) -> np.ndarray:
    return convert_color(image, "bgr", "hsv")


def bgr_to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        validate_image(image)
        return image.copy()
    return convert_color(image, "bgr", "gray")


def bgr_to_lab(image: np.ndarray) -> np.ndarray:
    return convert_color(image, "bgr", "lab")


def adjust_brightness_contrast(
    image: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> np.ndarray:
    """Scale contrast (`alpha`) and shift brightness (`beta`)."""
    validate_image(image)
    return cv2.convertScaleAbs(image, alpha=float(alpha), beta=float(beta))


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to an 8-bit image (`gamma > 0`)."""
    validate_image(image)
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    inv = 1.0 / float(gamma)
    lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def hsv_mask(
    hsv_image: np.ndarray,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> np.ndarray:
    """Create a binary mask from an HSV image and inclusive lower/upper bounds."""
    validate_image(hsv_image, allow_grayscale=False)
    lo = np.array(lower, dtype=np.uint8)
    hi = np.array(upper, dtype=np.uint8)
    return cv2.inRange(hsv_image, lo, hi)
