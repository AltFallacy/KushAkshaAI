# SPDX-License-Identifier: Apache-2.0

"""Image I/O, validation, and metadata utilities for OrangeCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Basic dimensions, channel layout, dtype, and optional file metadata."""

    width: int
    height: int
    channels: int
    dtype: str
    path: str | None = None
    file_size_bytes: int | None = None


def validate_image(image: np.ndarray, *, allow_grayscale: bool = True) -> np.ndarray:
    """Validate that input is a non-empty 2D or 3D NumPy image array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")
    if image.size == 0:
        raise ValueError("Image array is empty")
    if image.ndim == 2:
        if not allow_grayscale:
            raise ValueError("Expected a 3-channel color image, got 2D grayscale")
        return image
    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        return image
    raise ValueError(f"Unsupported image shape: {image.shape}")


def get_image_metadata(image: np.ndarray, *, path: str | Path | None = None) -> ImageMetadata:
    """Extract width, height, channels, dtype, and optional file size."""
    validate_image(image)
    h, w = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    path_str: str | None = None
    file_size: int | None = None
    if path is not None:
        p = Path(path)
        path_str = str(p)
        if p.is_file():
            file_size = p.stat().st_size
    return ImageMetadata(
        width=int(w),
        height=int(h),
        channels=channels,
        dtype=str(image.dtype),
        path=path_str,
        file_size_bytes=file_size,
    )


def read_image(
    path: str | Path,
    *,
    mode: str = "color",
) -> np.ndarray:
    """Read an image from disk with explicit error reporting.

    Args:
        path: Filesystem path to image.
        mode: One of ``"color"`` (BGR), ``"grayscale"``, or ``"unchanged"``.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")

    flags = {
        "color": cv2.IMREAD_COLOR,
        "grayscale": cv2.IMREAD_GRAYSCALE,
        "unchanged": cv2.IMREAD_UNCHANGED,
    }
    if mode not in flags:
        raise ValueError(f"Unsupported read mode {mode!r}; choose from {tuple(flags)}")

    img = cv2.imread(str(p), flags[mode])
    if img is None:
        raise OSError(f"Failed to decode image file: {p}")
    return img


def write_image(
    path: str | Path,
    image: np.ndarray,
    *,
    jpeg_quality: int = 95,
    png_compression: int = 3,
    create_dirs: bool = True,
) -> Path:
    """Write an image array to disk with extension-aware encoding parameters."""
    validate_image(image)
    p = Path(path)
    if create_dirs:
        p.parent.mkdir(parents=True, exist_ok=True)

    ext = p.suffix.lower()
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), max(0, min(100, int(jpeg_quality)))]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), max(0, min(9, int(png_compression)))]

    ok = cv2.imwrite(str(p), image, params)
    if not ok:
        raise OSError(f"Failed to write image to: {p}")
    return p
