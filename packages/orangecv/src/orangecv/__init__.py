# SPDX-License-Identifier: Apache-2.0

"""OrangeCV — standalone, toolkit-agnostic computer vision library.

Usage:
    import orangecv as ocv

This package MUST NOT import PySide6, PyQt5, PyQt6, pygame, or require
deep learning frameworks (PyTorch, Ultralytics, SAM 3, EasyOCR) for core ops.
"""

from . import (
    annotation,
    core,
    datasets,
    detection,
    evaluation,
    features,
    media,
    models,
    pipeline,
    stereo,
    training,
)
from .core.color import (
    adjust_brightness_contrast,
    apply_gamma,
    bgr_to_gray,
    bgr_to_hsv,
    bgr_to_lab,
    bgr_to_rgb,
    convert_color,
    hsv_mask,
    rgb_to_bgr,
)
from .core.drawing import (
    draw_bbox,
    draw_circle,
    draw_keypoints,
    draw_line,
    draw_mask_overlay,
    draw_polygon,
    draw_text,
)
from .core.geometry import (
    CameraExtrinsics,
    CameraIntrinsics,
    compute_iou,
    mask_to_bbox,
    mask_to_polygons,
    polygon_area,
    polygon_simplify,
    transform_points,
)
from .core.image_ops import (
    adaptive_threshold,
    bilateral_filter,
    blur,
    canny_edges,
    crop,
    flip,
    gaussian_blur,
    letterbox,
    median_blur,
    morphology,
    resize,
    rotate,
    sobel_edges,
    threshold,
)
from .core.io import ImageMetadata, get_image_metadata, read_image, validate_image, write_image

__version__ = "0.1.0"

__all__ = [
    "CameraExtrinsics",
    "CameraIntrinsics",
    "ImageMetadata",
    "__version__",
    "adaptive_threshold",
    "adjust_brightness_contrast",
    "annotation",
    "apply_gamma",
    "bgr_to_gray",
    "bgr_to_hsv",
    "bgr_to_lab",
    "bgr_to_rgb",
    "bilateral_filter",
    "blur",
    "canny_edges",
    "compute_iou",
    "convert_color",
    "core",
    "crop",
    "datasets",
    "detection",
    "draw_bbox",
    "draw_circle",
    "draw_keypoints",
    "draw_line",
    "draw_mask_overlay",
    "draw_polygon",
    "draw_text",
    "evaluation",
    "features",
    "flip",
    "gaussian_blur",
    "get_image_metadata",
    "hsv_mask",
    "letterbox",
    "mask_to_bbox",
    "mask_to_polygons",
    "media",
    "median_blur",
    "models",
    "morphology",
    "pipeline",
    "polygon_area",
    "polygon_simplify",
    "read_image",
    "resize",
    "rgb_to_bgr",
    "rotate",
    "sobel_edges",
    "stereo",
    "threshold",
    "training",
    "transform_points",
    "validate_image",
    "write_image",
]
