# SPDX-License-Identifier: Apache-2.0

"""Pure OpenCV/OrangeCV pipeline stage definitions (zero Qt, zero PyTorch)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.color import adjust_brightness_contrast, apply_gamma, bgr_to_gray
from ..core.image_ops import (
    adaptive_threshold,
    bilateral_filter,
    blur,
    canny_edges,
    flip,
    gaussian_blur,
    median_blur,
    morphology,
    resize,
    sobel_edges,
    threshold,
)


@dataclass(frozen=True, slots=True)
class PipelineParam:
    name: str
    label: str
    kind: str  # "int" | "float" | "choice"
    default: Any
    minimum: float = 0.0
    maximum: float = 500.0
    step: float = 1.0
    choices: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineStageSpec:
    op_id: str
    display_name: str
    params: tuple[PipelineParam, ...]
    fn: Callable[..., np.ndarray]
    code_template: str


@dataclass(slots=True)
class PipelineStage:
    op_id: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


def _op_resize(img: np.ndarray, *, width: int = 640, height: int = 480) -> np.ndarray:
    return resize(img, width, height)


def _op_gray(img: np.ndarray) -> np.ndarray:
    return bgr_to_gray(img)


def _op_blur(img: np.ndarray, *, ksize: int = 5) -> np.ndarray:
    return blur(img, ksize=ksize)


def _op_gaussian(img: np.ndarray, *, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    k = int(ksize) | 1
    return gaussian_blur(img, ksize=k, sigma=sigma)


def _op_median(img: np.ndarray, *, ksize: int = 5) -> np.ndarray:
    k = int(ksize) | 1
    return median_blur(img, ksize=k)


def _op_bilateral(
    img: np.ndarray, *, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0
) -> np.ndarray:
    return bilateral_filter(img, d=d, sigma_color=sigma_color, sigma_space=sigma_space)


def _op_threshold(img: np.ndarray, *, thresh: float = 127.0) -> np.ndarray:
    return threshold(img, thresh=thresh)


def _op_adaptive_threshold(img: np.ndarray, *, block_size: int = 11, c: float = 2.0) -> np.ndarray:
    k = max(3, int(block_size) | 1)
    return adaptive_threshold(img, block_size=k, c=c)


def _op_morphology(
    img: np.ndarray, *, operation: str = "open", ksize: int = 5, iterations: int = 1
) -> np.ndarray:
    return morphology(img, operation=operation, ksize=ksize, iterations=iterations)


def _op_canny(
    img: np.ndarray, *, low_threshold: float = 50.0, high_threshold: float = 150.0
) -> np.ndarray:
    return canny_edges(img, low_threshold=low_threshold, high_threshold=high_threshold)


def _op_sobel(img: np.ndarray, *, ksize: int = 3) -> np.ndarray:
    k = max(1, int(ksize) | 1)
    return sobel_edges(img, ksize=k)


def _op_brightness_contrast(
    img: np.ndarray, *, alpha: float = 1.0, beta: float = 0.0
) -> np.ndarray:
    return adjust_brightness_contrast(img, alpha=alpha, beta=beta)


def _op_gamma(img: np.ndarray, *, gamma: float = 1.0) -> np.ndarray:
    return apply_gamma(img, gamma=gamma)


def _op_flip(img: np.ndarray, *, mode: str = "horizontal") -> np.ndarray:
    return flip(img, mode=mode)


BUILTIN_STAGES: dict[str, PipelineStageSpec] = {
    "gaussian_blur": PipelineStageSpec(
        "gaussian_blur",
        "Gaussian Blur",
        (
            PipelineParam("ksize", "Kernel (odd)", "int", 5, 1, 51, 2),
            PipelineParam("sigma", "Sigma", "float", 0.0, 0.0, 25.0, 0.5),
        ),
        _op_gaussian,
        "img = ocv.gaussian_blur(img, ksize={ksize} | 1, sigma={sigma})",
    ),
    "median_blur": PipelineStageSpec(
        "median_blur",
        "Median Blur",
        (PipelineParam("ksize", "Kernel (odd)", "int", 5, 1, 51, 2),),
        _op_median,
        "img = ocv.median_blur(img, ksize={ksize} | 1)",
    ),
    "bilateral_filter": PipelineStageSpec(
        "bilateral_filter",
        "Bilateral Filter",
        (
            PipelineParam("d", "Diameter", "int", 9, 1, 35, 2),
            PipelineParam("sigma_color", "Sigma Color", "float", 75.0, 1.0, 250.0, 5.0),
            PipelineParam("sigma_space", "Sigma Space", "float", 75.0, 1.0, 250.0, 5.0),
        ),
        _op_bilateral,
        (
            "img = ocv.bilateral_filter("
            "img, d={d}, sigma_color={sigma_color}, sigma_space={sigma_space})"
        ),
    ),
    "blur": PipelineStageSpec(
        "blur",
        "Box Blur",
        (PipelineParam("ksize", "Kernel", "int", 5, 1, 51, 1),),
        _op_blur,
        "img = ocv.blur(img, ksize={ksize})",
    ),
    "bgr_to_gray": PipelineStageSpec(
        "bgr_to_gray",
        "Grayscale",
        (),
        _op_gray,
        "img = ocv.bgr_to_gray(img)",
    ),
    "canny_edges": PipelineStageSpec(
        "canny_edges",
        "Canny Edges",
        (
            PipelineParam("low_threshold", "Low", "float", 50.0, 0.0, 500.0, 5.0),
            PipelineParam("high_threshold", "High", "float", 150.0, 0.0, 500.0, 5.0),
        ),
        _op_canny,
        (
            "img = ocv.canny_edges("
            "img, low_threshold={low_threshold}, high_threshold={high_threshold})"
        ),
    ),
    "sobel_edges": PipelineStageSpec(
        "sobel_edges",
        "Sobel Magnitude",
        (PipelineParam("ksize", "Kernel (odd)", "int", 3, 1, 7, 2),),
        _op_sobel,
        "img = ocv.sobel_edges(img, ksize={ksize} | 1)",
    ),
    "threshold": PipelineStageSpec(
        "threshold",
        "Binary Threshold",
        (PipelineParam("thresh", "Threshold", "float", 127.0, 0.0, 255.0, 1.0),),
        _op_threshold,
        "img = ocv.threshold(img, thresh={thresh})",
    ),
    "adaptive_threshold": PipelineStageSpec(
        "adaptive_threshold",
        "Adaptive Threshold",
        (
            PipelineParam("block_size", "Block (odd)", "int", 11, 3, 99, 2),
            PipelineParam("c", "C Offset", "float", 2.0, -50.0, 50.0, 1.0),
        ),
        _op_adaptive_threshold,
        "img = ocv.adaptive_threshold(img, block_size=max(3, {block_size} | 1), c={c})",
    ),
    "morphology": PipelineStageSpec(
        "morphology",
        "Morphology",
        (
            PipelineParam(
                "operation",
                "Operation",
                "choice",
                "open",
                choices=("erode", "dilate", "open", "close", "gradient", "tophat", "blackhat"),
            ),
            PipelineParam("ksize", "Kernel", "int", 5, 1, 51, 2),
            PipelineParam("iterations", "Iterations", "int", 1, 1, 10, 1),
        ),
        _op_morphology,
        (
            "img = ocv.morphology("
            "img, operation={operation!r}, ksize={ksize}, iterations={iterations})"
        ),
    ),
    "adjust_brightness_contrast": PipelineStageSpec(
        "adjust_brightness_contrast",
        "Brightness & Contrast",
        (
            PipelineParam("alpha", "Contrast (alpha)", "float", 1.1, 0.1, 3.0, 0.1),
            PipelineParam("beta", "Brightness (beta)", "float", 15.0, -100.0, 100.0, 5.0),
        ),
        _op_brightness_contrast,
        "img = ocv.adjust_brightness_contrast(img, alpha={alpha}, beta={beta})",
    ),
    "apply_gamma": PipelineStageSpec(
        "apply_gamma",
        "Gamma Correction",
        (PipelineParam("gamma", "Gamma", "float", 1.2, 0.1, 5.0, 0.1),),
        _op_gamma,
        "img = ocv.apply_gamma(img, gamma={gamma})",
    ),
    "flip": PipelineStageSpec(
        "flip",
        "Flip",
        (
            PipelineParam(
                "mode", "Mode", "choice", "horizontal", choices=("horizontal", "vertical", "both")
            ),
        ),
        _op_flip,
        "img = ocv.flip(img, mode={mode!r})",
    ),
    "resize": PipelineStageSpec(
        "resize",
        "Resize",
        (
            PipelineParam("width", "Width", "int", 640, 16, 4096, 16),
            PipelineParam("height", "Height", "int", 480, 16, 4096, 16),
        ),
        _op_resize,
        "img = ocv.resize(img, width={width}, height={height})",
    ),
}
