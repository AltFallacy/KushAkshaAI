"""Environment smoke tests verifying clean PySide6 + headless OpenCV coexistence."""

import importlib.metadata as md

import cv2
import numpy as np
from PySide6.QtGui import QImage


def test_excluded_packages_are_not_installed() -> None:
    for pkg in ("pygame", "PyQt5", "PyQt6", "opencv-python", "opencv-contrib-python"):
        try:
            version = md.version(pkg)
        except md.PackageNotFoundError:
            continue
        raise AssertionError(
            f"Excluded package {pkg} ({version}) must not be installed in IDE venv"
        )


def test_pyside6_and_opencv_headless_coexist(qtbot) -> None:
    img_bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    img_bgr[:, :] = (10, 120, 240)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    assert not qimg.isNull()
    assert qimg.width() == 48
    assert qimg.height() == 32
    assert qimg.pixelColor(0, 0).red() == 240
    assert qtbot is not None
