"""Verify that OrangeCV never imports any GUI toolkit or heavy DL framework."""

import subprocess
import sys

FORBIDDEN_MODULES = (
    "PySide6",
    "PyQt5",
    "PyQt6",
    "pygame",
    "shiboken6",
    "torch",
    "ultralytics",
    "easyocr",
    "tensorrt",
    "pynvml",
)


def test_orangecv_has_zero_gui_and_zero_dl_imports() -> None:
    code = (
        "import sys, orangecv, orangecv.core, orangecv.core.types, "
        "orangecv.features, orangecv.stereo, orangecv.media, "
        "orangecv.annotation, orangecv.detection, orangecv.datasets, "
        "orangecv.models, orangecv.evaluation, orangecv.pipeline, orangecv.training; "
        f"bad = [m for m in {FORBIDDEN_MODULES!r} "
        "if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, f'Forbidden imports detected: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
