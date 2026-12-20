# SPDX-License-Identifier: Apache-2.0

"""Context-managed OpenCV video writer."""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

import cv2
import numpy as np


class VideoWriterContext:
    """Safe wrapper around cv2.VideoWriter with automatic resource release."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        *,
        fps: float = 30.0,
        fourcc: str = "mp4v",
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("width, height, and fps must be positive")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        code = cv2.VideoWriter_fourcc(*fourcc)  # type: ignore[attr-defined]
        self._writer = cv2.VideoWriter(
            str(self.output_path), code, float(fps), (self.width, self.height)
        )
        if not self._writer.isOpened():
            raise OSError(f"Failed to open video writer for: {self.output_path}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            raise ValueError(
                f"Frame size {(frame.shape[1], frame.shape[0])} does not match "
                f"writer size {(self.width, self.height)}"
            )
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> VideoWriterContext:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.close()
