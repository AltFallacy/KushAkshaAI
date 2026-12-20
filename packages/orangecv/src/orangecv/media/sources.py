# SPDX-License-Identifier: Apache-2.0

"""Unified FrameSource protocol for image folders and video files with LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from ..core.io import SUPPORTED_IMAGE_EXTENSIONS, read_image
from ..core.types import FrameMeta


def list_image_files(folder: str | Path) -> list[Path]:
    """Return sorted list of supported image files inside a directory."""
    root = Path(folder)
    if not root.is_dir():
        return []
    files = [
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(files)


def is_frame_folder(path: str | Path) -> bool:
    """Return True if path is a directory containing supported image files."""
    return bool(list_image_files(path))


@runtime_checkable
class FrameSource(Protocol):
    """Protocol abstracting image folders and video streams."""

    def __len__(self) -> int: ...
    def get_frame(self, index: int) -> np.ndarray: ...
    def get_meta(self, index: int) -> FrameMeta: ...
    def close(self) -> None: ...


class ImageFolderSource:
    """Random-access frame source over a directory of sorted images."""

    def __init__(self, folder: str | Path, *, cache_size: int = 16) -> None:
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Image folder does not exist: {self.folder}")
        self.paths = list_image_files(self.folder)
        if not self.paths:
            raise ValueError(f"No supported image files found in: {self.folder}")
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.paths)

    def get_frame(self, index: int) -> np.ndarray:
        if index < 0 or index >= len(self.paths):
            raise IndexError(f"Frame index {index} out of range (0..{len(self.paths) - 1})")
        if self._cache_size > 0 and index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index].copy()
        img = read_image(self.paths[index])
        if self._cache_size > 0:
            self._cache[index] = img
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return img.copy()
        return img

    def get_meta(self, index: int) -> FrameMeta:
        if index < 0 or index >= len(self.paths):
            raise IndexError(f"Frame index {index} out of range (0..{len(self.paths) - 1})")
        path = self.paths[index]
        img = self.get_frame(index)
        h, w = img.shape[:2]
        return FrameMeta(
            frame_id=path.stem,
            index=index,
            width=int(w),
            height=int(h),
            source_path=str(path),
        )

    def close(self) -> None:
        self._cache.clear()


class VideoSource:
    """Random-access frame source over an OpenCV VideoCapture stream."""

    def __init__(self, video_path: str | Path, *, cache_size: int = 8) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file does not exist: {self.video_path}")
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise OSError(f"Could not open video file: {self.video_path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.frame_count = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @property
    def duration_ms(self) -> float:
        return (self.frame_count / self.fps * 1000.0) if self.fps > 0 else 0.0

    def __len__(self) -> int:
        return self.frame_count

    def get_frame(self, index: int) -> np.ndarray:
        if index < 0 or (self.frame_count > 0 and index >= self.frame_count):
            raise IndexError(f"Frame index {index} out of range (0..{self.frame_count - 1})")
        if self._cache_size > 0 and index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index].copy()
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise OSError(f"Failed to read frame {index} from {self.video_path}")
        if self._cache_size > 0:
            self._cache[index] = frame
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return frame.copy()
        return frame

    def get_meta(self, index: int) -> FrameMeta:
        ts_ms = (index / self.fps * 1000.0) if self.fps > 0 else 0.0
        return FrameMeta(
            frame_id=f"{self.video_path.stem}_f{index:06d}",
            index=index,
            width=self.width,
            height=self.height,
            source_path=str(self.video_path),
            timestamp_ms=ts_ms,
        )

    def close(self) -> None:
        self._cache.clear()
        if self._cap.isOpened():
            self._cap.release()


class SingleImageSource:
    """FrameSource wrapper around a single image file."""

    def __init__(self, image_path: str | Path) -> None:
        self.image_path = Path(image_path)
        if not self.image_path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {self.image_path}")
        self._img = read_image(self.image_path)

    def __len__(self) -> int:
        return 1

    def get_frame(self, index: int) -> np.ndarray:
        if index != 0:
            raise IndexError(f"Frame index {index} out of range (0..0)")
        return self._img.copy()

    def get_meta(self, index: int) -> FrameMeta:
        if index != 0:
            raise IndexError(f"Frame index {index} out of range (0..0)")
        h, w = self._img.shape[:2]
        return FrameMeta(
            frame_id=self.image_path.stem,
            index=0,
            width=int(w),
            height=int(h),
            source_path=str(self.image_path),
        )

    def close(self) -> None:
        pass


def open_media_source(path: str | Path) -> FrameSource:
    """Open an image folder, single image file, or video file as a FrameSource."""
    target = Path(path)
    if target.is_dir() and is_frame_folder(target):
        return ImageFolderSource(target)
    if target.is_file() and target.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
        return SingleImageSource(target)
    return VideoSource(target)
