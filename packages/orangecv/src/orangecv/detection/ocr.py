# SPDX-License-Identifier: Apache-2.0

"""Optional async OCR helper (restored & hardened from legacy b82fea50:detection_core.py).

Does NOT import easyocr unless caller instantiates or passes a reader.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def upscale_roi(roi: np.ndarray, *, target_min: int = 256) -> np.ndarray:
    """Upscale small ROIs so OCR readers receive sufficient pixel resolution."""
    if roi.size == 0:
        return roi
    h, w = roi.shape[:2]
    min_dim = min(h, w)
    if min_dim <= 0 or min_dim >= target_min:
        return roi
    scale = float(target_min) / float(min_dim)
    return cv2.resize(
        roi,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )


def _crop_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(box[0])))
    y1 = max(0, min(h, int(box[1])))
    x2 = max(0, min(w, int(box[2])))
    y2 = max(0, min(h, int(box[3])))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=frame.dtype)
    return frame[y1:y2, x1:x2].copy()


def process_ocr_sync(
    reader: Any,
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    upscale_to: int = 256,
) -> str:
    """Run synchronous OCR on a cropped bounding-box ROI."""
    roi = _crop_box(frame, box)
    if roi.size == 0:
        return ""
    roi = upscale_roi(roi, target_min=upscale_to)
    results = reader.readtext(roi)
    texts = [str(item[1]).strip() for item in results if len(item) >= 2 and str(item[1]).strip()]
    return " ".join(texts)


class AsyncOCRProcessor:
    """Thread-safe asynchronous OCR worker with bounded retries per track ID."""

    def __init__(
        self,
        reader: Any,
        *,
        max_retries: int = 3,
        upscale_to: int = 256,
    ) -> None:
        self.reader = reader
        self._max_retries = max(1, int(max_retries))
        self._upscale_to = int(upscale_to)
        self._lock = threading.Lock()
        self._results: dict[int, str] = {}
        self._pending: set[int] = set()
        self._attempts: dict[int, int] = {}
        self._threads: list[threading.Thread] = []
        self._closed = False

    def get_cached(self, track_id: int) -> str | None:
        with self._lock:
            return self._results.get(track_id)

    def is_pending(self, track_id: int) -> bool:
        with self._lock:
            return track_id in self._pending

    def is_exhausted(self, track_id: int) -> bool:
        with self._lock:
            return self._attempts.get(track_id, 0) >= self._max_retries

    def submit(self, track_id: int, frame: np.ndarray, box: tuple[int, int, int, int]) -> bool:
        with self._lock:
            if (
                self._closed
                or track_id in self._pending
                or track_id in self._results
                or self._attempts.get(track_id, 0) >= self._max_retries
            ):
                return False
            self._pending.add(track_id)
            self._attempts[track_id] = self._attempts.get(track_id, 0) + 1

        roi = _crop_box(frame, box)
        thread = threading.Thread(
            target=self._run,
            args=(track_id, roi),
            daemon=True,
            name=f"orangecv-ocr-{track_id}",
        )
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            self._threads.append(thread)
        thread.start()
        return True

    def _run(self, track_id: int, roi: np.ndarray) -> None:
        text = ""
        try:
            if roi.size > 0:
                scaled = upscale_roi(roi, target_min=self._upscale_to)
                raw = self.reader.readtext(scaled)
                parts = [str(item[1]).strip() for item in raw if len(item) >= 2]
                text = " ".join(p for p in parts if p)
        except Exception as exc:
            logger.debug("OCR failed for track %s: %s", track_id, exc)
        finally:
            with self._lock:
                self._pending.discard(track_id)
                if text:
                    self._results[track_id] = text

    def shutdown(self, timeout_sec: float = 2.0) -> None:
        with self._lock:
            self._closed = True
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=timeout_sec)
