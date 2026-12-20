# SPDX-License-Identifier: Apache-2.0

"""Pipeline DAG/sequence executor with per-stage timing."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .nodes import BUILTIN_STAGES, PipelineStage


@dataclass(slots=True)
class StageTiming:
    op_id: str
    display_name: str
    elapsed_ms: float


@dataclass(slots=True)
class PipelineResult:
    output_image: np.ndarray
    timings: list[StageTiming] = field(default_factory=list)
    total_ms: float = 0.0


def run_pipeline(
    image_bgr: np.ndarray,
    stages: Sequence[PipelineStage],
) -> PipelineResult:
    """Execute enabled PipelineStage steps sequentially and record timings."""
    current = image_bgr.copy()
    timings: list[StageTiming] = []
    t0 = time.perf_counter()

    for stage in stages:
        if not stage.enabled:
            continue
        spec = BUILTIN_STAGES.get(stage.op_id)
        if spec is None:
            raise ValueError(f"Unknown pipeline stage: {stage.op_id!r}")
        kwargs = {p.name: stage.params.get(p.name, p.default) for p in spec.params}
        st_start = time.perf_counter()
        current = spec.fn(current, **kwargs)
        elapsed_ms = (time.perf_counter() - st_start) * 1000.0
        timings.append(
            StageTiming(op_id=spec.op_id, display_name=spec.display_name, elapsed_ms=elapsed_ms)
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    return PipelineResult(output_image=current, timings=timings, total_ms=total_ms)
