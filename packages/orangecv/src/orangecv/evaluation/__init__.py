# SPDX-License-Identifier: Apache-2.0

"""Headless perception evaluation, temporal stability, failure logging, and export."""

from .export import export_results
from .failure_log import FailureEvent, FailureLogger
from .matching import MatchResult, match_predictions_to_gt
from .metrics import (
    accumulate_class_metrics,
    accumulate_overall_metrics,
    accumulate_size_metrics,
    build_per_class_frame_metrics,
    build_per_size_frame_metrics,
    categorize_by_size,
    compute_frame_metrics,
    filter_predictions_by_conf,
)
from .runner import EvaluationConfig, EvaluationReport, evaluate_sequence
from .temporal import ObjectTracker, TemporalObjectMetrics
from .visualize import draw_eval_frame

__all__ = [
    "EvaluationConfig",
    "EvaluationReport",
    "FailureEvent",
    "FailureLogger",
    "MatchResult",
    "ObjectTracker",
    "TemporalObjectMetrics",
    "accumulate_class_metrics",
    "accumulate_overall_metrics",
    "accumulate_size_metrics",
    "build_per_class_frame_metrics",
    "build_per_size_frame_metrics",
    "categorize_by_size",
    "compute_frame_metrics",
    "draw_eval_frame",
    "evaluate_sequence",
    "export_results",
    "filter_predictions_by_conf",
    "match_predictions_to_gt",
]
