"""B：评估模块（任务 M5）。"""

from __future__ import annotations

from .decision import PointDecision, decide
from .metrics import compute_metrics, compute_slice_metrics

__all__ = [
    "PointDecision",
    "compute_metrics",
    "compute_slice_metrics",
    "decide",
]
