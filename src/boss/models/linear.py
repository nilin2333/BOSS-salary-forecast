"""B：线性模型（逻辑回归，任务 M5 / X1）。"""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .registry import register


@register("logistic", kind="线性")
def make_logistic(seed: int = 42, params: dict[str, Any] | None = None) -> Pipeline:
    params = params or {}
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=int(params.get("max_iter", 1000)),
                    C=float(params.get("C", 1.0)),
                    random_state=seed,
                ),
            ),
        ]
    )