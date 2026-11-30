"""B：线性回归模型（岭回归，任务 M5 / X1）。"""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .registry import register, require_param


@register("ridge", kind="线性")
def make_ridge(seed: int, params: dict[str, Any]) -> Pipeline:
    alpha = float(require_param("ridge", params, "alpha"))
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", Ridge(alpha=alpha, random_state=seed)),
        ]
    )
