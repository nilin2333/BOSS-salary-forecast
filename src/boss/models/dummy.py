"""B：朴素基线模型（任务 M5）。

按训练集正例率随机输出的 DummyClassifier；它在 PR-AUC 上的期望值等于正例率，
是模型必须越过的门槛。必须与 ML 模型同口径（同 Pipeline、同切分）对比。
"""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .registry import register


@register("dummy", kind="基线")
def make_dummy(seed: int = 42, params: dict[str, Any] | None = None) -> Pipeline:
    params = params or {}
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                DummyClassifier(
                    strategy=params.get("strategy", "stratified"),
                    random_state=seed,
                ),
            ),
        ]
    )