"""B：朴素基线模型（任务 M5）。

DummyRegressor 用训练集目标的中位数（默认）做常数预测，是回归模型必须越过的门槛。
必须与 ML 模型同口径（同 Pipeline、同切分）对比。
"""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .registry import register, require_param


@register("dummy", kind="基线")
def make_dummy(seed: int, params: dict[str, Any]) -> Pipeline:
    del seed  # 统一工厂签名；常数预测没有随机性
    strategy = str(require_param("dummy", params, "strategy"))
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", DummyRegressor(strategy=strategy)),
        ]
    )
