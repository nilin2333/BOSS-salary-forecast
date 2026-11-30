"""B：树模型（HistGradientBoostingRegressor，任务 M5 / X1）。

选 sklearn 自带 HistGradientBoosting 的理由：
- 无需额外依赖（pyproject 已有 scikit-learn）；
- shap 的 TreeExplainer 原生支持，贡献精确、无采样，加和严格成立（M6）；
- 处理 OneHot 后的稀疏/稠密输入稳定。
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .registry import register


@register("histgb", kind="树模型")
def make_histgb(seed: int = 42, params: dict[str, Any] | None = None) -> Pipeline:
    params = params or {}
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=int(params.get("max_iter", 300)),
                    learning_rate=float(params.get("learning_rate", 0.05)),
                    max_leaf_nodes=int(params.get("max_leaf_nodes", 31)),
                    l2_regularization=float(params.get("l2_regularization", 1.0)),
                    random_state=seed,
                ),
            ),
        ]
    )
