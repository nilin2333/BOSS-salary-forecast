"""B：回归流水线的共享预处理器（任务 M5 / M6）。

设计约束：
- 每个特征一个独立 transformer，名字即原始特征名，方便解释层把 one-hot 列
  聚合回原始特征（见 ``original_feature_slices``）；
- 数值列透传，分类列 OneHotEncoder(handle_unknown="ignore")：推理时遇到训练集
  没见过的取值不会崩，只会全部编码为 0；
- 特征顺序与切片唯一真相在 ``boss.features.space``（解释层也能只依赖 features，
  不必 import 本模块）；本模块只**重导出**这些名字，保持既有调用方不变。
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from boss.features.space import (
    CATEGORICAL_FEATURES,
    FEATURE_ORDER,
    NUMERIC_FEATURES,
    original_feature_slices,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "FEATURE_ORDER",
    "NUMERIC_FEATURES",
    "build_preprocessor",
    "original_feature_slices",
]


def build_preprocessor() -> ColumnTransformer:
    """构造共享预处理器：数值透传 + 分类 OneHot，每个特征一个 transformer。"""

    transformers: list[tuple[str, str | OneHotEncoder, list[str]]] = [
        (name, "passthrough", [name]) for name in NUMERIC_FEATURES
    ]
    transformers.extend(
        (
            name,
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            [name],
        )
        for name in CATEGORICAL_FEATURES
    )
    return ColumnTransformer(transformers=transformers, remainder="drop")
