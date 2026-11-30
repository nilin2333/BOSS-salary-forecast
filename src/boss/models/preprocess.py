"""B：回归流水线的共享预处理器（任务 M5 / M6）。

设计约束：
- 每个特征一个独立 transformer，名字即原始特征名，方便解释层把 one-hot 列
  聚合回原始特征（见 ``original_feature_slices``）；
- 数值列透传，分类列 OneHotEncoder(handle_unknown="ignore")：推理时遇到训练集
  没见过的取值不会崩，只会全部编码为 0；
- 特征顺序唯一真相是 ``boss.features.build.MODEL_COLUMNS``。
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from boss.features.build import MODEL_COLUMNS

#: 模型输入顺序（与 A 的 build_features 输出逐列一致）
FEATURE_ORDER: list[str] = list(MODEL_COLUMNS)

#: 数值列：原样透传（每列一个独立 transformer）
NUMERIC_FEATURES: tuple[str, ...] = (
    "title_len",
    "is_senior",
    "is_architect",
    "is_intern",
    "is_urgent",
    "skill_count",
    "benefit_count",
)

#: 分类列：OneHot 编码（每列一个独立 transformer）
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "city",
    "company_type",
    "company_size",
    "experience",
    "education",
)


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


def original_feature_slices(pre: ColumnTransformer) -> dict[str, list[int]]:
    """把编码空间的列索引按原始特征分组；索引顺序与 ``pre.transform`` 输出一致。

    输出列名形如 ``<transformer>__<column>``（passthrough）或
    ``<transformer>__<column>_<category>``（one-hot），前缀即原始特征名。
    """

    slices: dict[str, list[int]] = {feature: [] for feature in FEATURE_ORDER}
    for index, out_name in enumerate(pre.get_feature_names_out()):
        prefix = str(out_name).split("__", 1)[0]
        if prefix in slices:
            slices[prefix].append(index)
    missing = [feature for feature, columns in slices.items() if not columns]
    if missing:
        raise ValueError(f"预处理器输出缺少特征列：{missing}")
    return slices
