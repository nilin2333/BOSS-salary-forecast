"""B：模型共用的预处理器（任务 M5 / X1）。

设计约束（来自经验：训练↔推理特征工件必须强一致）：
- ``build_features``（A）产出固定 12 列；这里只负责把它们送进 Pipeline。
- 分类列用 ``OneHotEncoder(handle_unknown="ignore")`` —— 词表随 Pipeline 保存，
  推理时复用，禁止在推理侧重建编码器。
- 数值列 ``passthrough`` 不缩放（树模型不需要；线性模型系数量级差异由正则控制，
  且缩放会引入「训练集统计量」工件，保持最简更易复现）。
- ``original_feature_slices`` 把编码后的列索引映射回原始特征，供 SHAP 聚合 one-hot 贡献。
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

#: 数值特征（build_features 产出，顺序固定）
NUMERIC_FEATURES: tuple[str, ...] = (
    "title_len",
    "is_senior",
    "is_architect",
    "is_intern",
    "is_urgent",
    "skill_count",
    "benefit_count",
)

#: 分类特征（build_features 产出，顺序固定）
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "city",
    "company_type",
    "company_size",
    "experience",
    "education",
)

#: Pipeline 输入的特征顺序（必须与 features/build.py 的 MODEL_COLUMNS 逐列一致；
#: 测试会守住这条，防止 SHAP 贡献顺序与规范特征漂移）
FEATURE_ORDER: tuple[str, ...] = (
    "title_len",
    "is_senior",
    "is_architect",
    "is_intern",
    "is_urgent",
    "city",
    "company_type",
    "company_size",
    "experience",
    "education",
    "skill_count",
    "benefit_count",
)


def build_preprocessor() -> ColumnTransformer:
    """构造与模型绑定的预处理器；每个模型工厂各自调用，保证同构。"""

    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
    )


def original_feature_slices(pre: ColumnTransformer) -> dict[str, list[int]]:
    """编码后列索引 → 原始特征。

    ColumnTransformer.get_feature_names_out() 的命名：
      数值列 -> ``num__<原始名>``
      分类列 -> ``cat__<原始名>_<取值>``
    返回 {原始特征: [编码列索引, ...]}，键顺序与 FEATURE_ORDER 一致。
    """

    names = list(pre.get_feature_names_out())
    out: dict[str, list[int]] = {feature: [] for feature in FEATURE_ORDER}
    for index, name in enumerate(names):
        if name.startswith("num__"):
            out[name[len("num__"):]].append(index)
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            for feature in CATEGORICAL_FEATURES:
                if rest == feature or rest.startswith(feature + "_"):
                    out[feature].append(index)
                    break
    return out
