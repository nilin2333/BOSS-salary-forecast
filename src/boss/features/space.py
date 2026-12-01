"""B：特征空间与编码列切片的唯一实现（任务 M5 / M6）。

模型输入列的**顺序**来自 A 的 ``boss.features.build.MODEL_COLUMNS``（唯一真相），
本模块只做两件事：

1. 重导出 ``FEATURE_ORDER``，并给出「数值 / 分类」划分，供 ``models.preprocess``
   构造 ``ColumnTransformer``；
2. ``original_feature_slices`` 把训练好的预处理器输出列切成
   ``{原始特征: 编码空间列下标}``，供解释层把 one-hot 的贡献聚合回原始特征。

为什么不在导入时读 ``features.yaml``：模块导入不应做文件 IO；YAML 与代码是否一致由
``tests/unit/test_metrics.py`` 断言 ``FEATURE_ORDER == MODEL_COLUMNS`` 来守。
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer

from boss.features.build import MODEL_COLUMNS

#: 模型输入列的固定顺序（与 features.yaml 的 model_features 逐列一致）
FEATURE_ORDER: tuple[str, ...] = tuple(MODEL_COLUMNS)

#: 需要 OneHotEncoder 的分类特征（其余按数值列透传）
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "title_type",
    "city",
    "company_type",
    "company_size",
    "experience",
    "education",
)

#: 数值特征：FEATURE_ORDER 中除分类列以外的全部列，顺序与 FEATURE_ORDER 一致
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    name for name in FEATURE_ORDER if name not in CATEGORICAL_FEATURES
)


def original_feature_slices(preprocessor: ColumnTransformer) -> dict[str, list[int]]:
    """返回 ``{原始特征: 编码空间列下标列表}``；预处理器必须已 fit。

    使用 sklearn 的 ``output_indices_``（fit 后由 ColumnTransformer 记录），
    因此 one-hot 的列宽变化（例如训练集城市个数不同）会自动跟随，不需要手算偏移。
    若预处理器列清单与 ``FEATURE_ORDER`` 对不上，直接报错而不是静默返回 0 贡献。
    """

    indices = getattr(preprocessor, "output_indices_", None)
    if not isinstance(indices, dict):
        raise ValueError(
            "original_feature_slices 需要已 fit 的 ColumnTransformer；"
            "请先对 Pipeline 调用 fit 再解释"
        )

    # remainder="drop" 时 sklearn 仍会列出 "remainder"（列区间为空），不属于模型输入
    slices = {
        str(name): list(range(span.start, span.stop))
        for name, span in indices.items()
        if str(name) != "remainder"
    }
    missing = [name for name in FEATURE_ORDER if name not in slices]
    extra = sorted(set(slices) - set(FEATURE_ORDER))
    if missing or extra:
        raise ValueError(
            "预处理器输入列与 FEATURE_ORDER 不一致："
            f"缺少 {missing}，多出 {extra}；请检查 build_preprocessor 与 features.yaml"
        )
    return slices
