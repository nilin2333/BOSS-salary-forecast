"""B：单条 / 多条 SHAP 解释（任务 M6）。

接口契约（分工 2.1）：``explain.one(model, row) -> {expected_value, contributions}``。
- ``model`` 是已加载的 sklearn Pipeline（含预处理器 + 模型），由调用方传入；
  本模块不 ``import boss.models``（遵守分层契约），只读取 model 对象的内部步骤。
- ``row`` 是 ``build_features`` 之后的 DataFrame（一行或多行）。
- 贡献在 **预测月薪上限（元/月）** 空间，单位写入返回值；加和严格成立：
  ``expected_value + Σ贡献 == pipeline.predict(row)``。

实现要点：
- 在预处理器的**编码空间**用 TreeSHAP / LinearExplainer 算贡献，再把 one-hot 列
  聚合回原始特征（见 models/preprocess.original_feature_slices）。
- 树模型用 ``shap.TreeExplainer``（精确、无采样）；线性用 ``LinearExplainer``；
  其余（如 DummyRegressor）贡献为 0、基准值为常数预测。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from boss.features.names import readable_name
from boss.features.space import FEATURE_ORDER, original_feature_slices

#: 贡献所在的输出空间（回归 = 预测月薪上限，元/月）
CONTRIBUTION_UNIT = "cny_per_month"

_TREE_ESTIMATORS: tuple[type[BaseEstimator], ...] = (
    HistGradientBoostingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
    DecisionTreeRegressor,
)
_LINEAR_ESTIMATORS: tuple[type[BaseEstimator], ...] = (
    LinearRegression,
    Ridge,
)


def _inner_model(model: Pipeline) -> BaseEstimator:
    return model.named_steps["model"]


def _preprocessor(model: Pipeline) -> Any:
    return model.named_steps["preprocess"]


def _as_dataframe(row: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(row, pd.DataFrame):
        return row
    return row.to_frame().T


def _raw_shap(
    model: Pipeline,
    x: pd.DataFrame,
    background: pd.DataFrame,
) -> tuple[float, np.ndarray, list[str]]:
    """返回 (expected_value, values[n, n_features], feature_names)，值在原始特征空间。"""

    inner = _inner_model(model)
    pre = _preprocessor(model)
    z_background = pre.transform(background)
    z = pre.transform(x)
    slices = original_feature_slices(pre)

    n_rows = len(x)
    n_features = len(FEATURE_ORDER)

    if isinstance(inner, _TREE_ESTIMATORS):
        # TreeSHAP 精确、无需采样：不传 masker，sag 内部按模型预测路径算
        # expected_value，加和严格成立（传 masker 会改基准值，反而破坏加和性）。
        explainer = shap.TreeExplainer(inner)
        shap_values = np.asarray(explainer.shap_values(z))
        expected = explainer.expected_value
    elif isinstance(inner, _LINEAR_ESTIMATORS):
        # sag 用 Independent masker，max_samples 显式给全量背景行数：
        # shap 默认上限 100 会悄悄降采样，导致报告写「200 条背景」但实际只用 100 条。
        linear_masker = shap.maskers.Independent(
            np.asarray(
                z_background.toarray() if hasattr(z_background, "toarray") else z_background
            ),
            max_samples=int(z_background.shape[0]),
        )
        explainer = shap.LinearExplainer(inner, linear_masker)
        shap_values = np.asarray(explainer.shap_values(z))
        expected = explainer.expected_value
    elif isinstance(inner, DummyRegressor):
        # 基线常数模型：贡献全 0，基准值 = 模型常数预测（训练集目标中位数）
        expected_value = float(inner.predict(z[:1])[0])
        return expected_value, np.zeros((n_rows, n_features)), list(FEATURE_ORDER)
    else:
        raise TypeError(f"暂不支持解释 {type(inner).__name__}；请在前面的模型类型元组里登记")

    shap_values = shap_values.reshape(n_rows, -1)

    expected_arr = np.atleast_1d(expected)
    expected_value = float(expected_arr[0]) if expected_arr.size >= 1 else 0.0

    # 聚合编码空间 → 原始特征：同一原始特征的 one-hot 列贡献相加
    values = np.zeros((n_rows, n_features))
    for j, feature in enumerate(FEATURE_ORDER):
        columns = slices.get(feature, [])
        if columns:
            values[:, j] = shap_values[:, columns].sum(axis=1)
    return expected_value, values, list(FEATURE_ORDER)


def explain_one(
    model: Pipeline,
    row: pd.DataFrame | pd.Series,
    background: pd.DataFrame | None = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """对一条或多条输入给出 SHAP 归因。

    返回：
      {expected_value, contributions, feature_names, readable_names, unit}
    单条输入时 contributions 是 {特征: 贡献}；多条时是该字典的列表。
    """

    if background is None:
        raise ValueError("explain_one 需要 background（训练集随机采样），不能为 None")
    x = _as_dataframe(row)
    expected_value, values, names = _raw_shap(model, x, background)
    rnames = [readable_name(name) for name in names]

    contributions: dict[str, float] | list[dict[str, float]]
    if len(x) == 1:
        contributions = {names[j]: float(values[0, j]) for j in range(len(names))}
    else:
        contributions = [
            {names[j]: float(values[i, j]) for j in range(len(names))} for i in range(len(x))
        ]
    return {
        "expected_value": float(expected_value),
        "contributions": contributions,
        "feature_names": names,
        "readable_names": rnames,
        "unit": CONTRIBUTION_UNIT,
        "n_rows": len(x),
    }


def _raw_prediction(model: Pipeline, x: pd.DataFrame) -> float:
    """模型对单行的原始输出：预测月薪上限（元/月）。"""

    return float(model.predict(x)[0])


def verify_additivity(
    model: Pipeline,
    row: pd.DataFrame | pd.Series,
    background: pd.DataFrame,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """检验 expected_value + Σ贡献 == 模型预测月薪上限，用于单元测试。"""

    x = _as_dataframe(row)
    expected_value, values, _ = _raw_shap(model, x, background)
    raw = _raw_prediction(model, x)
    reconstructed = expected_value + float(values[0].sum())
    diff = abs(raw - reconstructed)
    return {
        "expected_value": expected_value,
        "reconstructed": reconstructed,
        "raw": raw,
        "diff": diff,
        "tolerance": tolerance,
        "ok": bool(diff <= tolerance),
    }
