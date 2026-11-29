"""B：单条 / 多条 SHAP 解释（任务 M6）。

接口契约（分工 2.1）：``explain.one(model, row) -> {expected_value, contributions}``。
- ``model`` 是已加载的 sklearn Pipeline（含预处理器 + 模型），由调用方传入；
  本模块不 ``import boss.models``（遵守分层契约），只读取 model 对象的内部步骤。
- ``row`` 是 ``build_features`` 之后的 DataFrame（一行或多行）。
- 贡献在 **log-odds**（对数几率）空间，单位写入返回值；不把对数几率当概率加减。

实现要点：
- 在预处理器的**编码空间**用 TreeSHAP / LinearExplainer 算贡献，再把 one-hot 列
  聚合回原始特征（见 models/preprocess.original_feature_slices）—— 加和严格保持：
  ``expected_value + Σ贡献 == pipeline.decision_function(row)``。
- 树模型用 ``shap.TreeExplainer``（精确、无采样）；线性用 ``LinearExplainer``；
  其余（如 Dummy）贡献为 0、基准值为常数原始输出。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from boss.features.names import readable_name
from boss.models.preprocess import FEATURE_ORDER, original_feature_slices

#: 贡献所在的输出空间（分类 = 对数几率 / log-odds）
CONTRIBUTION_UNIT = "log-odds"

_TREE_ESTIMATORS: tuple[type[BaseEstimator], ...] = (
    HistGradientBoostingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    DecisionTreeClassifier,
)
_LINEAR_ESTIMATORS: tuple[type[BaseEstimator], ...] = (
    LogisticRegression,
    LinearRegression,
    Ridge,
    SGDClassifier,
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
        explainer = shap.TreeExplainer(inner)
        shap_values = np.asarray(explainer.shap_values(z))
        expected = explainer.expected_value
    elif isinstance(inner, _LINEAR_ESTIMATORS):
        explainer = shap.LinearExplainer(inner, z_background)
        shap_values = np.asarray(explainer.shap_values(z))
        expected = explainer.expected_value
    else:
        # Dummy 等无 decision_function 的模型：贡献全 0，基准值 = 常数 log-odds
        prior = getattr(inner, "class_prior_", None)
        if prior is not None and len(prior) >= 2:
            p1 = float(np.asarray(prior).ravel()[-1])
        else:
            proba = np.asarray(inner.predict_proba(z[:1])).ravel()
            p1 = float(proba[-1]) if proba.size else 0.5
        if p1 <= 0.0:
            expected_value = -20.0
        elif p1 >= 1.0:
            expected_value = 20.0
        else:
            expected_value = float(np.log(p1 / (1.0 - p1)))
        return expected_value, np.zeros((n_rows, n_features)), list(FEATURE_ORDER)

    # 二分类可能返回 (n, n_enc, 2)，取正类（最后一列）
    if shap_values.ndim == 3:
        shap_values = shap_values[..., -1]
    shap_values = shap_values.reshape(n_rows, -1)

    expected_arr = np.atleast_1d(expected)
    expected_value = (
        float(expected_arr[-1]) if expected_arr.size > 1 else float(expected_arr[0])
    )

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
        raise ValueError("explain_one 需要 background（训练集分层采样），不能为 None")
    x = _as_dataframe(row)
    expected_value, values, names = _raw_shap(model, x, background)
    rnames = [readable_name(name) for name in names]

    contributions: dict[str, float] | list[dict[str, float]]
    if len(x) == 1:
        contributions = {names[j]: float(values[0, j]) for j in range(len(names))}
    else:
        contributions = [
            {names[j]: float(values[i, j]) for j in range(len(names))}
            for i in range(len(x))
        ]
    return {
        "expected_value": float(expected_value),
        "contributions": contributions,
        "feature_names": names,
        "readable_names": rnames,
        "unit": CONTRIBUTION_UNIT,
        "n_rows": len(x),
    }


def _raw_log_odds(model: Pipeline, x: pd.DataFrame) -> float:
    """取模型在 log-odds 空间的原始输出：优先 decision_function，否则 logit(predict_proba)。"""

    if hasattr(model, "decision_function"):
        return float(np.asarray(model.decision_function(x)).ravel()[0])
    proba = np.asarray(model.predict_proba(x)).ravel()
    p1 = float(proba[-1]) if proba.size >= 2 else float(proba[0])
    p1 = min(max(p1, 1e-12), 1 - 1e-12)
    return float(np.log(p1 / (1.0 - p1)))


def verify_additivity(
    model: Pipeline,
    row: pd.DataFrame | pd.Series,
    background: pd.DataFrame,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """检验 expected_value + Σ贡献 == 模型原始输出（log-odds），用于单元测试。"""

    x = _as_dataframe(row)
    expected_value, values, _ = _raw_shap(model, x, background)
    raw = _raw_log_odds(model, x)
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
