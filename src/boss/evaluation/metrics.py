"""B：回归指标计算（任务 M5）。

主指标 MAE（元/月），辅 RMSE + R²；另按 features.yaml 的 slices 段算切片指标
（供 D 的门禁 slice_gap_max 使用）。纯函数，无 IO，便于单元测试。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

#: 指标名 → sklearn 函数；primary 从 base.yaml 读取，按名字取用
_METRIC_FUNCTIONS: dict[str, Any] = {
    "mae": mean_absolute_error,
    "rmse": root_mean_squared_error,
    "r2": r2_score,
}


def _safe_float(fn: Any, *args: Any, **kwargs: Any) -> float:
    """样本过少等退化情形可能让指标抛 ValueError；记 NaN 而不是崩。"""

    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return float("nan")


def compute_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """整体回归指标：mae / rmse / r2（单位：元/月，R² 无量纲）。"""

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": _safe_float(mean_absolute_error, y_true_arr, y_pred_arr),
        "rmse": _safe_float(root_mean_squared_error, y_true_arr, y_pred_arr),
        "r2": _safe_float(r2_score, y_true_arr, y_pred_arr),
    }


def compute_slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    slices: Mapping[str, Mapping[str, Any]],
    source_to_built: Mapping[str, str],
    primary: str,
    min_rows: int = 30,
) -> dict[str, Any]:
    """按 features.yaml 的 slices 算每组的样本数 / 目标均值 / 主指标（MAE）。

    slices 的 source 是原始列名（如「地区」），通过 source_to_built 映射到
    build_features 产出的列（如 city），再按 groups 把取值归组。
    样本数 < min_rows 的组跳过（避免切片噪声）。
    """

    if primary not in _METRIC_FUNCTIONS:
        raise KeyError(f"未知主指标 {primary!r}；已支持 {sorted(_METRIC_FUNCTIONS)}")

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    out: dict[str, Any] = {}
    for slice_name, spec in slices.items():
        source = str(spec["source"])
        built_col = source_to_built[source]
        groups: Mapping[str, list[str]] = spec.get("groups", {}) or {}
        value_to_group: dict[str, str] = {}
        for group, values in groups.items():
            for value in values:
                value_to_group[str(value)] = str(group)
        row_group = df[built_col].astype(str).map(value_to_group).fillna("其他")
        per_group: dict[str, dict[str, float]] = {}
        for group in sorted(set(row_group)):
            mask = (row_group == group).to_numpy()
            rows = int(mask.sum())
            if rows < min_rows:
                continue
            yt = y_true_arr[mask]
            yp = y_pred_arr[mask]
            per_group[group] = {
                "rows": rows,
                "target_mean": round(float(yt.mean()), 6),
                primary: _safe_float(_METRIC_FUNCTIONS[primary], yt, yp),
            }
        out[slice_name] = {"column": built_col, "groups": per_group}
    return out
