"""B：指标计算（任务 M5）。

主指标 PR-AUC，辅 ROC-AUC + Brier，阈值下 precision/recall/F1；
另按 features.yaml 的 slices 段算切片指标（供 D 的门禁 slice_gap_max 使用）。
纯函数，无 IO，便于单元测试。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_float(fn: Any, *args: Any, **kwargs: Any) -> float:
    """单类/退化切片可能让指标抛 ValueError；记 NaN 而不是崩。"""

    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return float("nan")


def compute_metrics(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    y_pred: np.ndarray | list[int] | None = None,
) -> dict[str, float]:
    """整体指标：pr_auc / roc_auc / brier，若给了 y_pred 再加 precision/recall/f1。"""

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    out: dict[str, float] = {
        "pr_auc": _safe_float(average_precision_score, y_true_arr, y_score_arr),
        "roc_auc": _safe_float(roc_auc_score, y_true_arr, y_score_arr),
        "brier": _safe_float(brier_score_loss, y_true_arr, y_score_arr),
    }
    if y_pred is not None:
        y_pred_arr = np.asarray(y_pred)
        out.update(
            {
                "precision": _safe_float(precision_score, y_true_arr, y_pred_arr, zero_division=0),
                "recall": _safe_float(recall_score, y_true_arr, y_pred_arr, zero_division=0),
                "f1": _safe_float(f1_score, y_true_arr, y_pred_arr, zero_division=0),
            }
        )
    return out


def compute_slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    slices: Mapping[str, Mapping[str, Any]],
    source_to_built: Mapping[str, str],
    primary: str,
    min_rows: int = 30,
) -> dict[str, Any]:
    """按 features.yaml 的 slices 算每组的样本数 / 正例率 / 主指标。

    slices 的 source 是原始列名（如「地区」），通过 source_to_built 映射到
    build_features 产出的列（如 city），再按 groups 把取值归组。
    样本数 < min_rows 的组跳过（避免切片噪声）。
    """

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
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
            ys = y_score_arr[mask]
            per_group[group] = {
                "rows": rows,
                "positive_rate": round(float(yt.mean()), 6),
                primary: _safe_float(average_precision_score, yt, ys),
            }
        out[slice_name] = {"column": built_col, "groups": per_group}
    return out
