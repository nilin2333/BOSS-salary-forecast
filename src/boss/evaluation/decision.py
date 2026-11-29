"""B：决策规则（任务 M5）。

在验证集上选使 F1 最大的阈值（ADR 0002：decision.rule=threshold_max_f1），
不写死 0.5；阈值随模型包保存。纯函数，便于单元测试。
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from sklearn.metrics import f1_score


class ThresholdDecision(TypedDict):
    """验证集上选出的决策规则：随模型包保存，推理端复用同一阈值。"""

    rule: str
    threshold: float
    f1: float
    grid: int


def find_threshold(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    *,
    grid: int = 100,
) -> ThresholdDecision:
    """在 [0, 1] 上等间距扫 grid 个阈值，返回 F1 最大的那个。

    退化情形（全 0 或全 1）下 F1 恒为 0，返回 0.5。
    """

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    if grid < 2:
        raise ValueError(f"threshold_grid 必须 >= 2，当前 {grid}")
    thresholds = np.linspace(0.0, 1.0, int(grid))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        pred = (y_score_arr >= threshold).astype(int)
        f1 = float(f1_score(y_true_arr, pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return {
        "rule": "threshold_max_f1",
        "threshold": best_threshold,
        "f1": round(best_f1, 6),
        "grid": int(grid),
    }


def decide(y_score: np.ndarray | list[float], threshold: float) -> np.ndarray:
    """按已保存的阈值把分数转成 0/1 决策。"""

    return (np.asarray(y_score) >= float(threshold)).astype(int)
