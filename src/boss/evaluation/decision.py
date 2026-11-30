"""B：决策规则（任务 M5 / ADR 0003）。

回归任务直接使用点预测（元/月），不设阈值、不输出概率。纯函数，便于单元测试。
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np


class PointDecision(TypedDict):
    """随模型包保存的决策规则：推理端复用同一点预测口径。"""

    rule: str


def decide(pred: np.ndarray | list[float]) -> np.ndarray:
    """点预测：原样返回模型的预测月薪。"""

    return np.asarray(pred, dtype=float)
