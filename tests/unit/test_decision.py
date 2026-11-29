"""B（M5）：决策规则 —— 验证集上选 F1 最大阈值，不写死 0.5。"""

from __future__ import annotations

import numpy as np
import pytest

from boss.evaluation import decide, find_threshold


def test_find_threshold_picks_perfect_separator() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.2, 0.3, 0.7, 0.8])
    result = find_threshold(y_true, y_score, grid=100)
    assert result["rule"] == "threshold_max_f1"
    # 任意落在 (0.3, 0.7] 的阈值都完美分开
    pred = decide(y_score, result["threshold"])
    assert np.array_equal(pred, y_true)
    assert result["f1"] == pytest.approx(1.0)


def test_find_threshold_not_pinned_to_half() -> None:
    """阈值应由数据决定，不能恒为 0.5。"""

    # 最优阈值明显不在 0.5
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    result = find_threshold(y_true, y_score, grid=200)
    assert result["threshold"] != 0.5
    assert result["f1"] == pytest.approx(1.0)


def test_find_threshold_grid_too_small_raises() -> None:
    with pytest.raises(ValueError):
        find_threshold([0, 1], [0.1, 0.2], grid=1)


def test_decide_binary() -> None:
    pred = decide(np.array([0.1, 0.5, 0.9]), 0.5)
    assert np.array_equal(pred, np.array([0, 1, 1]))
