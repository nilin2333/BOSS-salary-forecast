"""B（M5）：决策规则 —— 回归任务直接使用点预测，不设阈值。"""

from __future__ import annotations

import numpy as np
import pytest

from boss.evaluation import decide


def test_decide_returns_prediction_unchanged() -> None:
    pred = np.array([8200.5, 15000.0, 30000.0])
    result = decide(pred)
    assert np.array_equal(result, pred)
    assert result.dtype == np.float64


def test_decide_accepts_list_and_keeps_order() -> None:
    result = decide([9000, 12000, 21000])
    assert result.tolist() == pytest.approx([9000.0, 12000.0, 21000.0])


def test_decide_does_not_binarize() -> None:
    """回归输出是连续值，不能被压成 0/1。"""

    result = decide(np.array([9999.0, 10001.0]))
    assert set(result.tolist()) == {9999.0, 10001.0}


def test_decide_preserves_row_order() -> None:
    """点预测必须与输入逐行对应：降序输入也要原样返回，不能排序。"""

    pred = np.array([30000.0, 15000.0, 8200.5])
    assert decide(pred).tolist() == pytest.approx([30000.0, 15000.0, 8200.5])
