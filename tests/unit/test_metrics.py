"""B（M5）：回归指标计算与切片指标。纯函数单测，不读真实数据。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from boss.evaluation import compute_metrics, compute_slice_metrics
from boss.features.build import MODEL_COLUMNS
from boss.models.preprocess import FEATURE_ORDER


def test_feature_order_matches_build_single_source_of_truth() -> None:
    """B 的预处理器特征顺序必须与 A 的 build.MODEL_COLUMNS 逐列一致，
    否则训练/推理/SHAP 会发生特征语义漂移（经验：工件一致性）。"""

    assert list(FEATURE_ORDER) == list(MODEL_COLUMNS)


def test_compute_metrics_perfect_prediction() -> None:
    y_true = np.array([10000.0, 20000.0, 30000.0])
    metrics = compute_metrics(y_true, y_true)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)


def test_compute_metrics_mae_rmse_r2_values() -> None:
    y_true = np.array([10000.0, 20000.0])
    y_pred = np.array([12000.0, 18000.0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(2000.0)
    assert metrics["rmse"] == pytest.approx(2000.0)
    # 残差平方和 8e6 / 总平方和 5e7 → R² = 0.84
    assert metrics["r2"] == pytest.approx(0.84)


def test_compute_metrics_has_no_classification_fields() -> None:
    metrics = compute_metrics([10000.0, 20000.0], [11000.0, 19000.0])
    assert set(metrics) == {"mae", "rmse", "r2"}


def test_compute_metrics_degenerate_slice_returns_nan_not_crash() -> None:
    # 单样本时 R² 抛 ValueError，应记 NaN 而不是崩
    metrics = compute_metrics([20000.0], [19000.0])
    assert metrics["mae"] == pytest.approx(1000.0)
    assert np.isnan(metrics["r2"])


def test_slice_metrics_groups_by_features_yaml_groups() -> None:
    n = 120
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "city": ["北京"] * 40 + ["上海"] * 40 + ["昆明"] * 40,
            "experience": rng.choice(["1-3年", "3-5年"], n),
        }
    )
    y_true = np.where(df["city"] == "北京", 20000.0, 12000.0)
    y_pred = y_true + rng.normal(0, 500, n)
    slices = {
        "city_tier": {
            "source": "地区",
            "groups": {"一线": ["北京", "上海"], "二线": ["昆明"]},
        }
    }
    source_to_built = {"地区": "city"}
    out = compute_slice_metrics(df, y_true, y_pred, slices, source_to_built, "mae", min_rows=10)
    assert "city_tier" in out
    groups = out["city_tier"]["groups"]
    assert "一线" in groups and "二线" in groups
    assert groups["一线"]["rows"] == 80
    assert groups["二线"]["rows"] == 40
    assert groups["二线"]["target_mean"] == pytest.approx(12000.0)
    assert groups["二线"]["mae"] >= 0.0
    # 未命中分组表的值会归到「其他」
    assert set(groups).issubset({"一线", "二线", "其他"})
