"""B（M5）：指标计算与切片指标。纯函数单测，不读真实数据。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from boss.evaluation import compute_metrics, compute_slice_metrics
from boss.features.build import MODEL_COLUMNS
from boss.models.preprocess import FEATURE_ORDER


def test_feature_order_matches_build_single_source_of_truth() -> None:
    """B 的预处理器特征顺序必须与 A 的 build.MODEL_COLUMNS 逐列一致，
    否则训练/推理/SHAP 会发生特征语义漂移（经验：工件一致性）。"""

    assert list(FEATURE_ORDER) == list(MODEL_COLUMNS)


def test_compute_metrics_perfect_ranking() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = compute_metrics(y_true, y_score, (y_score >= 0.5).astype(int))
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] > 0.99
    assert 0.0 <= metrics["brier"] <= 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_compute_metrics_no_pred_omits_threshold_metrics() -> None:
    metrics = compute_metrics([0, 1], [0.2, 0.8])
    assert "pr_auc" in metrics
    assert "precision" not in metrics


def test_compute_metrics_degenerate_slice_returns_nan_not_crash() -> None:
    # 单类标签时 roc_auc 抛 ValueError，应记 NaN 而不是崩
    metrics = compute_metrics([0, 0], [0.1, 0.2])
    assert np.isnan(metrics["roc_auc"])


def test_slice_metrics_groups_by_features_yaml_groups() -> None:
    n = 120
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "city": ["北京"] * 40 + ["上海"] * 40 + ["昆明"] * 40,
            "experience": rng.choice(["1-3年", "3-5年"], n),
        }
    )
    y_true = (df["city"] == "北京").astype(int).to_numpy()
    y_score = np.where(y_true == 1, 0.9, 0.1) + rng.normal(0, 0.01, n)
    slices = {
        "city_tier": {
            "source": "地区",
            "groups": {"一线": ["北京", "上海"], "二线": ["昆明"]},
        }
    }
    source_to_built = {"地区": "city"}
    out = compute_slice_metrics(
        df, y_true, y_score, slices, source_to_built, "pr_auc", min_rows=10
    )
    assert "city_tier" in out
    groups = out["city_tier"]["groups"]
    assert "一线" in groups and "二线" in groups
    assert groups["一线"]["rows"] == 80
    assert groups["二线"]["rows"] == 40
    # 未命中分组表的值会归到「其他」
    assert set(groups).issubset({"一线", "二线", "其他"})
