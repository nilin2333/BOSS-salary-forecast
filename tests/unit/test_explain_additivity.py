"""B（M6）：SHAP 加和性 + 单条解释 + 包加载一致性。

加和是 graded 的硬指标：expected_value + Σ贡献 == 模型预测月薪（元/月）。
全部用合成数据，不读真实数据。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import boss.models as models
from boss.config import AppConfig, load_config
from boss.explain import (
    explain_one,
    global_importance,
    permutation_importance_df,
    plot_beeswarm,
    sample_background,
    verify_additivity,
)
from boss.models.preprocess import FEATURE_ORDER

Fitted = tuple[AppConfig, pd.DataFrame, np.ndarray, pd.DataFrame]

_CITIES = ["北京", "上海", "杭州", "成都", "昆明", "武汉"]
_EXPS = ["实习", "应届/1年内", "1-3年", "3-5年", "5-10年", "10年以上", "经验不限"]


def _make(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    g = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "title_type": g.choice(["后端", "前端", "算法", "测试"], n),
            "is_senior": g.integers(0, 2, n),
            "is_architect": g.integers(0, 2, n),
            "is_intern": g.integers(0, 2, n),
            "is_urgent": g.integers(0, 2, n),
            "city": g.choice(_CITIES, n),
            "company_type": g.choice(["互联网", "计算机软件"], n),
            "company_size": g.choice(["0-20", "100-499"], n),
            "experience": g.choice(_EXPS, n),
            "education": g.choice(["本科", "硕士"], n),
            "skill_count": g.integers(0, 12, n),
            "benefit_count": g.integers(0, 15, n),
        }
    )
    df = df[list(FEATURE_ORDER)]
    y = (
        12000.0
        + df["is_senior"].to_numpy() * 6000.0
        + (df["city"].to_numpy() == "北京") * 8000.0
        + df["skill_count"].to_numpy() * 400.0
        + g.normal(0, 800, n)
    )
    return df, y


@pytest.fixture(scope="module")
def fitted() -> Fitted:
    cfg = load_config()
    df, y = _make(500, seed=7)
    background = sample_background(df, 120, cfg.explain.background_seed)
    return cfg, df, y, background


@pytest.mark.parametrize("name", ["ridge", "histgb"])
def test_additivity_holds(fitted: Fitted, name: str) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model(name, seed=cfg.seed, params=cfg.models.params[name])
    pipe.fit(df, y)
    for i in range(3):
        result = verify_additivity(
            pipe, df.iloc[[i]], background, tolerance=cfg.explain.additivity_tolerance
        )
        assert result["ok"], (
            f"{name} 第 {i} 行加和失败：raw={result['raw']:.6f} "
            f"reconstructed={result['reconstructed']:.6f} diff={result['diff']:.2e}"
        )


def test_explain_one_shape_and_unit(fitted: Fitted) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)
    result = explain_one(pipe, df.iloc[[0]], background=background, unit=cfg.label.unit)
    assert result["unit"] == cfg.label.unit
    assert set(result["contributions"]) == set(FEATURE_ORDER)
    assert result["n_rows"] == 1
    # 可读名非空、与特征一一对应
    assert len(result["readable_names"]) == len(FEATURE_ORDER)
    assert all(isinstance(name, str) and name for name in result["readable_names"])
    # 加和：expected + Σ贡献 == 原始预测月薪
    raw = float(pipe.predict(df.iloc[[0]])[0])
    assert result["expected_value"] + sum(result["contributions"].values()) == pytest.approx(
        raw, abs=1e-6
    )


def test_dummy_contributions_are_zero(fitted: Fitted) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("dummy", seed=cfg.seed, params=cfg.models.params["dummy"])
    pipe.fit(df, y)
    result = explain_one(pipe, df.iloc[[0]], background=background, unit=cfg.label.unit)
    # 基线无特征归因：贡献全 0，基准值 = 训练集目标中位数（常数预测）
    assert all(abs(v) < 1e-12 for v in result["contributions"].values())
    assert result["expected_value"] == pytest.approx(float(pipe.predict(df.iloc[[0]])[0]), abs=1e-6)


def test_consistency_after_bundle_roundtrip(fitted: Fitted) -> None:
    """B12：从**真实 bundle**加载后解释同一输入，与训练时的原始输出一致 ——
    证明「解释的模型 = 导出的模型」。走 save_bundle / load_bundle 全链路，
    而不是 joblib 等价物。"""

    from boss.bundle import load_bundle, save_bundle
    from boss.config import DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG, config_fingerprint

    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)

    metadata = {
        "model_name": "histgb",
        "features": list(FEATURE_ORDER),
        "decision": {"rule": "point_estimate"},
        "contribution_unit": "cny_per_month",
        "primary_metric": "mae",
        "metrics": {
            "val_metrics": {"mae": 100.0, "rmse": 200.0, "r2": 0.4},
            "test_metrics": {"mae": 110.0, "rmse": 210.0, "r2": 0.3},
            "slices": {},
        },
        "config_fingerprint": config_fingerprint([DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG]),
        "data_fingerprint": "",
    }
    out = Path(tempfile.mkdtemp()) / "bundle-histgb"
    save_bundle(pipe, metadata, out, background=background)
    loaded = load_bundle(out)

    row = df.iloc[[5]]
    before = explain_one(pipe, row, background=background, unit=loaded.metadata.contribution_unit)
    after = explain_one(
        loaded.model,
        row,
        background=background,
        unit=loaded.metadata.contribution_unit,
    )

    # 原始输出一致（这才是「解释的模型 = 导出的模型」的直接证据）
    assert abs(float(pipe.predict(row)[0]) - float(loaded.model.predict(row)[0])) < 1e-9
    # 基准值一致
    assert abs(before["expected_value"] - after["expected_value"]) < 1e-9
    # 每个特征的贡献一致
    for feat in FEATURE_ORDER:
        assert abs(before["contributions"][feat] - after["contributions"][feat]) < 1e-9
    # 解释单位随包保存、加载后不变
    assert loaded.metadata.contribution_unit == "cny_per_month"


def test_global_importance_sorted(fitted: Fitted) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)
    imp = global_importance(pipe, background, df.head(200))
    assert list(imp.columns) == ["feature", "readable", "mean_abs_shap"]
    assert len(imp) == len(FEATURE_ORDER)
    assert bool(imp["mean_abs_shap"].is_monotonic_decreasing)
    assert all(isinstance(name, str) and name for name in imp["readable"])


def test_permutation_importance_sorted(fitted: Fitted) -> None:
    cfg, df, y, _background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)
    imp = permutation_importance_df(pipe, df.head(200), y[:200], seed=cfg.seed)
    assert list(imp.columns) == ["feature", "readable", "permutation_mean"]
    assert bool(imp["permutation_mean"].is_monotonic_decreasing)


def test_plot_beeswarm_writes_png(fitted: Fitted, tmp_path: Path) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)
    out = plot_beeswarm(pipe, background, df.head(200), tmp_path / "beeswarm.png")
    assert out.exists()
    assert out.stat().st_size > 0
