"""B（M6）：SHAP 加和性 + 单条解释 + 包加载一致性。

加和是 graded 的硬指标：expected_value + Σ贡献 == 模型原始输出（log-odds）。
全部用合成数据，不读真实数据。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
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
            "title_len": g.integers(2, 30, n),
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
        (df["is_senior"] == 1)
        | (df["city"] == "北京")
        | (df["skill_count"] >= 8)
    ).astype(int).to_numpy()
    return df, y


@pytest.fixture(scope="module")
def fitted() -> Fitted:
    cfg = load_config()
    df, y = _make(500, seed=7)
    background = sample_background(df, y, 120, cfg.explain.background_seed)
    return cfg, df, y, background


@pytest.mark.parametrize("name", ["logistic", "histgb"])
def test_additivity_holds(fitted: Fitted, name: str) -> None:
    cfg, df, _y, background = fitted
    pipe = models.build_model(
        name, seed=cfg.seed, params=cfg.models.params.get(name, {})
    )
    pipe.fit(df, _y)
    for i in range(3):
        result = verify_additivity(
            pipe, df.iloc[[i]], background, tolerance=cfg.explain.additivity_tolerance
        )
        assert result["ok"], (
            f"{name} 第 {i} 行加和失败：raw={result['raw']:.6f} "
            f"reconstructed={result['reconstructed']:.6f} diff={result['diff']:.2e}"
        )


def test_explain_one_shape_and_unit(fitted: Fitted) -> None:
    cfg, df, _y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params={})
    pipe.fit(df, _y)
    result = explain_one(pipe, df.iloc[[0]], background=background)
    assert result["unit"] == "log-odds"
    assert set(result["contributions"]) == set(FEATURE_ORDER)
    assert result["n_rows"] == 1
    # 可读名非空、与特征一一对应
    assert len(result["readable_names"]) == len(FEATURE_ORDER)
    assert all(isinstance(n, str) and n for n in result["readable_names"])
    # 加和：expected + Σ贡献 == 原始输出
    raw = float(pipe.decision_function(df.iloc[[0]])[0])
    assert result["expected_value"] + sum(result["contributions"].values()) == pytest.approx(
        raw, abs=1e-6
    )


def test_dummy_contributions_are_zero(fitted: Fitted) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("dummy", seed=cfg.seed, params={})
    pipe.fit(df, y)
    result = explain_one(pipe, df.iloc[[0]], background=background)
    # 基线无特征归因：贡献全 0，基准值 = 训练集正例率的 log-odds
    assert all(abs(v) < 1e-12 for v in result["contributions"].values())
    prior = float(y.mean())
    expected_logit = float(np.log(prior / (1.0 - prior)))
    assert result["expected_value"] == pytest.approx(expected_logit, abs=1e-6)


def test_consistency_after_joblib_roundtrip(
    fitted: Fitted
) -> None:
    """B12：从包（joblib 等价物）加载后解释同一输入，与训练时原始输出一致 ——
    证明「解释的模型 = 导出的模型」。"""

    cfg, df, _y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params={})
    pipe.fit(df, _y)
    bundle_path = Path(tempfile.gettempdir()) / "boss_consistency_bundle.joblib"
    joblib.dump(pipe, bundle_path)
    loaded = joblib.load(bundle_path)

    row = df.iloc[[5]]
    before = explain_one(pipe, row, background=background)
    after = explain_one(loaded, row, background=background)
    # 原始输出一致
    assert abs(
        float(pipe.decision_function(row)[0]) - float(loaded.decision_function(row)[0])
    ) < 1e-9
    # 贡献逐特征一致
    for feat in FEATURE_ORDER:
        assert abs(before["contributions"][feat] - after["contributions"][feat]) < 1e-9


def test_global_importance_sorted(fitted: Fitted) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params={})
    pipe.fit(df, y)
    imp = global_importance(pipe, background, df.head(200))
    assert list(imp.columns) == ["feature", "readable", "mean_abs_shap"]
    assert len(imp) == len(FEATURE_ORDER)
    assert bool(imp["mean_abs_shap"].is_monotonic_decreasing)
    assert all(isinstance(name, str) and name for name in imp["readable"])


def test_permutation_importance_sorted(fitted: Fitted) -> None:
    cfg, df, y, _background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params={})
    pipe.fit(df, y)
    imp = permutation_importance_df(pipe, df.head(200), y[:200], seed=cfg.seed)
    assert list(imp.columns) == ["feature", "readable", "permutation_mean"]
    assert bool(imp["permutation_mean"].is_monotonic_decreasing)


def test_plot_beeswarm_writes_png(fitted: Fitted, tmp_path: Path) -> None:
    cfg, df, y, background = fitted
    pipe = models.build_model("histgb", seed=cfg.seed, params={})
    pipe.fit(df, y)
    out = plot_beeswarm(pipe, background, df.head(200), tmp_path / "beeswarm.png")
    assert out.exists()
    assert out.stat().st_size > 0
