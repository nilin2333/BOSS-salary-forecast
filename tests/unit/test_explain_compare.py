"""B（B8 / X1）：SHAP 与置换重要性对照 + 模型类型标签插件。

- 对照数据来自训练集背景采样，与测试集无关；排名与行数结构可被报告消费；
- 背景数据份数、种子随对照结果返回，供 eval.md 写明来源；
- 模型类型标签由插件登记提供，report 不再硬编码模型名字表。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import boss.models as models
from boss.config import load_config
from boss.evaluation.report import _model_kind
from boss.evaluation.train import compare_global_importance
from boss.explain import sample_background
from boss.models.preprocess import FEATURE_ORDER


def _make(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    g = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "title_type": g.choice(["后端", "前端", "算法", "测试"], n),
            "is_senior": g.integers(0, 2, n),
            "is_architect": g.integers(0, 2, n),
            "is_intern": g.integers(0, 2, n),
            "is_urgent": g.integers(0, 2, n),
            "city": g.choice(["北京", "上海", "杭州", "成都", "昆明"], n),
            "company_type": g.choice(["互联网", "计算机软件"], n),
            "company_size": g.choice(["0-20", "100-499"], n),
            "experience": g.choice(["1-3年", "3-5年", "5-10年"], n),
            "education": g.choice(["本科", "硕士"], n),
            "skill_count": g.integers(0, 12, n),
            "benefit_count": g.integers(0, 15, n),
        }
    )
    df = df[list(FEATURE_ORDER)]
    y = (
        ((df["is_senior"] == 1) | (df["city"] == "北京") | (df["skill_count"] >= 8))
        .astype(int)
        .to_numpy()
    )
    return df, y


def test_compare_global_importance_structure() -> None:
    cfg = load_config()
    df, y = _make(400, seed=11)
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)

    compare = compare_global_importance(pipe, df, y, cfg)

    assert len(compare["rows"]) == len(FEATURE_ORDER)
    assert [row["shap_rank"] for row in compare["rows"]] == list(range(1, len(FEATURE_ORDER) + 1))
    for row in compare["rows"]:
        assert 1 <= row["permutation_rank"] <= len(FEATURE_ORDER)
    assert len(compare["shap_top5"]) == 5
    assert len(compare["permutation_top5"]) == 5
    all_features = {row["feature"] for row in compare["rows"]}
    assert set(compare["top5_overlap"]).issubset(all_features)


def test_compare_uses_train_background_only() -> None:
    cfg = load_config()
    df, y = _make(400, seed=7)
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)

    compare = compare_global_importance(pipe, df, y, cfg)
    assert compare["background_samples"] == min(len(df), cfg.explain.background_samples)
    assert compare["background_seed"] == cfg.explain.background_seed
    assert compare["sample_rows"] == min(len(df), 300)


def test_compare_is_deterministic() -> None:
    cfg = load_config()
    df, y = _make(400, seed=3)
    pipe = models.build_model("histgb", seed=cfg.seed, params=cfg.models.params["histgb"])
    pipe.fit(df, y)

    first = compare_global_importance(pipe, df, y, cfg)
    second = compare_global_importance(pipe, df, y, cfg)
    assert first == second


def test_dummy_compare_has_zero_shap_but_permutation_runs() -> None:
    cfg = load_config()
    df, y = _make(300, seed=5)
    pipe = models.build_model("dummy", seed=cfg.seed, params=cfg.models.params["dummy"])
    pipe.fit(df, y)

    compare = compare_global_importance(pipe, df, y, cfg)
    assert all(row["mean_abs_shap"] == 0.0 for row in compare["rows"])
    assert len(compare["rows"]) == len(FEATURE_ORDER)


def test_model_kind_label_from_plugin() -> None:
    assert models.model_kind("dummy") == "基线"
    assert models.model_kind("ridge") == "线性"
    assert models.model_kind("histgb") == "树模型"
    assert models.model_kind("does_not_exist") is None


def test_report_model_kind_prefers_entry_then_falls_back() -> None:
    assert _model_kind("histgb", {"kind": "树模型"}) == "树模型"
    assert _model_kind("histgb", {}) == "树模型"
    assert _model_kind("custom", {}) == "custom"
    assert _model_kind("custom", {"kind": "自定义"}) == "自定义"


def test_background_sampling_is_stratified_and_reproducible() -> None:
    cfg = load_config()
    df, y = _make(400, seed=9)
    bg1 = sample_background(
        df,
        cfg.explain.background_samples,
        cfg.explain.background_seed,
        y=y,
        stratify_bins=cfg.explain.background_stratify_bins,
    )
    bg2 = sample_background(
        df,
        cfg.explain.background_samples,
        cfg.explain.background_seed,
        y=y,
        stratify_bins=cfg.explain.background_stratify_bins,
    )
    assert len(bg1) == cfg.explain.background_samples
    assert bg1.equals(bg2)
