"""C（M7）：模型包 save/load + metadata 契约。

全部用合成小数据，不读真实 ``data/``。重点验证三件事：
1. 存进去的模型与取出来的是同一个（预测逐位一致）；
2. ``metadata.json`` 字段齐全，且与训练时的口径一致（特征清单/决策规则/贡献单位/指纹/依赖）；
3. 包被改坏（缺文件、改列、改依赖、改模型字节）时明确拒绝，并指出是哪里不对。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from boss.bundle import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    BundleError,
    collect_dependencies,
    load_bundle,
    save_bundle,
)
from boss.config import (
    DEFAULT_BASE_CONFIG,
    DEFAULT_FEATURES_CONFIG,
    config_fingerprint,
    load_config,
)
from boss.models import build_model
from boss.models.preprocess import FEATURE_ORDER

_CITIES = ["北京", "上海", "杭州"]
_EXPS = ["应届/1年内", "1-3年", "3-5年"]


def _make(n: int = 120, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray]:
    """合成特征表（列名与 A 的 build_features 输出一致）+ 连续目标（元/月）。"""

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
        + g.normal(0, 500, n)
    )
    return df, y


def _fitted_pipe() -> Any:
    df, y = _make()
    return build_model("ridge", seed=42, params={"alpha": 1.0}).fit(df, y)


def _metadata() -> dict[str, Any]:
    """模仿 B 在 ``_save_bundle_best_effort`` 里传的那 8 个键。"""

    return {
        "model_name": "ridge",
        "features": list(FEATURE_ORDER),
        "decision": {"rule": "point_estimate"},
        "contribution_unit": "cny_per_month",
        "primary_metric": "mae",
        "metrics": {
            "kind": "线性",
            "val_metrics": {"mae": 100.0, "rmse": 200.0, "r2": 0.4},
            "test_metrics": {"mae": 110.0, "rmse": 210.0, "r2": 0.3},
            "slices": {
                "city_tier": {"column": "city", "groups": {"北京": {"rows": 3, "mae": 90.0}}}
            },
        },
        "config_fingerprint": config_fingerprint([DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG]),
        "data_fingerprint": "|".join(["c" * 64, "d" * 64, "e" * 64]),
    }


def _saved(tmp_path: Path, **overrides: Any) -> tuple[Path, Any]:
    pipe = _fitted_pipe()
    meta = _metadata()
    meta.update(overrides)
    return save_bundle(pipe, meta, tmp_path / "bundle-ridge"), pipe


def _rewrite_metadata(bundle_dir: Path, **changes: Any) -> None:
    path = bundle_dir / METADATA_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def test_save_writes_model_and_metadata_with_required_fields(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)

    assert (bundle_dir / MODEL_FILENAME).is_file()
    assert (bundle_dir / METADATA_FILENAME).is_file()

    meta = json.loads((bundle_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "bundle_id",
        "version",
        "model_name",
        "features",
        "feature_readable",
        "decision",
        "contribution_unit",
        "primary_metric",
        "metrics",
        "config_fingerprint",
        "data_fingerprint",
        "dependencies",
    ):
        assert key in meta, f"metadata.json 缺少契约字段 {key}"
    assert meta["features"] == list(FEATURE_ORDER)
    assert set(meta["feature_readable"]) == set(FEATURE_ORDER)
    assert meta["decision"]["rule"] == "point_estimate"
    assert meta["contribution_unit"] == "cny_per_month"
    assert len(meta["bundle_id"]) == 64
    assert meta["metrics"]["slices"]["city_tier"]["column"] == "city"
    assert set(collect_dependencies()) <= set(meta["dependencies"])


def test_roundtrip_predictions_are_identical(tmp_path: Path) -> None:
    bundle_dir, pipe = _saved(tmp_path)
    df, _ = _make()

    loaded = load_bundle(bundle_dir)
    np.testing.assert_allclose(loaded.model.predict(df), pipe.predict(df), rtol=0, atol=0)


def test_load_returns_name_version_and_path(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path, version="v1")

    bundle = load_bundle(bundle_dir)

    assert bundle.name == "ridge"
    assert bundle.version == "v1"
    assert bundle.path == bundle_dir
    assert bundle.metadata.schema_version == "1.0"


def test_missing_metadata_file_is_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    (bundle_dir / METADATA_FILENAME).unlink()

    with pytest.raises(BundleError, match="metadata.json"):
        load_bundle(bundle_dir)


def test_missing_model_file_is_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    (bundle_dir / MODEL_FILENAME).unlink()

    with pytest.raises(BundleError, match="model.joblib"):
        load_bundle(bundle_dir)


def test_feature_list_mismatch_lists_missing_columns(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    trimmed = list(FEATURE_ORDER)[:-1]
    _rewrite_metadata(bundle_dir, features=trimmed)

    with pytest.raises(BundleError) as excinfo:
        load_bundle(bundle_dir)

    message = str(excinfo.value)
    assert "缺少列" in message
    assert FEATURE_ORDER[-1] in message


def test_feature_order_mismatch_is_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    swapped = list(FEATURE_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    _rewrite_metadata(bundle_dir, features=swapped)

    with pytest.raises(BundleError, match="顺序不同"):
        load_bundle(bundle_dir)


def test_dependency_mismatch_is_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    tampered = collect_dependencies()
    tampered["scikit-learn"] = "0.1"
    _rewrite_metadata(bundle_dir, dependencies=tampered)

    with pytest.raises(BundleError) as excinfo:
        load_bundle(bundle_dir)

    message = str(excinfo.value)
    assert "scikit-learn" in message
    assert "0.1" in message


def test_metadata_missing_dependency_is_rejected(tmp_path: Path) -> None:
    meta = _metadata()
    meta["dependencies"] = {"python": "3.12"}

    with pytest.raises(BundleError, match="dependencies"):
        save_bundle(_fitted_pipe(), meta, tmp_path / "bundle-deps")


def test_unknown_schema_version_is_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    _rewrite_metadata(bundle_dir, schema_version="2.0")

    with pytest.raises(BundleError, match="不受支持"):
        load_bundle(bundle_dir)


def test_tampered_model_bytes_are_rejected(tmp_path: Path) -> None:
    bundle_dir, _ = _saved(tmp_path)
    model_path = bundle_dir / MODEL_FILENAME
    model_path.write_bytes(model_path.read_bytes() + b"tampered")

    with pytest.raises(BundleError, match="指纹不符"):
        load_bundle(bundle_dir)


def test_metadata_with_unknown_key_is_rejected(tmp_path: Path) -> None:
    meta = _metadata()
    meta["modle_name"] = "typo"

    with pytest.raises(BundleError, match="modle_name"):
        save_bundle(_fitted_pipe(), meta, tmp_path / "bundle-typo")


def test_save_rejects_object_without_predict(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="predict"):
        save_bundle(object(), _metadata(), tmp_path / "bundle-bad")


def test_train_helper_saves_loadable_bundle(tmp_path: Path) -> None:
    """B 的 train 末尾调用点（``_save_bundle_best_effort``）能直接产出可加载的包。"""

    from boss.evaluation import train as train_module

    cfg = load_config()
    cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"models_dir": str(tmp_path)})}
    )
    pipe = _fitted_pipe()
    snapshot = _metadata()["metrics"]
    snapshot["decision"] = {"rule": "point_estimate"}
    production = "ridge"
    report: dict[str, Any] = {
        "production_model": production,
        "models": {production: snapshot},
    }

    train_module._save_bundle_best_effort(  # 专测 B 这个调用点的契约（最小版不重构它）
        cfg,
        pipe,
        report,
        config_fingerprint([DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG]),
        "f" * 64,
    )

    bundle = load_bundle(tmp_path / f"bundle-{production}")
    assert bundle.name == production
    assert bundle.metadata.model_kind == "线性"


def test_background_is_saved_and_loaded(tmp_path: Path) -> None:
    """背景数据随包走：解释时不用现采训练集，包内那份就是解释的基准。"""

    df, y = _make()
    pipe = build_model("ridge", seed=42, params={"alpha": 1.0}).fit(df, y)
    bundle_dir = save_bundle(pipe, _metadata(), tmp_path / "bundle-bg", background=df.head(10))

    bundle = load_bundle(bundle_dir)

    assert bundle.metadata.background is not None
    assert bundle.metadata.background.rows == 10
    assert bundle.background is not None
    assert list(bundle.background.columns) == list(FEATURE_ORDER)
    assert len(bundle.background) == 10


def test_tampered_background_is_rejected(tmp_path: Path) -> None:
    df, y = _make()
    pipe = build_model("ridge", seed=42, params={"alpha": 1.0}).fit(df, y)
    bundle_dir = save_bundle(pipe, _metadata(), tmp_path / "bundle-bg", background=df.head(10))
    background_path = bundle_dir / "background.parquet"
    background_path.write_bytes(background_path.read_bytes() + b"tampered")

    with pytest.raises(BundleError):
        load_bundle(bundle_dir)
