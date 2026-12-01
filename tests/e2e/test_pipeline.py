"""C（M8）：端到端冒烟——合成小数据跑 prepare → train → predict。

原则（任务书 M8）：**测试不读真实数据**。这里现造 1500 行「原始表」写成 xlsx，
用临时 base.yaml 把路径指到 tmp，再用仓库里的 features.yaml（A 的口径）跑完整条流水线：

    prepare（清洗/切分/manifest） → train（报告 + 模型包） → predict（预测 + 解释）

原始文件的 sha256 校验在测试里被替换掉：合成数据不可能等于真实数据的指纹，
而「指纹不符会拒绝」这件事由 tests/unit/test_fetch.py 单独守。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from boss.bundle import load_bundle
from boss.config import DEFAULT_BASE_CONFIG, DEFAULT_FEATURES_CONFIG, load_config
from boss.data import prepare as prepare_module
from boss.evaluation.train import run_train
from boss.features.build import MODEL_COLUMNS
from boss.predict import PredictError, predict_one

_CITIES = ["北京", "上海", "杭州", "成都", "昆明"]
_SIZES = ["0-20", "20-99", "100-499", "1000-9999"]
_EXPS = ["1-3年", "3-5年", "5-10年", "经验不限"]
_EDUS = ["大专", "本科", "硕士", "学历不限"]
_TITLES = ["Python开发", "高级算法工程师", "数据实习生", "架构师"]

_INPUT_FIELDS = ("职位", "地区", "公司类型", "公司规模", "工作经验", "学历要求", "技能要求", "福利")


def _raw_jobs(n: int = 1500, seed: int = 17) -> pd.DataFrame:
    """造一张「原始 excel」表：列名、取值域都受 features.yaml 的 input_fields 约束。"""

    g = np.random.default_rng(seed)
    cities = g.choice(_CITIES, n)
    titles = g.choice(_TITLES, n)
    low = g.integers(8, 20, n) + np.isin(cities, ["北京", "上海"]) * 6
    high = low + g.integers(3, 10, n)
    return pd.DataFrame(
        {
            "职位": titles,
            "地区": cities,
            "公司名称": [f"公司{i:05d}" for i in range(n)],
            "公司类型": g.choice(["互联网", "计算机软件"], n),
            "公司规模": g.choice(_SIZES, n),
            "福利": g.choice(["五险一金", "五险一金 年终奖", ""], n),
            "工作经验": g.choice(_EXPS, n),
            "学历要求": g.choice(_EDUS, n),
            "技能要求": g.choice(["Python SQL", "Java", ""], n),
            "薪酬": [f"{lo}-{hi}K" for lo, hi in zip(low, high, strict=True)],
        }
    )


def _write_config(tmp: Path, raw_path: Path) -> Path:
    """把仓库 base.yaml 拷一份，只覆盖路径与模型口径（features.yaml 仍用仓库里 A 的那份）。"""

    base: dict[str, Any] = yaml.safe_load(DEFAULT_BASE_CONFIG.read_text(encoding="utf-8"))
    processed = tmp / "data" / "processed"
    base["paths"] = {
        "raw_data": str(raw_path),
        "processed_dir": str(processed),
        "manifest": str(tmp / "data" / "manifest.json"),
        "cleaning_log": str(processed / "cleaning_log.json"),
        "train_parquet": str(processed / "train.parquet"),
        "val_parquet": str(processed / "val.parquet"),
        "test_parquet": str(processed / "test.parquet"),
        "reports_dir": str(tmp / "reports"),
        "shap_dir": str(tmp / "reports" / "shap"),
        "models_dir": str(tmp / "models"),
    }
    base["models"] = {
        "active": ["dummy", "ridge"],
        "baseline": "dummy",
        "production": "ridge",
        "params": {"dummy": {"strategy": "median"}, "ridge": {"alpha": 1.0}},
    }
    base["split"]["min_rows_per_split"] = 200
    base["explain"]["background_samples"] = 20
    config_path = tmp / "base.yaml"
    config_path.write_text(
        yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return config_path


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("e2e")
    raw_path = tmp / "raw" / "jobs.xlsx"
    raw_path.parent.mkdir(parents=True)
    raw = _raw_jobs()
    raw.to_excel(raw_path, sheet_name="jobs", index=False)
    config_path = _write_config(tmp, raw_path)

    patcher = pytest.MonkeyPatch()
    patcher.setattr(prepare_module, "verify_raw_data", lambda path, expected_sha256=None: "e2e")
    try:
        exit_code = prepare_module.main(
            ["--config", str(config_path), "--features", str(DEFAULT_FEATURES_CONFIG)]
        )
        assert exit_code == 0, "prepare 失败"
        report = run_train(config_path=config_path)
    finally:
        patcher.undo()

    return {"tmp": tmp, "config": config_path, "raw": raw, "report": report}


def test_prepare_writes_splits_and_manifest(pipeline: dict[str, Any]) -> None:
    tmp: Path = pipeline["tmp"]
    assert (tmp / "data" / "manifest.json").is_file()
    for split in ("train", "val", "test"):
        assert (tmp / "data" / "processed" / f"{split}.parquet").is_file()

    manifest = json.loads((tmp / "data" / "manifest.json").read_text(encoding="utf-8"))
    rows = sum(manifest["splits"][name]["rows"] for name in ("train", "val", "test"))
    assert rows <= len(pipeline["raw"])
    assert rows == sum(
        pipeline["report"]["dataset"][name]["rows"] for name in ("train", "val", "test")
    )
    assert len(manifest["model_features"]) == len(MODEL_COLUMNS)


def test_train_writes_report_and_bundle(pipeline: dict[str, Any]) -> None:
    tmp: Path = pipeline["tmp"]
    cfg = load_config(pipeline["config"])
    report = pipeline["report"]

    assert (tmp / "reports" / "eval.json").is_file()
    assert report["primary_metric"] == cfg.metrics.primary
    assert cfg.models.production in report["models"]
    assert report["models"][cfg.models.production]["slices"], "切片指标不能为空"

    bundle = load_bundle(tmp / "models" / f"bundle-{cfg.models.production}")
    assert bundle.metadata.model_name == cfg.models.production
    assert bundle.metadata.data_fingerprint, "模型包必须记录数据指纹（来自 manifest）"
    assert bundle.metadata.background is not None, "背景数据要随包走，解释才有基准"


def test_predict_uses_bundle_and_explains(pipeline: dict[str, Any]) -> None:
    tmp: Path = pipeline["tmp"]
    cfg = load_config(pipeline["config"])
    bundle = load_bundle(tmp / "models" / f"bundle-{cfg.models.production}")

    row = pipeline["raw"].iloc[0].to_dict()
    record = {name: row[name] for name in _INPUT_FIELDS}
    result = predict_one(bundle, record)

    assert isinstance(result["prediction"], float)
    assert result["prediction"] > 0
    explanation = result["explanation"]
    total = explanation["expected_value"] + sum(
        item["value"] for item in explanation["contributions"]
    )
    assert total == pytest.approx(result["prediction"], abs=cfg.explain.additivity_tolerance)
    assert [item["feature"] for item in explanation["contributions"]] == list(
        bundle.metadata.features
    )


def test_predict_rejects_missing_column(pipeline: dict[str, Any]) -> None:
    tmp: Path = pipeline["tmp"]
    cfg = load_config(pipeline["config"])
    bundle = load_bundle(tmp / "models" / f"bundle-{cfg.models.production}")

    row = pipeline["raw"].iloc[0].to_dict()
    record = {name: row[name] for name in _INPUT_FIELDS if name != "地区"}

    with pytest.raises(PredictError) as excinfo:
        predict_one(bundle, record)

    assert excinfo.value.code == "missing_field"
    assert excinfo.value.field == "地区"


def test_manifest_and_bundle_fingerprints_are_linked(pipeline: dict[str, Any]) -> None:
    """M4 → M7 的链：manifest 的配置指纹要与模型包里的一致（证明用的是同一份口径）。"""

    tmp: Path = pipeline["tmp"]
    manifest = json.loads((tmp / "data" / "manifest.json").read_text(encoding="utf-8"))
    cfg = load_config(pipeline["config"])
    bundle = load_bundle(tmp / "models" / f"bundle-{cfg.models.production}")

    assert bundle.metadata.config_fingerprint == manifest["config_fingerprint"]
