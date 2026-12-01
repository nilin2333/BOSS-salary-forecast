"""D：服务与注册表验收测试的合成数据夹具（不读真实 data/ 与 models/）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from boss.bundle import save_bundle
from boss.config import AppConfig, load_config
from boss.features.build import MODEL_COLUMNS, TITLE_TYPES
from boss.features.contract import FeaturesContract, load_features_contract
from boss.models.preprocess import build_preprocessor

BundleFactory = Callable[[str, dict[str, float]], Path]
EvalWriter = Callable[..., Path]

_CITIES = ("北京", "杭州", "深圳")
_EXPERIENCE = ("1-3年", "3-5年", "5-10年")


def _feature_frame(rows: int = 24) -> pd.DataFrame:
    """构造与 MODEL_COLUMNS 同列的合成特征表（训练/背景数据共用）。"""

    data: dict[str, list[Any]] = {
        "city": [_CITIES[index % len(_CITIES)] for index in range(rows)],
        "company_type": ["互联网"] * rows,
        "company_size": ["1000-9999"] * rows,
        "experience": [_EXPERIENCE[index % len(_EXPERIENCE)] for index in range(rows)],
        "education": ["本科"] * rows,
        "title_type": [TITLE_TYPES[index % len(TITLE_TYPES)] for index in range(rows)],
        "is_senior": [index % 2 for index in range(rows)],
        "is_architect": [0] * rows,
        "is_intern": [0] * rows,
        "is_urgent": [int(index % 4 == 0) for index in range(rows)],
        "skill_count": [2 + index % 4 for index in range(rows)],
        "benefit_count": [index % 3 for index in range(rows)],
    }
    return pd.DataFrame(data)[list(MODEL_COLUMNS)]


def _fitted_pipeline() -> Pipeline:
    frame = _feature_frame()
    target = [10000.0 + 500.0 * index for index in range(len(frame))]
    pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", Ridge(alpha=1.0))])
    return pipeline.fit(frame, target)


@pytest.fixture()
def contract() -> FeaturesContract:
    return load_features_contract()


@pytest.fixture()
def cfg(tmp_path: Path) -> AppConfig:
    """把 models_dir / reports_dir 指到临时目录，避免碰真实产物。"""

    base = load_config()
    paths = base.paths.model_copy(
        update={
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
        }
    )
    return base.model_copy(update={"paths": paths})


@pytest.fixture()
def bundle_factory(tmp_path: Path) -> BundleFactory:
    """写一个自校验的模型包；test_metrics 决定门禁与报告是否对齐。"""

    def make(name: str, test_metrics: dict[str, float]) -> Path:
        metadata: dict[str, Any] = {
            "model_name": name,
            "features": list(MODEL_COLUMNS),
            "decision": {"rule": "point_estimate"},
            "contribution_unit": "cny_per_month",
            "primary_metric": "mae",
            "config_fingerprint": "a" * 64,
            "data_fingerprint": "b" * 64,
            "metrics": {
                "val_metrics": dict(test_metrics),
                "test_metrics": dict(test_metrics),
                "slices": {},
            },
        }
        background = _feature_frame().head(8)
        return save_bundle(
            _fitted_pipeline(),
            metadata,
            tmp_path / "bundles" / name,
            background=background,
        )

    return make


@pytest.fixture()
def write_eval(tmp_path: Path) -> EvalWriter:
    """写 reports/eval.json；默认 dummy 为基线。"""

    def write(models: dict[str, dict[str, Any]], baseline: str = "dummy") -> Path:
        reports = tmp_path / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        payload = {
            "primary_metric": "mae",
            "baseline_model": baseline,
            "models": models,
        }
        path = reports / "eval.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    return write
