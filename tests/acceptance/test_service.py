"""推理服务验收（serve.md「完成标准与验收命令」）。

覆盖：/health、/schema 与 features.yaml 一致、单条正常 + 加和不变量、
缺字段/未知字段/枚举越界 422、批量 1001 条 413、空批量 422、无包 503。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from boss.bundle import load_bundle
from boss.config import AppConfig
from boss.features.build import MODEL_COLUMNS
from boss.features.contract import FeaturesContract
from boss.service.deps import LoadedModel
from boss.service.main import create_app

BundleFactory = Callable[[str, dict[str, float]], Path]


def _record() -> dict[str, str]:
    return {
        "职位": "高级后端开发工程师",
        "地区": "杭州",
        "公司类型": "互联网/软件",
        "公司规模": "1000-9999",
        "工作经验": "3-5年",
        "学历要求": "本科",
        "技能要求": "Python Go MySQL Redis",
    }


def _loaded(bundle_factory: BundleFactory) -> LoadedModel:
    path = bundle_factory("histgb", {"mae": 4000})
    return LoadedModel(
        bundle=load_bundle(path),
        source="explicit",
        champion=None,
        version="unversioned",
    )


@pytest.fixture()
def client(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
) -> TestClient:
    app = create_app(_loaded(bundle_factory), cfg=cfg, contract=contract)
    return TestClient(app)


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"]["name"] == "histgb"
    assert body["model"]["version"] == "unversioned"
    assert body["model"]["source"] == "explicit"
    assert len(body["model"]["config_fingerprint"]) == 64


def test_schema_matches_features_yaml(
    client: TestClient, cfg: AppConfig, contract: FeaturesContract
) -> None:
    response = client.get("/schema")
    assert response.status_code == 200
    body = response.json()
    assert body["batch_limit"] == cfg.service.max_batch_size
    assert body["target"] == {"name": cfg.label.name, "unit": cfg.label.unit}

    fields = body["fields"]
    assert [field["name"] for field in fields] == contract.input_names
    for payload, spec in zip(fields, contract.input_fields, strict=True):
        assert payload["allowed"] == spec.allowed
        assert payload["required"] == spec.required
        assert payload["label"] == (spec.label or spec.name)


def test_predict_returns_prediction_and_additive_explanation(
    client: TestClient, cfg: AppConfig
) -> None:
    response = client.post("/predict", json=_record())
    assert response.status_code == 200
    body = response.json()

    value = body["prediction"]["value"]
    assert isinstance(value, float)
    explanation = body["explanation"]
    contributions = explanation["contributions"]
    assert [item["feature"] for item in contributions] == list(MODEL_COLUMNS)
    reconstructed = explanation["expected_value"] + sum(item["value"] for item in contributions)
    assert abs(reconstructed - value) <= cfg.explain.additivity_tolerance


def test_predict_requires_all_fields(client: TestClient) -> None:
    payload = _record()
    payload.pop("地区")
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["field"] == "地区"


def test_predict_rejects_unknown_field(client: TestClient) -> None:
    payload = _record()
    payload["foo"] = "bar"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["field"] == "foo"


def test_predict_rejects_value_out_of_allowed(client: TestClient) -> None:
    payload = _record()
    payload["地区"] = "火星"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["field"] == "地区"


def test_predict_rejects_company_type_out_of_allowed(client: TestClient) -> None:
    payload = _record()
    payload["公司类型"] = "1"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["field"] == "公司类型"
    assert "互联网/软件" in body["message"]


def test_predict_rejects_unknown_skill_token(client: TestClient) -> None:
    payload = _record()
    payload["技能要求"] = "Python 1"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["field"] == "技能要求"
    assert "1" in body["message"]


def test_batch_rejects_too_many_items(client: TestClient, cfg: AppConfig) -> None:
    items = [_record() for _ in range(cfg.service.max_batch_size + 1)]
    response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 413
    body = response.json()
    assert body["code"] == "batch_too_large"
    assert str(cfg.service.max_batch_size + 1) in body["message"]
    assert str(cfg.service.max_batch_size) in body["message"]


def test_batch_rejects_empty_items(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"items": []})
    assert response.status_code == 422
    assert response.json()["field"] == "items"


def test_batch_predicts_without_explanation(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"items": [_record(), _record()]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [item["index"] for item in body["items"]] == [0, 1]
    assert all("explanation" not in item for item in body["items"])


def test_batch_validation_field_uses_json_path(client: TestClient) -> None:
    broken: dict[str, Any] = _record()
    broken["地区"] = "火星"
    response = client.post("/predict/batch", json={"items": [_record(), broken]})
    assert response.status_code == 422
    assert response.json()["field"] == "items[1].地区"


def test_health_returns_503_without_bundle(cfg: AppConfig, contract: FeaturesContract) -> None:
    with TestClient(create_app(None, cfg=cfg, contract=contract)) as client:
        response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "bundle_unavailable"
