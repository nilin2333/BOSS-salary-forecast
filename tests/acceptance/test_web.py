"""D：页面（X10）验收：静态资源、schema 驱动、四态入口。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from boss.bundle import load_bundle
from boss.config import AppConfig
from boss.features.contract import FeaturesContract
from boss.service.deps import LoadedModel
from boss.service.main import create_app

BundleFactory = Callable[[str, dict[str, float]], Path]


@pytest.fixture()
def client(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
) -> TestClient:
    path = bundle_factory("histgb", {"mae": 4000})
    loaded = LoadedModel(
        bundle=load_bundle(path),
        source="explicit",
        champion=None,
        version="test-version",
    )
    return TestClient(create_app(loaded, cfg=cfg, contract=contract))


def test_index_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="predict-form"' in response.text
    assert 'id="fields"' in response.text
    assert 'id="result-empty"' in response.text
    assert 'src="app.js"' in response.text


def test_static_assets_served(client: TestClient) -> None:
    js = client.get("/app.js")
    css = client.get("/styles.css")
    assert js.status_code == 200
    assert css.status_code == 200
    assert js.headers["content-type"].split(";")[0] in {"text/javascript", "application/javascript"}
    assert css.headers["content-type"].startswith("text/css")


def test_controls_follow_schema(client: TestClient, contract: FeaturesContract) -> None:
    schema = client.get("/schema")
    assert schema.status_code == 200
    payload = schema.json()
    assert [field["name"] for field in payload["fields"]] == contract.input_names
    assert payload["target"]["unit"]

    js = client.get("/app.js").text
    assert 'apiGet("/schema")' in js
    assert 'apiPost("/predict"' in js


def test_four_states_are_wired(client: TestClient) -> None:
    html = client.get("/").text
    js = client.get("/app.js").text

    assert 'id="result-empty"' in html  # 空态
    for state in ("loading", "error", "offline"):
        assert f'setStatus("{state}"' in js


def test_batch_ui_is_removed(client: TestClient) -> None:
    html = client.get("/").text
    js = client.get("/app.js").text
    assert "批量" not in html
    assert "batch" not in js.lower()
