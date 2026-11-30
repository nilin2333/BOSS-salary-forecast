"""B13 / X1：插件注册表 —— 加模型只加一个文件，调用方一行不改。

验收口径（分工.md B13）：
- >=3 个模型（含基线）已登记；
- @register 登记，配置切名即可切换；
- 新增模型只需新建一个文件，无需改动 models/__init__.py 或 train 调用方。
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import boss.models as models
from boss.config import load_config
from boss.models import registry


def test_at_least_three_models_registered_including_baseline() -> None:
    names = models.available_models()
    assert len(names) >= 3
    assert "dummy" in names


def test_config_can_switch_model_by_name() -> None:
    cfg = load_config()
    for name in models.available_models():
        pipe = models.build_model(name, seed=7, params=cfg.models.params.get(name, {}))
        assert "preprocess" in pipe.named_steps
        assert "model" in pipe.named_steps


def test_unknown_model_error_lists_registered() -> None:
    with pytest.raises(KeyError) as excinfo:
        models.get_model("nope")
    message = str(excinfo.value)
    assert "未知模型" in message
    for name in models.available_models():
        assert name in message


def test_duplicate_register_raises() -> None:
    with pytest.raises(ValueError, match="已注册"):

        @registry.register("dummy")
        def _duplicate(seed: int = 42, params: dict[str, object] | None = None) -> None:
            return None


def test_new_file_is_auto_registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """核心验收：只新建一个 .py 文件、不改 __init__，模型就能被找到。"""

    plugin = tmp_path / "auto_plugin_model.py"
    plugin.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from typing import Any
            from sklearn.dummy import DummyClassifier
            from sklearn.pipeline import Pipeline
            from boss.models.preprocess import build_preprocessor
            from boss.models.registry import register

            @register("auto_plugin", kind="自动插件")
            def make_auto(seed: int = 42, params: dict[str, Any] | None = None) -> Pipeline:
                return Pipeline(
                    [
                        ("preprocess", build_preprocessor()),
                        ("model", DummyClassifier(strategy="most_frequent", random_state=seed)),
                    ]
                )
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(models, "_LOADED", False, raising=False)
    monkeypatch.setattr(models, "__path__", list(models.__path__) + [str(tmp_path)], raising=False)
    models._discover()

    assert "auto_plugin" in models.available_models()
    assert models.model_kind("auto_plugin") == "自动插件"
    pipe = models.build_model("auto_plugin", seed=1, params={})
    assert "model" in pipe.named_steps
