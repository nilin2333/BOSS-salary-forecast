"""cli 冒烟测试：`--help` 可用；各子命令能分发到真实逻辑。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from boss import cli
from boss.bundle import BundleError
from boss.config import AppConfig, load_config


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    printed = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in printed


def test_registry_add_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    """D 的 registry 已接通：add 分发到 store，参数透传，不真写注册表。"""

    captured: dict[str, Any] = {}

    def fake_add(
        cfg: object,
        contract: object,
        bundle: str,
        *,
        version: str | None = None,
        actor: str = "cli",
        reason: str = "",
    ) -> Any:
        captured.update(
            bundle=bundle,
            version=version,
            actor=actor,
            reason=reason,
        )
        return SimpleNamespace(
            ref=SimpleNamespace(alias="histgb/v1"),
            path="models/registry/histgb/v1",
        )

    monkeypatch.setattr("boss.registry.add_bundle", fake_add)
    assert cli.main(["registry", "add", "--bundle", "bundle-dir", "--actor", "test"]) == 0
    assert captured == {
        "bundle": "bundle-dir",
        "version": None,
        "actor": "test",
        "reason": "",
    }


def test_serve_without_bundle_returns_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D 的 serve 已接通：没有 champion/production 包时返回 2，而不是 NotImplementedError。

    用临时的空 models_dir 隔离本机 registry/bundle，避免测试依赖本地验收产物。
    """

    base = load_config()
    paths = base.paths.model_copy(update={"models_dir": str(tmp_path / "models")})
    isolated = base.model_copy(update={"paths": paths})
    monkeypatch.setattr("boss.config.load_config", lambda *args, **kwargs: isolated)

    assert cli.main(["serve"]) == 2


def test_prepare_dispatches_with_config_and_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_prepare(argv: Sequence[str]) -> int:
        captured["argv"] = list(argv)
        return 0

    monkeypatch.setattr("boss.data.prepare.main", fake_prepare)
    assert cli.main(["prepare", "--config", "configs/base.yaml"]) == 0
    assert captured["argv"] == [
        "--config",
        "configs/base.yaml",
        "--features",
        "configs/features.yaml",
    ]


def test_train_dispatches_to_run_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """train 已由 B 实现：分发到 ``run_train``，且测试里不真跑训练。

    M8：单元测试不得依赖本机 ``data/``。这里只验证「参数透传 + 返回值」，
    真实训练由 ``boss train`` 手工验收，端到端由 ``tests/e2e`` 用合成数据覆盖。
    """

    captured: dict[str, object] = {}

    def fake_run_train(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {}

    monkeypatch.setattr("boss.evaluation.train.run_train", fake_run_train)

    assert cli.main(["train"]) == 0
    assert captured == {}

    assert cli.main(["train", "--config", "configs/base.yaml"]) == 0
    assert captured == {"config_path": "configs/base.yaml"}


def test_explain_dispatches_without_touching_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """explain 已由 B 实现：分发到 ``_run_explain``；函数层由 test_explain_additivity 覆盖。"""

    monkeypatch.setattr(cli, "_run_explain", lambda args: 7)
    assert cli.main(["explain", "--index", "0"]) == 7


def test_predict_subcommand_is_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    """C 的 predict 已接通：分发到真实逻辑，而不是抛 NotImplementedError。"""

    monkeypatch.setattr(cli, "_run_predict", lambda args: 3)
    assert cli.main(["predict", "--input", "samples.csv"]) == 3


def _cfg_with_tmp_paths(tmp_path: Path) -> AppConfig:
    """把 models_dir / reports_dir 指到临时目录，避免测试碰真实产物。"""

    base = load_config()
    paths = base.paths.model_copy(
        update={
            "models_dir": str(tmp_path / "models"),
            "reports_dir": str(tmp_path / "reports"),
        }
    )
    return base.model_copy(update={"paths": paths})


def test_default_bundle_dir_reads_production_from_eval(tmp_path: Path) -> None:
    """models.production 为 null 时，默认包路径取 reports/eval.json 的 production_model。"""

    cfg = _cfg_with_tmp_paths(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "eval.json").write_text(json.dumps({"production_model": "histgb"}), encoding="utf-8")

    assert cli._default_bundle_dir(cfg) == str(tmp_path / "models" / "bundle-histgb")


def test_default_bundle_dir_requires_report(tmp_path: Path) -> None:
    """没有评估报告时不猜模型名，提示先 train 或用 --bundle。"""

    cfg = _cfg_with_tmp_paths(tmp_path)

    with pytest.raises(BundleError, match="boss train"):
        cli._default_bundle_dir(cfg)
