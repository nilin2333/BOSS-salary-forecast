"""cli 冒烟测试：`--help` 可用；已实现的子命令能分发到真实逻辑，
未实现的子命令明确报「未实现」。"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from boss import cli

#: 尚未实现的子命令（D：registry、serve）
UNIMPLEMENTED: tuple[str, ...] = ("registry", "serve")


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    printed = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in printed


@pytest.mark.parametrize("name", UNIMPLEMENTED)
def test_unimplemented_subcommands(name: str) -> None:
    with pytest.raises(NotImplementedError):
        cli.main([name])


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


def test_predict_subcommand_is_implemented() -> None:
    """C 的 predict 已接通：分发到真实逻辑（无模型包时报 BundleError，不是 NotImplemented）。"""

    # 没有 models/bundle-histgb 时应返回 2 并打印「模型包不可用」，而不是抛 NotImplementedError
    assert cli.main(["predict", "--input", "samples.csv"]) == 2
