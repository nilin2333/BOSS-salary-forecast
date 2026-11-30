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


@pytest.mark.parametrize("name", ["train"])
def test_b_subcommands_are_implemented(name: str) -> None:
    """train 已由 B 实现：绝不再抛 NotImplementedError。

    无数据时它抛 ConfigError（缺 processed 数据），有数据时正常返回 0；
    无论哪种都证明已分发到真实逻辑。explain 由 test_explain_additivity 覆盖。
    """

    from boss.config import ConfigError

    try:
        code = cli.main([name])
    except NotImplementedError:
        pytest.fail(f"{name!r} 仍是骨架（抛出了 NotImplementedError）")
    except ConfigError:
        return  # 缺数据是预期的，恰好证明走到了真实实现
    else:
        assert code == 0


def test_predict_subcommand_is_implemented() -> None:
    """C 的 predict 已接通：分发到真实逻辑（无模型包时报 BundleError，不是 NotImplemented）。"""

    # 没有 models/bundle-histgb 时应返回 2 并打印「模型包不可用」，而不是抛 NotImplementedError
    assert cli.main(["predict", "--input", "samples.csv"]) == 2
