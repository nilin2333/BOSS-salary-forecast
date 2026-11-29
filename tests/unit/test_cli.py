"""cli 冒烟测试：`--help` 可用；未实现的子命令明确报「未实现」，
已实现的（B：train / explain）能分发到真实逻辑而不是骨架。"""

from __future__ import annotations

import pytest

from boss import cli

#: 尚未实现的子命令（A：prepare；C：predict；D：registry、serve）
UNIMPLEMENTED: tuple[str, ...] = ("prepare", "predict", "registry", "serve")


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


@pytest.mark.parametrize("name", ["train", "explain"])
def test_b_subcommands_are_implemented(name: str) -> None:
    """train / explain 已由 B 实现：绝不再抛 NotImplementedError。

    无数据时它们抛 ConfigError（缺 processed 数据），有数据时正常返回 0；
    无论哪种都证明已分发到真实逻辑。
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
