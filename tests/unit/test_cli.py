"""cli 骨架的冒烟测试：`--help` 可用，六条子命令都明确报「未实现」。"""

from __future__ import annotations

import pytest

from boss import cli


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    printed = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in printed


@pytest.mark.parametrize("name", cli.COMMANDS)
def test_subcommand_not_implemented(name: str) -> None:
    with pytest.raises(NotImplementedError):
        cli.main([name])
