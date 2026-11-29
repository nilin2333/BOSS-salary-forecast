"""cli 冒烟测试：`--help` 可用；prepare 已接通，其余子命令明确报「未实现」。"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from boss import cli


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    printed = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in printed


@pytest.mark.parametrize("name", [c for c in cli.COMMANDS if c != "prepare"])
def test_subcommand_not_implemented(name: str) -> None:
    with pytest.raises(NotImplementedError):
        cli.main([name])


def test_prepare_dispatches_with_remaining_args(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_prepare(argv: Sequence[str]) -> int:
        captured["argv"] = list(argv)
        return 0

    monkeypatch.setattr("boss.data.prepare.main", fake_prepare)
    assert cli.main(["prepare", "--config", "configs/base.yaml"]) == 0
    assert captured["argv"] == ["--config", "configs/base.yaml"]
