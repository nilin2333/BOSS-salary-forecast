"""本地质量门：按 CI 的顺序把每一项检查跑一遍，失败即停。

只依赖标准库；所有检查命令都能在不联网的干净环境里用 `uv run` 复现。
用法：uv run python scripts/ci.py
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Step:
    """一项检查：名字 + 完整命令行。"""

    name: str
    command: tuple[str, ...]


def _tool(name: str, *args: str) -> tuple[str, ...]:
    """在 PATH（uv run 会把 .venv/Scripts 放进去）里找可执行文件。"""
    executable = shutil.which(name)
    if executable is None:
        raise SystemExit(f"找不到 {name}，请先在仓库根目录执行 uv sync")
    return (executable, *args)


def build_steps() -> tuple[Step, ...]:
    return (
        Step("ruff 静态检查", _tool("ruff", "check", ".")),
        Step("ruff 格式检查", _tool("ruff", "format", "--check", ".")),
        Step("mypy 类型检查", _tool("mypy", "src", "tests", "scripts")),
        Step("import-linter 分层契约", _tool("lint-imports")),
        Step("pytest 测试与覆盖率", _tool("pytest", "--cov", "--cov-report=term-missing")),
    )


def run(step: Step) -> float:
    """跑一步，打印耗时；失败时带上退出码退出。"""
    print(f"\n==> {step.name}: {' '.join(step.command)}")
    started = time.perf_counter()
    completed = subprocess.run(step.command, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        print(f"FAIL {step.name}（{elapsed:.1f}s，退出码 {completed.returncode}）")
        raise SystemExit(completed.returncode)
    print(f"OK   {step.name}（{elapsed:.1f}s）")
    return elapsed


def main() -> int:
    total = 0.0
    steps = build_steps()
    for step in steps:
        total += run(step)
    print(f"\n全部 {len(steps)} 项检查通过，总用时 {total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
