"""本地质量门：门槛从 ``configs/base.yaml`` 的 ``quality`` 段读，按固定顺序跑，失败即停。

只依赖标准库 + PyYAML；所有检查命令都能在不联网的干净环境里用 ``uv run`` 复现。
用法：``uv run python scripts/ci.py``

为什么不把门槛写在脚本里：``脚本里写死 60`` 和 ``pyproject 里写死 60`` 是同一个数字的两份拷贝，
调低任何一份都不该悄悄生效。这里只读配置，配置改低时 ``tests/architecture/test_guards.py`` 会变红。
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "base.yaml"

#: 质量门的道数（顺序即执行顺序）；与 ``quality.ci_steps`` 对照，
#: 数量对不上说明有人加门/删门却没同步配置。
STEP_NAMES: tuple[str, ...] = (
    "ruff 静态检查",
    "ruff 格式检查",
    "mypy 严格类型检查",
    "import-linter 分层契约",
    "pytest 测试与覆盖率",
)

_REQUIRED_KEYS: tuple[str, ...] = (
    "coverage_min",
    "import_contracts_min",
    "ci_steps",
    "mypy_strict",
)
_CONTRACTS_KEPT = re.compile(r"Contracts:\s*(\d+)\s*kept")


@dataclass(frozen=True)
class Step:
    """一项检查：名字 + 完整命令行（+ 可选的契约条数下限）。"""

    name: str
    command: tuple[str, ...]
    min_contracts: int = 0


def load_quality() -> dict[str, Any]:
    """读 ``base.yaml`` 的 quality 段；缺段、缺键直接失败，不静默用默认值。"""

    if not BASE_CONFIG.exists():
        raise SystemExit(f"找不到配置文件：{BASE_CONFIG}")
    data = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8")) or {}
    quality = data.get("quality")
    if not isinstance(quality, dict):
        raise SystemExit("configs/base.yaml 缺少 quality 段：质量门槛只允许写在那里")
    missing = [key for key in _REQUIRED_KEYS if key not in quality]
    if missing:
        raise SystemExit(f"configs/base.yaml 的 quality 段缺少键：{missing}")
    return quality


def _tool(name: str, *args: str) -> tuple[str, ...]:
    """在 PATH（uv run 会把 .venv/Scripts 放进去）里找可执行文件。"""

    executable = shutil.which(name)
    if executable is None:
        raise SystemExit(f"找不到 {name}，请先在仓库根目录执行 uv sync")
    return (executable, *args)


def build_steps(quality: Mapping[str, Any]) -> tuple[Step, ...]:
    """按配置拼出五道门；门槛数字全部来自 quality 段。"""

    coverage_min = int(quality["coverage_min"])
    contracts_min = int(quality["import_contracts_min"])
    return (
        Step(STEP_NAMES[0], _tool("ruff", "check", ".")),
        Step(STEP_NAMES[1], _tool("ruff", "format", "--check", ".")),
        Step(STEP_NAMES[2], _tool("mypy", "--strict", "src", "tests", "scripts")),
        Step(STEP_NAMES[3], _tool("lint-imports"), min_contracts=contracts_min),
        Step(
            STEP_NAMES[4],
            _tool(
                "pytest",
                "--cov",
                "--cov-report=term-missing",
                f"--cov-fail-under={coverage_min}",
            ),
        ),
    )


def _run_captured(step: Step) -> tuple[subprocess.CompletedProcess[str], float]:
    """抓输出的步骤（要数契约条数）：强制子进程用 UTF-8，避免中文契约名在 GBK 控制台变乱码。"""

    started = time.perf_counter()
    completed = subprocess.run(
        step.command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    return completed, time.perf_counter() - started


def run(step: Step) -> float:
    """跑一步；失败带退出码退出。带契约下限的步骤还要数清契约条数。"""

    print(f"\n==> {step.name}: {' '.join(step.command)}")
    if step.min_contracts:
        completed, elapsed = _run_captured(step)
        if completed.returncode != 0:
            print(f"FAIL {step.name}（{elapsed:.1f}s，退出码 {completed.returncode}）")
            raise SystemExit(completed.returncode)
        match = _CONTRACTS_KEPT.search(completed.stdout)
        kept = int(match.group(1)) if match else 0
        if kept < step.min_contracts:
            print(
                f"FAIL {step.name}：只剩 {kept} 条契约，"
                f"quality.import_contracts_min={step.min_contracts}（删契约 = 放宽检查）"
            )
            raise SystemExit(1)
        print(f"OK   {step.name}（{elapsed:.1f}s，{kept} 条契约）")
        return elapsed

    started = time.perf_counter()
    completed_simple = subprocess.run(step.command, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - started
    if completed_simple.returncode != 0:
        print(f"FAIL {step.name}（{elapsed:.1f}s，退出码 {completed_simple.returncode}）")
        raise SystemExit(completed_simple.returncode)
    print(f"OK   {step.name}（{elapsed:.1f}s）")
    return elapsed


def main() -> int:
    # 控制台可能是 GBK：抓来的输出里难免有无法编码的字符，宁可替换也不要整条门崩在这里
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")

    quality = load_quality()
    steps = build_steps(quality)
    expected = int(quality["ci_steps"])
    if len(steps) != expected:
        print(
            f"FAIL 质量门道数 {len(steps)} ≠ configs/base.yaml 的 quality.ci_steps={expected}",
            file=sys.stderr,
        )
        return 1

    total = 0.0
    for step in steps:
        total += run(step)
    print(
        f"\n全部 {len(steps)} 项检查通过（覆盖率门槛 {quality['coverage_min']}%、"
        f"契约下限 {quality['import_contracts_min']} 条），总用时 {total:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
