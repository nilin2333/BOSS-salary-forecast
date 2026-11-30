"""变异测试（任务 M10 / C10）：故意改坏关键代码，看单元测试能不能抓到。

规则（写进 docs/self-assessment.md 与 reports/mutation/report.md）：
- 至少两个步骤：``clean.py``（清洗与目标解析）与 ``decision.py``（点预测决策）；
- 变异体合计 ≥ 15；
- 每个变异体只跑它自己那一步的单测（``STEP_TESTS``），跑到才算「杀掉」；
- 跑完用原文件还原（``finally``），工作区不会残留改动；
- 存活的变异体必须在 ``SURVIVOR_NOTES`` 里写明为什么不补测试，否则本脚本退出码 1。

用法：``uv run python scripts/mutate.py``（产物落 ``reports/mutation/``）。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "mutation"

CLEAN = "src/boss/data/clean.py"
DECISION = "src/boss/evaluation/decision.py"

#: 每一步用哪些测试判定「抓到」；只跑相关子集，变异测试才跑得动
STEP_TESTS: dict[str, tuple[str, ...]] = {
    "clean": ("tests/unit/test_clean.py",),
    "decision": ("tests/unit/test_decision.py",),
}

#: 已知「等价变异」（不改变行为，或选择不补测试），理由见 docs/mutation-review.md
SURVIVOR_NOTES: dict[str, str] = {
    "clean-keep-salary-columns": (
        "等价变异：R9 的 drop 是防御层，最终列选择只保留 KEPT_COLUMNS + 目标列，"
        "输出里本来就没有薪资列；日志里的删除记录仍需要这层（见 docs/mutation-review.md）"
    ),
}


@dataclass(frozen=True)
class Mutant:
    """一处变异：把 old 换成 new（必须在该文件里恰好出现一次）。"""

    mutant_id: str
    step: str
    path: str
    old: str
    new: str
    description: str


MUTANTS: tuple[Mutant, ...] = (
    # ---- 步骤 1：清洗与目标解析 ----
    Mutant(
        "clean-range-max-to-min",
        "clean",
        CLEAN,
        "upper = max(values)",
        "upper = min(values)",
        "区间取最高值 → 取最低值",
    ),
    Mutant(
        "clean-wan-unit",
        "clean",
        CLEAN,
        'if unit == "万":\n        return 10000.0',
        'if unit == "万":\n        return 1000.0',
        "「万」的单位倍数 10000 → 1000",
    ),
    Mutant(
        "clean-k-unit",
        "clean",
        CLEAN,
        'if unit in ("K", "k", "千"):\n        return 1000.0',
        'if unit in ("K", "k", "千"):\n        return 100.0',
        "「K/千」的单位倍数 1000 → 100",
    ),
    Mutant(
        "clean-annual-months",
        "clean",
        CLEAN,
        "return upper / annual_months",
        "return upper * annual_months",
        "年薪折算：除以月数 → 乘以月数",
    ),
    Mutant(
        "clean-daily-rate",
        "clean",
        CLEAN,
        "return upper * workdays_per_month\n",
        "return upper / workdays_per_month\n",
        "日薪折算：乘工作日 → 除工作日",
    ),
    Mutant(
        "clean-hourly-rate",
        "clean",
        CLEAN,
        "return upper * workdays_per_month * hours_per_day",
        "return upper * workdays_per_month",
        "时薪折算：漏乘每日小时数",
    ),
    Mutant(
        "clean-exp-intern",
        "clean",
        CLEAN,
        'if _EXP_DAYS_PER_WEEK.fullmatch(text):\n        return "实习"',
        'if _EXP_DAYS_PER_WEEK.fullmatch(text):\n        return "未知"',
        "「N天/周」→ 实习 改成 → 未知",
    ),
    Mutant(
        "clean-exp-fresh",
        "clean",
        CLEAN,
        'if text in ("在校/应届", "应届生", "1年以内"):\n        return "应届/1年内"',
        'if text in ("在校/应届", "应届生", "1年以内"):\n        return "未知"',
        "应届归并 → 变成未知",
    ),
    Mutant(
        "clean-edu-months",
        "clean",
        CLEAN,
        'if _EDU_MONTHS.fullmatch(text):\n        return "未知"',
        'if _EDU_MONTHS.fullmatch(text):\n        return "本科"',
        "「N个月」的学历 → 未知 改成 → 本科",
    ),
    Mutant(
        "clean-dedupe-keep",
        "clean",
        CLEAN,
        'if keep not in ("first", "last"):',
        'if keep not in ("first",):',
        "去重只允许 first，拒绝 last（把合法配置判成非法）",
    ),
    Mutant(
        "clean-range-contradiction",
        "clean",
        CLEAN,
        "bad = high.notna() & low.notna() & (high < low)",
        "bad = high.notna() & low.notna() & (high > low)",
        "R3 区间矛盾判断反向",
    ),
    Mutant(
        "clean-drop-upper-bound",
        "clean",
        CLEAN,
        "unparsed = unparsed | (work[target_col] > float(valid_max_cny))",
        "unparsed = unparsed",
        "R4 去掉目标上限检查",
    ),
    Mutant(
        "clean-keep-salary-columns",
        "clean",
        CLEAN,
        "work = work.drop(columns=dropped_cols)",
        "work = work",
        "R9 不删除薪资原始列（泄漏风险）",
    ),
    Mutant(
        "clean-split-13",
        "clean",
        CLEAN,
        'base = raw.split("·")[0]  # 去掉「·13薪」',
        "base = raw",
        "不剥离「·13薪」后缀",
    ),
    # ---- 步骤 2：决策规则 ----
    Mutant(
        "decision-cast-int",
        "decision",
        DECISION,
        "return np.asarray(pred, dtype=float)",
        "return np.asarray(pred, dtype=int)",
        "点预测被截断成整数",
    ),
    Mutant(
        "decision-round",
        "decision",
        DECISION,
        "return np.asarray(pred, dtype=float)",
        "return np.round(np.asarray(pred, dtype=float))",
        "点预测被四舍五入",
    ),
    Mutant(
        "decision-clip",
        "decision",
        DECISION,
        "return np.asarray(pred, dtype=float)",
        "return np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)",
        "点预测被压到 0–1（把回归当成概率）",
    ),
    Mutant(
        "decision-sort",
        "decision",
        DECISION,
        "return np.asarray(pred, dtype=float)",
        "return np.sort(np.asarray(pred, dtype=float))",
        "返回前排序，破坏行顺序",
    ),
)


def apply_mutant(mutant: Mutant) -> str:
    """把变异写进文件，返回原始内容（供还原）。不改动前先确认 old 只出现一次。"""

    path = ROOT / mutant.path
    original = path.read_text(encoding="utf-8")
    occurrences = original.count(mutant.old)
    if occurrences != 1:
        raise SystemExit(
            f"变异体 {mutant.mutant_id} 的锚点出现 {occurrences} 次（应为 1）：{mutant.old!r}"
        )
    path.write_text(original.replace(mutant.old, mutant.new, 1), encoding="utf-8")
    return original


def _failure_evidence(output: str) -> str:
    """从 pytest 输出里挑一行最能说明「哪个用例抓到了」的证据。"""

    for line in output.splitlines():
        if line.startswith("FAILED "):
            return line.strip()
    for line in output.splitlines():
        if re.search(r"^\d+ (failed|error)", line.strip()):
            return line.strip()
    return "pytest 退出码非 0"


def run_tests(step: str) -> subprocess.CompletedProcess[str]:
    """只跑这一步相关的单测；任何非 0 退出码都算「抓到」。"""

    return subprocess.run(
        (sys.executable, "-m", "pytest", *STEP_TESTS[step], "-q", "--no-header", "-x"),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()

    for mutant in MUTANTS:
        original = apply_mutant(mutant)
        try:
            step_started = time.perf_counter()
            completed = run_tests(mutant.step)
            elapsed = time.perf_counter() - step_started
        finally:
            (ROOT / mutant.path).write_text(original, encoding="utf-8")

        killed = completed.returncode != 0
        status = (
            "killed"
            if killed
            else ("documented" if mutant.mutant_id in SURVIVOR_NOTES else "survived")
        )
        if killed:
            first_line = _failure_evidence(completed.stdout)
        else:
            first_line = SURVIVOR_NOTES.get(mutant.mutant_id, "测试没抓到")
        results.append(
            {
                "id": mutant.mutant_id,
                "step": mutant.step,
                "file": mutant.path,
                "description": mutant.description,
                "status": status,
                "evidence": first_line.strip(),
                "seconds": round(elapsed, 2),
            }
        )
        print(f"{status:10s} {mutant.mutant_id:28s} {mutant.description}")

    total_seconds = round(time.perf_counter() - started, 1)
    killed_count = sum(1 for item in results if item["status"] == "killed")
    survived = [item for item in results if item["status"] == "survived"]

    report = {
        "steps": sorted(STEP_TESTS),
        "mutants": len(results),
        "killed": killed_count,
        "survived": len(survived),
        "documented": sum(1 for item in results if item["status"] == "documented"),
        "seconds": total_seconds,
        "results": results,
    }
    (REPORT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (REPORT_DIR / "report.md").write_text(render_markdown(report), encoding="utf-8")

    print(
        f"\n变异体 {len(results)} 个：killed {killed_count}，"
        f"survived {len(survived)}（{total_seconds}s）"
    )
    if survived:
        print(
            "有存活的变异体没写理由：请补测试，或在 SURVIVOR_NOTES / docs/mutation-review.md 写明。"
        )
        return 1
    return 0


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 变异测试报告（C10）",
        "",
        f"- 覆盖步骤：{', '.join(f'`{step}`' for step in report['steps'])}",
        f"- 变异体合计：{report['mutants']}；抓到：{report['killed']}；"
        f"存活：{report['survived']}；写明理由：{report['documented']}",
        f"- 用时：{report['seconds']}s（每个变异体只跑本步骤的单测）",
        "",
        "| 变异体 | 步骤 | 改了什么 | 结果 | 证据 |",
        "|---|---|---|---|---|",
    ]
    for item in report["results"]:
        lines.append(
            f"| `{item['id']}` | {item['step']} | {item['description']} | "
            f"{item['status']} | {item['evidence'].replace('|', '/')} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
