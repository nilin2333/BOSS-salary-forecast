"""D：三条晋升门禁（registry.md「三条门禁」）。

只读 ``reports/eval.json`` 的快照，不重算任何指标；阈值全部由调用方从
``base.yaml`` 传入，本模块没有数字常数（除指标方向表本身）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from boss.registry.errors import GateInputError

#: 指标方向：-1 = 越小越好，1 = 越大越好；未知指标直接拒绝，不猜
_DIRECTIONS: dict[str, int] = {"mae": -1, "rmse": -1, "r2": 1}


@dataclass(frozen=True)
class GateCheck:
    """一条门禁的判定结果；``detail`` 必须写进实际数值，便于审计排障。"""

    name: str
    skipped: bool
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "skipped": self.skipped,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GateResult:
    """三条门禁的汇总；``passed`` 是「没有失败项」的真值。"""

    primary: str
    candidate: float
    baseline: float
    champion: float | None
    worst_slice_gap: float | None
    checks: tuple[GateCheck, ...]
    passed: bool

    def metrics_payload(self) -> dict[str, Any]:
        """审计里的 ``metrics`` 段（键固定，顺序固定）。"""

        return {
            "primary": self.primary,
            "candidate": self.candidate,
            "baseline": self.baseline,
            "champion": self.champion,
            "worst_slice_gap": self.worst_slice_gap,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": [check.to_dict() for check in self.checks]}


def evaluate_gate(
    candidate_snapshot: Mapping[str, Any],
    candidate_model: str,
    champion_snapshot: Mapping[str, Any] | None,
    champion_model: str | None,
    *,
    primary: str,
    tolerance: float,
    slice_gap_max: float,
) -> GateResult:
    """执行基线、现任、切片差距三条门禁；输入不完整抛 ``GateInputError``。"""

    direction = _DIRECTIONS.get(primary)
    if direction is None:
        raise GateInputError(
            f"未知主指标 {primary!r} 的方向；只支持 {sorted(_DIRECTIONS)}，"
            "请检查 base.yaml 的 metrics.primary"
        )

    baseline_model = candidate_snapshot.get("baseline_model")
    if not isinstance(baseline_model, str) or not baseline_model:
        raise GateInputError("候选快照缺少 baseline_model，无法执行基线门禁")

    candidate = _test_metric(candidate_snapshot, candidate_model, primary, "候选快照")
    baseline = _test_metric(candidate_snapshot, baseline_model, primary, "候选快照")

    checks: list[GateCheck] = [_baseline_check(candidate, baseline, direction)]
    champion: float | None = None
    if champion_snapshot is None or champion_model is None:
        checks.append(
            GateCheck(
                name="champion",
                skipped=True,
                passed=True,
                detail="当前没有 champion，跳过现任门禁",
            )
        )
    else:
        champion = _test_metric(champion_snapshot, champion_model, primary, "现任快照")
        checks.append(_champion_check(candidate, champion, tolerance, direction))

    slice_check, worst_gap = _slice_check(
        _candidate_slices(candidate_snapshot, candidate_model),
        candidate,
        primary,
        slice_gap_max,
        direction,
    )
    checks.append(slice_check)

    passed = all(check.passed or check.skipped for check in checks)
    return GateResult(
        primary=primary,
        candidate=candidate,
        baseline=baseline,
        champion=champion,
        worst_slice_gap=worst_gap,
        checks=tuple(checks),
        passed=passed,
    )


def _test_metric(snapshot: Mapping[str, Any], model_name: str, primary: str, where: str) -> float:
    """从一个快照里取某模型的主指标；缺键/NaN 都指出具体位置。"""

    models = snapshot.get("models")
    if not isinstance(models, Mapping):
        raise GateInputError(f"{where} 缺少 models 段")
    entry = models.get(model_name)
    if not isinstance(entry, Mapping):
        raise GateInputError(f"{where} 里没有模型 {model_name!r} 的条目")
    test_metrics = entry.get("test_metrics")
    if not isinstance(test_metrics, Mapping):
        raise GateInputError(f"{where} 的模型 {model_name!r} 缺少 test_metrics")
    if primary not in test_metrics:
        raise GateInputError(
            f"{where} 的模型 {model_name!r} 缺少主指标 {primary!r}；实际指标 {sorted(test_metrics)}"
        )
    value = test_metrics[primary]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise GateInputError(
            f"{where} 的模型 {model_name!r} 主指标 {primary!r} 不是数字：{value!r}"
        )
    metric = float(value)
    if math.isnan(metric):
        raise GateInputError(f"{where} 的模型 {model_name!r} 主指标 {primary!r} 是 NaN")
    return metric


def _relation(direction: int, passed: bool) -> str:
    """按指标方向与实际结果给出比较符号，避免失败时仍显示 ``<=``。"""

    if direction < 0:
        return "<=" if passed else ">"
    return ">=" if passed else "<"


def _baseline_check(candidate: float, baseline: float, direction: int) -> GateCheck:
    passed = candidate <= baseline if direction < 0 else candidate >= baseline
    relation = _relation(direction, passed)
    return GateCheck(
        name="baseline",
        skipped=False,
        passed=passed,
        detail=f"cand {candidate:.4f} {relation} base {baseline:.4f}",
    )


def _champion_check(
    candidate: float, champion: float, tolerance: float, direction: int
) -> GateCheck:
    # 允许比现任差一个 tolerance；越大越好的指标方向相反
    threshold = champion + tolerance if direction < 0 else champion - tolerance
    passed = candidate <= threshold if direction < 0 else candidate >= threshold
    relation = _relation(direction, passed)
    return GateCheck(
        name="champion",
        skipped=False,
        passed=passed,
        detail=(
            f"cand {candidate:.4f} {relation} champ {champion:.4f} + tolerance {tolerance:.4f}"
        ),
    )


def _candidate_slices(snapshot: Mapping[str, Any], model_name: str) -> Mapping[str, Any] | None:
    """候选切片：B 的报告放在 ``models.<name>.slices``；兼容顶层 ``slices`` 的旧格式。"""

    models = snapshot.get("models")
    if isinstance(models, Mapping):
        entry = models.get(model_name)
        if isinstance(entry, Mapping):
            slices = entry.get("slices")
            if isinstance(slices, Mapping) and slices:
                return slices
    top = snapshot.get("slices")
    return top if isinstance(top, Mapping) else None


def _slice_check(
    slices: Mapping[str, Any] | None,
    candidate: float,
    primary: str,
    slice_gap_max: float,
    direction: int,
) -> tuple[GateCheck, float | None]:
    """按相对差距取最差切片组；无可用组时记为通过并写明原因。"""

    if not slices:
        return (
            GateCheck(
                name="slice_gap",
                skipped=False,
                passed=True,
                detail="无可用切片组",
            ),
            None,
        )

    worst_gap = 0.0
    worst_label = ""
    for slice_name, payload in slices.items():
        if not isinstance(payload, Mapping):
            continue
        groups = payload.get("groups")
        if not isinstance(groups, Mapping):
            continue
        for group_name, metrics in groups.items():
            if not isinstance(metrics, Mapping):
                continue
            value = metrics.get(primary)
            if value is None:
                return (
                    GateCheck(
                        name="slice_gap",
                        skipped=False,
                        passed=False,
                        detail=f"切片 {slice_name}/{group_name} 缺少主指标 {primary}",
                    ),
                    None,
                )
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return (
                    GateCheck(
                        name="slice_gap",
                        skipped=False,
                        passed=False,
                        detail=f"切片 {slice_name}/{group_name} 的主指标不是数字：{value!r}",
                    ),
                    None,
                )
            metric = float(value)
            if math.isnan(metric):
                return (
                    GateCheck(
                        name="slice_gap",
                        skipped=False,
                        passed=False,
                        detail=f"切片 {slice_name}/{group_name} 的主指标是 NaN",
                    ),
                    None,
                )
            gap = _relative_gap(metric, candidate, direction)
            if gap > worst_gap:
                worst_gap = gap
                worst_label = f"{slice_name}/{group_name}"

    if not worst_label:
        return (
            GateCheck(
                name="slice_gap",
                skipped=False,
                passed=True,
                detail="无可用切片组",
            ),
            None,
        )

    passed = worst_gap <= slice_gap_max
    relation = "<=" if passed else ">"
    return (
        GateCheck(
            name="slice_gap",
            skipped=False,
            passed=passed,
            detail=f"worst {worst_label} gap {worst_gap:.4f} {relation} {slice_gap_max:.4f}",
        ),
        worst_gap,
    )


def _relative_gap(value: float, overall: float, direction: int) -> float:
    """切片组相对整体的差距（越小越好的指标用 group-overall，反之取反）。"""

    if overall == 0:
        return 0.0 if value == 0 else math.inf
    delta = value - overall if direction < 0 else overall - value
    return delta / abs(overall)
