"""模型注册表的存储层（registry.md「目录与文件格式」「命令规格」）。

目录：``<models_dir>/registry/{aliases.json,audit.jsonl,<name>/<version>/}``。
版本号全库单调递增、不复用；别名只有一份真相；状态变化一律先写审计再改别名。
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from boss.bundle import (
    BACKGROUND_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    Bundle,
    BundleError,
    BundleMetadata,
    load_bundle,
)
from boss.config import AppConfig, resolve_path
from boss.features.contract import FeaturesContract
from boss.registry import audit
from boss.registry.errors import (
    BundleIncomplete,
    GateRejected,
    RegistryCorrupt,
    RegistryError,
    ReportMismatch,
    VersionConflict,
)
from boss.registry.gate import GateResult, evaluate_gate

#: 注册表目录名是结构常量，不是口径数字，不进 base.yaml
REGISTRY_DIRNAME = "registry"
ALIASES_FILENAME = "aliases.json"
EVAL_FILENAME = "eval.json"

_ALIAS_PATTERN = re.compile(r"^[^/]+/v\d+$")
_VERSION_PATTERN = re.compile(r"^v(\d+)$")

#: 拷贝包时必须带的文件（背景数据可选）
_REQUIRED_BUNDLE_FILES: tuple[str, ...] = (MODEL_FILENAME, METADATA_FILENAME)


@dataclass(frozen=True)
class VersionRef:
    """一个已登记版本的唯一引用（``name/vN``）。"""

    model_name: str
    version: str

    @property
    def alias(self) -> str:
        return f"{self.model_name}/{self.version}"


@dataclass(frozen=True)
class RegisterResult:
    ref: VersionRef
    path: Path


@dataclass(frozen=True)
class PromoteResult:
    ref: VersionRef
    gate: GateResult
    previous_champion: str | None


@dataclass(frozen=True)
class RollbackResult:
    ref: VersionRef
    previous_champion: str


def registry_root(cfg: AppConfig) -> Path:
    """``resolve_path(models_dir)/registry``；不做任何隐式写入。"""

    return resolve_path(cfg.paths.models_dir) / REGISTRY_DIRNAME


def ensure_registry(root: Path) -> None:
    """首次任一 registry 命令自动建目录与空别名，不手写种子文件。"""

    root.mkdir(parents=True, exist_ok=True)
    if not (root / ALIASES_FILENAME).exists():
        write_aliases(root, {"champion": None, "challenger": None})


def load_aliases(root: Path) -> dict[str, str | None]:
    """读别名；缺失即初始化。非法内容或指向不存在的版本抛 ``RegistryCorrupt``。"""

    ensure_registry(root)
    payload = _read_json_object(root / ALIASES_FILENAME, "aliases.json", RegistryCorrupt)
    unknown = sorted(set(payload) - {"champion", "challenger"})
    if unknown:
        raise RegistryCorrupt(f"aliases.json 含未知键 {unknown}；只允许 champion/challenger")
    aliases: dict[str, str | None] = {}
    for key in ("champion", "challenger"):
        value = payload.get(key)
        if value is None:
            aliases[key] = None
            continue
        if not isinstance(value, str) or not _ALIAS_PATTERN.match(value):
            raise RegistryCorrupt(f"aliases.json 的 {key} 必须是 null 或 name/vN，实际 {value!r}")
        version_dir = root / value
        if not version_dir.is_dir():
            raise RegistryCorrupt(f"aliases.json 的 {key} 指向不存在的版本：{value}")
        aliases[key] = value
    return aliases


def write_aliases(root: Path, aliases: Mapping[str, str | None]) -> None:
    """原子写别名（临时文件 + ``os.replace``）；失败时旧文件保持不变。"""

    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "champion": aliases.get("champion"),
        "challenger": aliases.get("challenger"),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    target = root / ALIASES_FILENAME
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def parse_ref(ref: str) -> tuple[str | None, str]:
    """把 ``vN`` / ``name/vN`` 解析成 (name 或 None, version)。"""

    text = ref.strip()
    version = _VERSION_PATTERN.match(text)
    if version:
        return None, text
    if "/" in text:
        name, _, ver = text.partition("/")
        if name and _VERSION_PATTERN.match(ver):
            return name, ver
    raise RegistryCorrupt(f"版本引用格式应为 vN 或 name/vN，实际 {ref!r}")


def resolve_version(root: Path, ref: str) -> tuple[VersionRef, Path]:
    """定位版本目录；不存在或不唯一都报错，不猜。"""

    name, version = parse_ref(ref)
    if name is not None:
        path = root / name / version
        if not path.is_dir():
            raise RegistryCorrupt(f"版本 {name}/{version} 未登记：{path}")
        return VersionRef(model_name=name, version=version), path

    matches = [candidate for candidate in root.glob(f"*/{version}") if candidate.is_dir()]
    if not matches:
        raise RegistryCorrupt(f"版本 {version} 未登记")
    if len(matches) > 1:
        names = sorted(match.parent.name for match in matches)
        raise RegistryCorrupt(f"版本 {version} 在多个模型下存在：{names}；请用 name/{version} 指定")
    path = matches[0]
    return VersionRef(model_name=path.parent.name, version=version), path


def add_bundle(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_dir: str | Path,
    *,
    version: str | None = None,
    actor: str = "cli",
    reason: str = "",
) -> RegisterResult:
    """登记一个模型包：核对特征与报告、分配版本、快照报告、写审计、挂 challenger。"""

    root = registry_root(cfg)
    ensure_registry(root)
    source = Path(bundle_dir)
    bundle = _load_version_bundle(source, contract, what="待登记的模型包")

    reports_eval = resolve_path(cfg.paths.reports_dir) / "eval.json"
    snapshot = _read_json_object(reports_eval, "reports/eval.json", ReportMismatch)
    _assert_snapshot_matches(snapshot, bundle.metadata, cfg.metrics.report_float_precision)

    chosen = _choose_version(root, bundle.metadata.model_name, version)
    ref = VersionRef(model_name=bundle.metadata.model_name, version=chosen)
    target = root / ref.model_name / ref.version
    _copy_bundle(source, target)
    _write_json_atomic(target / EVAL_FILENAME, snapshot)

    metrics = _register_metrics(snapshot, cfg, bundle.metadata.model_name)
    gate_result: dict[str, Any] = {"passed": True, "checks": []}
    audit.append(
        root,
        actor=actor,
        action="register",
        from_version=None,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=gate_result,
        reason=reason,
    )

    aliases = load_aliases(root)
    aliases["challenger"] = ref.alias
    _commit_aliases(
        root,
        aliases,
        actor=actor,
        from_version=None,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=gate_result,
        reason=reason,
    )
    return RegisterResult(ref=ref, path=target)


def promote(
    cfg: AppConfig,
    contract: FeaturesContract,
    ref_text: str,
    *,
    actor: str = "cli",
    reason: str = "",
) -> PromoteResult:
    """执行三条门禁；通过才把 champion 指向目标，拒绝时别名逐字节不变。"""

    root = registry_root(cfg)
    aliases = load_aliases(root)
    ref, version_dir = resolve_version(root, ref_text)
    _load_version_bundle(version_dir, contract, what=f"版本 {ref.alias}")
    snapshot = _read_version_snapshot(version_dir, ref)

    champion_alias = aliases.get("champion")
    champion_ref: VersionRef | None = None
    champion_snapshot: dict[str, Any] | None = None
    if champion_alias is not None:
        champion_ref, champion_dir = resolve_version(root, champion_alias)
        champion_snapshot = _read_version_snapshot(champion_dir, champion_ref)

    result = evaluate_gate(
        snapshot,
        ref.model_name,
        champion_snapshot,
        champion_ref.model_name if champion_ref is not None else None,
        primary=cfg.metrics.primary,
        tolerance=cfg.gate.tolerance,
        slice_gap_max=cfg.gate.slice_gap_max,
    )
    metrics = result.metrics_payload()

    if not result.passed:
        audit.append(
            root,
            actor=actor,
            action="promote_rejected",
            from_version=champion_alias,
            to_version=ref.alias,
            metrics=metrics,
            gate_result=result.to_dict(),
            reason=reason,
        )
        failed = [check for check in result.checks if not check.passed and not check.skipped]
        detail = "；".join(f"{check.name}: {check.detail}" for check in failed)
        raise GateRejected(f"{ref.alias} 未通过门禁：{detail}")

    audit.append(
        root,
        actor=actor,
        action="promote",
        from_version=champion_alias,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=result.to_dict(),
        reason=reason,
    )
    aliases["champion"] = ref.alias
    aliases["challenger"] = None
    _commit_aliases(
        root,
        aliases,
        actor=actor,
        from_version=champion_alias,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=result.to_dict(),
        reason=reason,
    )
    return PromoteResult(ref=ref, gate=result, previous_champion=champion_alias)


def rollback(
    cfg: AppConfig,
    contract: FeaturesContract,
    ref_text: str,
    *,
    actor: str = "cli",
    reason: str = "",
) -> RollbackResult:
    """应急回退：不跑门禁，先审计再把 champion 指回目标；challenger 不动。"""

    root = registry_root(cfg)
    aliases = load_aliases(root)
    champion = aliases.get("champion")
    if champion is None:
        raise RegistryError("当前没有 champion，无法回退；请先 promote 一个版本")

    ref, version_dir = resolve_version(root, ref_text)
    _load_version_bundle(version_dir, contract, what=f"版本 {ref.alias}")

    metrics: dict[str, Any] = {
        "primary": cfg.metrics.primary,
        "candidate": None,
        "baseline": None,
        "champion": None,
        "worst_slice_gap": None,
    }
    gate_result: dict[str, Any] = {"passed": True, "checks": []}
    audit.append(
        root,
        actor=actor,
        action="rollback",
        from_version=champion,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=gate_result,
        reason=reason,
    )
    aliases["champion"] = ref.alias
    _commit_aliases(
        root,
        aliases,
        actor=actor,
        from_version=champion,
        to_version=ref.alias,
        metrics=metrics,
        gate_result=gate_result,
        reason=reason,
    )
    return RollbackResult(ref=ref, previous_champion=champion)


def _commit_aliases(
    root: Path,
    aliases: dict[str, str | None],
    *,
    actor: str,
    from_version: str | None,
    to_version: str,
    metrics: dict[str, Any],
    gate_result: dict[str, Any],
    reason: str,
) -> None:
    """写别名；失败时追加 ``alias_write_failed`` 并以退出码 2 结束（旧值仍有效）。"""

    try:
        write_aliases(root, aliases)
    except OSError as exc:
        audit.append(
            root,
            actor=actor,
            action="alias_write_failed",
            from_version=from_version,
            to_version=to_version,
            metrics=metrics,
            gate_result=gate_result,
            reason=f"写 aliases.json 失败：{exc}" + (f"；原 reason：{reason}" if reason else ""),
        )
        raise RegistryError(f"写入 aliases.json 失败，别名仍是旧值：{exc}") from exc


def _choose_version(root: Path, model_name: str, explicit: str | None) -> str:
    """自动取全库下一个 vN；显式版本必须大于当前最大值且未被占用。"""

    current = _max_version(root)
    if explicit is None:
        return f"v{current + 1}"
    matched = _VERSION_PATTERN.match(explicit)
    if not matched:
        raise VersionConflict(f"--version 必须是 vN，实际 {explicit!r}")
    number = int(matched.group(1))
    if number <= current:
        raise VersionConflict(f"版本 {explicit} 必须大于当前最大版本 v{current}")
    if (root / model_name / explicit).exists():
        raise VersionConflict(f"版本 {model_name}/{explicit} 已存在")
    return explicit


def _max_version(root: Path) -> int:
    best = 0
    if not root.exists():
        return best
    for name_dir in root.iterdir():
        if not name_dir.is_dir():
            continue
        for version_dir in name_dir.iterdir():
            matched = _VERSION_PATTERN.match(version_dir.name)
            if version_dir.is_dir() and matched:
                best = max(best, int(matched.group(1)))
    return best


def _load_version_bundle(source: Path, contract: FeaturesContract, *, what: str) -> Bundle:
    """用 bundle 加载器核对包完整性与特征清单；失败统一转成退出码 2。"""

    try:
        return load_bundle(
            source,
            expected_features=contract.model_names,
            check_dependencies=False,
        )
    except BundleError as exc:
        raise BundleIncomplete(f"{what} 不可用：{exc}") from exc


def _normalize_metric(value: object) -> object:
    """NaN 与 report 里的 null 视为同一值。"""

    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _metric_matches(packed: object, reported: object, precision: int) -> bool:
    """按报告精度比较指标：eval.json 的浮点已四舍五入，包内是原始浮点。"""

    packed = _normalize_metric(packed)
    reported = _normalize_metric(reported)
    if packed is None or reported is None:
        return packed is None and reported is None
    if isinstance(packed, (int, float)) and isinstance(reported, (int, float)):
        return round(float(packed), precision) == round(float(reported), precision)
    return packed == reported


def _assert_snapshot_matches(
    snapshot: Mapping[str, Any], metadata: BundleMetadata, precision: int
) -> None:
    """包内指标与 reports/eval.json 的同一模型在报告精度下逐键一致。"""

    models = snapshot.get("models")
    if not isinstance(models, Mapping):
        raise ReportMismatch("reports/eval.json 缺少 models 段")
    entry = models.get(metadata.model_name)
    if not isinstance(entry, Mapping):
        raise ReportMismatch(
            f"reports/eval.json 里没有模型 {metadata.model_name!r} 的条目；"
            "请确认包与报告来自同一次 boss train"
        )
    reported = entry.get("test_metrics")
    if not isinstance(reported, Mapping):
        raise ReportMismatch(f"reports/eval.json 的 {metadata.model_name!r} 缺少 test_metrics")
    packed = metadata.metrics.test_metrics
    keys = sorted(set(packed) | {str(key) for key in reported})
    mismatches = {
        key: {"bundle": packed.get(key), "report": reported.get(key)}
        for key in keys
        if not _metric_matches(packed.get(key), reported.get(key), precision)
    }
    if mismatches:
        raise ReportMismatch(
            f"模型包与 reports/eval.json 的 test_metrics 不一致"
            f"（按 {precision} 位小数比较，可能不是同一次训练）：{mismatches}"
        )


def _read_version_snapshot(version_dir: Path, ref: VersionRef) -> dict[str, Any]:
    return _read_json_object(
        version_dir / EVAL_FILENAME,
        f"版本 {ref.alias} 的 eval.json 快照",
        ReportMismatch,
    )


def _register_metrics(
    snapshot: Mapping[str, Any], cfg: AppConfig, model_name: str
) -> dict[str, Any]:
    """登记审计里的 metrics：候选与基线取自同一份快照；没有 champion。"""

    primary = cfg.metrics.primary
    candidate = _metric_or_none(snapshot, model_name, primary)
    baseline_model = snapshot.get("baseline_model")
    baseline = (
        _metric_or_none(snapshot, baseline_model, primary)
        if isinstance(baseline_model, str) and baseline_model
        else None
    )
    return {
        "primary": primary,
        "candidate": candidate,
        "baseline": baseline,
        "champion": None,
        "worst_slice_gap": None,
    }


def _metric_or_none(snapshot: Mapping[str, Any], model_name: str, primary: str) -> float | None:
    models = snapshot.get("models")
    if not isinstance(models, Mapping):
        return None
    entry = models.get(model_name)
    if not isinstance(entry, Mapping):
        return None
    metrics = entry.get("test_metrics")
    if not isinstance(metrics, Mapping):
        return None
    value = metrics.get(primary)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _copy_bundle(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for filename in _REQUIRED_BUNDLE_FILES:
        _copy_atomic(source / filename, target / filename)
    background = source / BACKGROUND_FILENAME
    if background.is_file():
        _copy_atomic(background, target / BACKGROUND_FILENAME)


def _copy_atomic(source: Path, target: Path) -> None:
    _write_atomic(target, source.read_bytes())


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _write_atomic(path, text.encode("utf-8"))


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _read_json_object(path: Path, what: str, error: type[RegistryError]) -> dict[str, Any]:
    if not path.is_file():
        raise error(f"{what} 不存在：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error(f"{what} 读不出合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise error(f"{what} 顶层必须是对象")
    return payload
