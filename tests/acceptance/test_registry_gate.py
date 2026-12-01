"""注册表验收（registry.md「完成标准与验收命令」）。

覆盖：登记、晋升通过、基线/现任/切片三种拒绝、回退、写别名失败仍留痕、版本唯一。
全部使用 tmp_path + 合成小包，不读真实 models/。
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from boss.config import AppConfig
from boss.features.contract import FeaturesContract
from boss.registry import GateRejected, add_bundle, load_aliases, promote, registry_root, rollback
from boss.registry.audit import read as read_audit
from boss.registry.errors import RegistryError, ReportMismatch, VersionConflict

BundleFactory = Callable[[str, dict[str, float]], Path]
EvalWriter = Callable[..., Path]


def _entry(mae: float, slices: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "test_metrics": {"mae": mae},
        "val_metrics": {"mae": mae},
        "slices": slices or {},
    }


def _check(record: dict[str, Any], name: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = record["gate_result"]["checks"]
    for check in checks:
        if check["name"] == name:
            return check
    raise AssertionError(f"审计里没有门禁 {name}：{record}")


def test_register_creates_version_and_challenger(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    bundle = bundle_factory("histgb", {"mae": 4000})

    result = add_bundle(cfg, contract, bundle, actor="test")

    assert result.ref.alias == "histgb/v1"
    version_dir = registry_root(cfg) / "histgb" / "v1"
    for name in ("model.joblib", "metadata.json", "eval.json"):
        assert (version_dir / name).is_file()
    assert load_aliases(registry_root(cfg)) == {
        "champion": None,
        "challenger": "histgb/v1",
    }
    records = read_audit(registry_root(cfg))
    assert [record["action"] for record in records] == ["register"]
    assert records[0]["to_version"] == "histgb/v1"
    assert records[0]["from_version"] is None


def test_register_accepts_report_rounding_difference(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    """eval.json 浮点按报告精度落盘，包内保留原始浮点；两者应视为同一次训练。"""

    raw = 4414.029758879622
    write_eval({"histgb": _entry(round(raw, 6)), "dummy": _entry(6000)})

    result = add_bundle(cfg, contract, bundle_factory("histgb", {"mae": raw}), actor="test")

    assert result.ref.alias == "histgb/v1"


def test_promote_passes_all_gates(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")

    promoted = promote(cfg, contract, "v1", actor="test")

    assert promoted.ref.alias == "histgb/v1"
    assert load_aliases(registry_root(cfg)) == {
        "champion": "histgb/v1",
        "challenger": None,
    }
    actions = [record["action"] for record in read_audit(registry_root(cfg))]
    assert actions == ["register", "promote"]


def test_promote_rejects_model_worse_than_baseline(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"dummy": _entry(6000), "weak": _entry(7000)})
    add_bundle(cfg, contract, bundle_factory("weak", {"mae": 7000}), actor="test")
    aliases_path = registry_root(cfg) / "aliases.json"
    before = aliases_path.read_bytes()

    with pytest.raises(GateRejected) as caught:
        promote(cfg, contract, "v1", actor="test")

    assert caught.value.exit_code == 1
    assert aliases_path.read_bytes() == before
    last = read_audit(registry_root(cfg))[-1]
    assert last["action"] == "promote_rejected"
    assert _check(last, "baseline")["passed"] is False


def test_promote_rejects_worse_than_champion(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "mid": _entry(5000), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")
    promote(cfg, contract, "v1", actor="test")
    add_bundle(cfg, contract, bundle_factory("mid", {"mae": 5000}), actor="test")

    with pytest.raises(GateRejected):
        promote(cfg, contract, "v2", actor="test")

    assert load_aliases(registry_root(cfg))["champion"] == "histgb/v1"
    last = read_audit(registry_root(cfg))[-1]
    assert last["action"] == "promote_rejected"
    champion_check = _check(last, "champion")
    assert champion_check["passed"] is False
    assert "tolerance" in champion_check["detail"]


def test_promote_allows_small_champion_regression_within_tolerance(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    """ADR 0007：候选最多可比现任差 gate.tolerance（元/月）。"""

    write_eval({"histgb": _entry(4000), "close": _entry(4070), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")
    promote(cfg, contract, "v1", actor="test")
    add_bundle(cfg, contract, bundle_factory("close", {"mae": 4070}), actor="test")

    promoted = promote(cfg, contract, "v2", actor="test")

    assert promoted.ref.alias == "close/v2"
    assert load_aliases(registry_root(cfg))["champion"] == "close/v2"
    last = read_audit(registry_root(cfg))[-1]
    champion_check = _check(last, "champion")
    assert champion_check["passed"] is True
    assert "tolerance 90.0000" in champion_check["detail"]


def test_promote_rejects_slice_gap(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    overall = 4000.0
    spiky_mae = overall * (1 + cfg.gate.slice_gap_max + 0.10)
    spiky = {"city_tier": {"groups": {"一线": {"mae": spiky_mae}}}}
    write_eval({"histgb": _entry(overall, spiky), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": overall}), actor="test")

    with pytest.raises(GateRejected):
        promote(cfg, contract, "v1", actor="test")

    last = read_audit(registry_root(cfg))[-1]
    slice_check = _check(last, "slice_gap")
    assert slice_check["passed"] is False
    assert "city_tier/一线" in slice_check["detail"]
    assert " > " in slice_check["detail"]


def test_rollback_points_champion_back(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")
    promote(cfg, contract, "v1", actor="test")
    add_bundle(cfg, contract, bundle_factory("dummy", {"mae": 6000}), actor="test")

    rolled = rollback(cfg, contract, "v2", actor="test")

    assert rolled.ref.alias == "dummy/v2"
    assert load_aliases(registry_root(cfg)) == {
        "champion": "dummy/v2",
        "challenger": "dummy/v2",
    }
    last = read_audit(registry_root(cfg))[-1]
    assert last["action"] == "rollback"
    assert last["from_version"] == "histgb/v1"
    assert last["to_version"] == "dummy/v2"


def test_alias_write_failure_keeps_old_alias_and_audits(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")
    aliases_path = registry_root(cfg) / "aliases.json"
    before = aliases_path.read_bytes()

    real_replace = os.replace

    def failing_replace(source: Any, target: Any) -> None:
        if Path(target).name == "aliases.json":
            raise OSError("模拟磁盘写失败")
        real_replace(source, target)

    monkeypatch.setattr("boss.registry.store.os.replace", failing_replace)

    with pytest.raises(RegistryError) as caught:
        promote(cfg, contract, "v1", actor="test")

    assert caught.value.exit_code == 2
    assert aliases_path.read_bytes() == before
    actions = [record["action"] for record in read_audit(registry_root(cfg))]
    assert actions == ["register", "promote", "alias_write_failed"]


def test_versions_are_global_and_not_reused(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    bundle = bundle_factory("histgb", {"mae": 4000})
    assert add_bundle(cfg, contract, bundle, actor="test").ref.version == "v1"
    assert add_bundle(cfg, contract, bundle, actor="test").ref.version == "v2"

    with pytest.raises(VersionConflict):
        add_bundle(cfg, contract, bundle, version="v1", actor="test")


def test_add_rejects_report_mismatch(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    bundle = bundle_factory("histgb", {"mae": 9999})

    with pytest.raises(ReportMismatch):
        add_bundle(cfg, contract, bundle, actor="test")

    assert not (registry_root(cfg) / "histgb" / "v1").exists()


def test_audit_records_are_json_lines(
    cfg: AppConfig,
    contract: FeaturesContract,
    bundle_factory: BundleFactory,
    write_eval: EvalWriter,
) -> None:
    write_eval({"histgb": _entry(4000), "dummy": _entry(6000)})
    add_bundle(cfg, contract, bundle_factory("histgb", {"mae": 4000}), actor="test")
    promote(cfg, contract, "v1", actor="test")

    lines = (registry_root(cfg) / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        record = json.loads(line)
        assert list(record) == [
            "ts",
            "actor",
            "action",
            "from_version",
            "to_version",
            "metrics",
            "gate_result",
            "reason",
        ]
