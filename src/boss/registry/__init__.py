"""D：模型注册表（任务 M10）。

对外：别名/版本存储、三态门禁、三条命令（add / promote / rollback）与统一错误契约。
同一份 aliases.json 也是服务启动时选择 champion 的唯一来源。
"""

from __future__ import annotations

from boss.registry.errors import (
    BundleIncomplete,
    GateInputError,
    GateRejected,
    RegistryCorrupt,
    RegistryError,
    ReportMismatch,
    VersionConflict,
)
from boss.registry.gate import GateCheck, GateResult, evaluate_gate
from boss.registry.store import (
    PromoteResult,
    RegisterResult,
    RollbackResult,
    VersionRef,
    add_bundle,
    ensure_registry,
    load_aliases,
    parse_ref,
    promote,
    registry_root,
    resolve_version,
    rollback,
    write_aliases,
)

__all__ = [
    "BundleIncomplete",
    "GateCheck",
    "GateInputError",
    "GateRejected",
    "GateResult",
    "PromoteResult",
    "RegisterResult",
    "RegistryCorrupt",
    "RegistryError",
    "ReportMismatch",
    "RollbackResult",
    "VersionConflict",
    "VersionRef",
    "add_bundle",
    "ensure_registry",
    "evaluate_gate",
    "load_aliases",
    "parse_ref",
    "promote",
    "registry_root",
    "resolve_version",
    "rollback",
    "write_aliases",
]
