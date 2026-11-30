"""D：注册表审计日志（registry.md「审计（write-ahead）」）。

一行一个 JSON 对象，字段顺序固定；先落审计并 fsync，再改 ``aliases.json``。
历史只追加，不重写、不补写。
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AUDIT_FILENAME = "audit.jsonl"


def utc_now() -> str:
    """UTC ISO8601 秒级时间戳，例：``2026-11-30T01:23:45Z``。"""

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(
    root: Path,
    *,
    actor: str,
    action: str,
    from_version: str | None,
    to_version: str | None,
    metrics: dict[str, Any],
    gate_result: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """追加一条审计并 fsync；返回写入的记录，便于 CLI 打印。"""

    root.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "ts": utc_now(),
        "actor": actor,
        "action": action,
        "from_version": from_version,
        "to_version": to_version,
        "metrics": metrics,
        "gate_result": gate_result,
        "reason": reason,
    }
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with (root / AUDIT_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return record


def read(root: Path) -> list[dict[str, Any]]:
    """读回全部审计行；坏行直接报错，不静默跳过。"""

    path = root / AUDIT_FILENAME
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} 第 {line_no} 行不是合法 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{path} 第 {line_no} 行不是对象")
        records.append(payload)
    return records
