"""A：数据集 manifest（任务 M4 / A7）。

记录各切分行数、标签分布、列清单、内容指纹、配置指纹、原始文件 sha256 与清洗日志。
不写时间戳：同一份输入 + 同一份配置，manifest 必须逐字节一致（M3 可复现要求）。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from boss.data.clean import CleanReport


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(paths: Sequence[str | Path]) -> str:
    """按给定顺序把配置文件内容串起来哈希；含量与文件名，避免只改路径也撞指纹。"""
    digest = hashlib.sha256()
    for path in paths:
        p = Path(path)
        digest.update(p.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(p.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def profile_split(frame: pd.DataFrame, *, label_col: str, content_sha256: str) -> dict[str, Any]:
    target = frame[label_col].astype("float64")
    return {
        "rows": len(frame),
        "target_mean": round(float(target.mean()), 6),
        "target_median": round(float(target.median()), 6),
        "target_std": round(float(target.std(ddof=0)), 6),
        "target_min": round(float(target.min()), 6),
        "target_max": round(float(target.max()), 6),
        "columns": [str(c) for c in frame.columns],
        "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
        "content_sha256": content_sha256,
    }


def build_manifest(
    *,
    dataset: str,
    raw: Mapping[str, Any],
    provenance: Mapping[str, Any],
    splits: Mapping[str, pd.DataFrame],
    split_hashes: Mapping[str, str],
    label: Mapping[str, Any],
    entity_keys: Sequence[str],
    model_features: Sequence[str],
    input_fields: Sequence[str],
    config_fp: str,
    features_fp: str,
    cleaning: CleanReport,
) -> dict[str, Any]:
    label_col = str(label["name"])
    return {
        "dataset": dataset,
        "raw": dict(raw),
        "provenance": dict(provenance),
        "label": dict(label),
        "entity_keys": list(entity_keys),
        "input_fields": list(input_fields),
        "model_features": list(model_features),
        "config_fingerprint": config_fp,
        "features_fingerprint": features_fp,
        "splits": {
            name: profile_split(frame, label_col=label_col, content_sha256=split_hashes[name])
            for name, frame in splits.items()
        },
        "cleaning": cleaning.to_dict(),
    }


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
    target.write_text(text + "\n", encoding="utf-8")
