"""C：模型包落盘（任务 M7 导出）。

``save_bundle`` 把「已拟合的 Pipeline + 训练口径快照」写成一个自校验的目录：
``model.joblib`` + ``metadata.json``，后者带内容指纹，加载端重算即可发现改写。

顺序：先写模型，最后写元数据（它是「包已完整」的标记）；中途失败留下的是残缺目录，
``load_bundle`` 必然拒绝，不会出现「看起来能用」的半成品。
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib

from boss.bundle.metadata import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    BundleError,
    BundleMetadata,
    build_metadata,
    compute_bundle_id,
)


def save_bundle(
    model: Any,
    metadata: Mapping[str, Any] | BundleMetadata,
    out_dir: str | Path,
    *,
    version: str = "unversioned",
) -> Path:
    """写出模型包目录并返回路径；模型不能 predict 时直接拒绝，不写半成品。"""

    if not hasattr(model, "predict"):
        raise BundleError(f"模型包必须能 predict：收到的对象是 {type(model).__name__}")

    target = Path(out_dir)
    meta = build_metadata(metadata, version=version)

    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    model_bytes = buffer.getvalue()
    meta = meta.model_copy(update={"bundle_id": compute_bundle_id(model_bytes, meta)})

    target.mkdir(parents=True, exist_ok=True)
    _write_atomic(target / MODEL_FILENAME, model_bytes)
    _write_atomic(target / METADATA_FILENAME, _render_metadata(meta))
    return target


def _render_metadata(meta: BundleMetadata) -> bytes:
    """UTF-8、键排序、缩进 2、结尾换行：同一份元数据写出的字节完全一致。"""

    text = json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True)
    return (text + "\n").encode("utf-8")


def _write_atomic(path: Path, payload: bytes) -> None:
    """先写同目录临时文件再替换，避免读者看到写了一半的文件。"""

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
