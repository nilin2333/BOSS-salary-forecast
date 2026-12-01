"""C：模型包加载与核对（任务 M7 + C4 的前置）。

``load_bundle`` 是 B / D 拿模型的唯一入口：先核对，再反序列化。
核对顺序写在 docs/specs/bundle.md 第 5 节，改动前先改那张卡：

1. 文件齐不齐（模型 + metadata.json，缺哪个说哪个）；
2. 元数据能不能解析、字段齐不齐、格式版本支持不支持；
3. 特征清单与当前口径是否逐列一致（D 的「删一列启动失败」验收靠这条）；
4. 依赖主次版本是否与当前环境一致；
5. 内容指纹是否与刚算出来的一致（包有没有被改过）；
6. 反序列化后是否真的能 predict。

只读元数据，不碰训练路径：本模块不 import data / models / evaluation（lint-imports 守）。
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from pydantic import ValidationError

from boss.bundle.metadata import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    REQUIRED_DEPENDENCIES,
    SUPPORTED_SCHEMA_MAJOR,
    BundleError,
    BundleMetadata,
    collect_dependencies,
    compute_bundle_id,
)
from boss.features.build import MODEL_COLUMNS


@dataclass(frozen=True)
class Bundle:
    """加载完成的模型包：模型对象 + 训练快照 + 目录（+ 可选背景数据）。"""

    model: Any
    metadata: BundleMetadata
    path: Path
    background: Any = None

    @property
    def name(self) -> str:
        return self.metadata.model_name

    @property
    def version(self) -> str:
        return self.metadata.version


def load_bundle(
    path: str | Path,
    *,
    expected_features: Sequence[str] | None = None,
    check_dependencies: bool = True,
) -> Bundle:
    """加载并核对模型包；任何一项不符都抛 BundleError 并指出是哪里。"""

    root = Path(path)
    if not root.exists():
        raise BundleError(f"模型包目录不存在：{root}")
    if not root.is_dir():
        raise BundleError(
            f"模型包路径必须是目录（里面放 {MODEL_FILENAME} + {METADATA_FILENAME}）：{root}"
        )

    missing = [name for name in (MODEL_FILENAME, METADATA_FILENAME) if not (root / name).is_file()]
    if missing:
        raise BundleError(
            f"模型包 {root} 缺少文件 {missing}；"
            f"模型包必须是「模型 + {METADATA_FILENAME}」，只有一个 pkl 的目录不是模型包"
        )

    meta = _read_metadata(root)
    _assert_schema_version(meta, root)
    assert_features(meta, MODEL_COLUMNS if expected_features is None else expected_features)
    if check_dependencies:
        assert_dependencies(meta)

    model_path = root / MODEL_FILENAME
    background, background_bytes = _read_background(root, meta)
    model_bytes = model_path.read_bytes()
    actual_id = compute_bundle_id(model_bytes, meta, background_bytes)
    if not meta.bundle_id:
        raise BundleError(
            f"{root / METADATA_FILENAME} 缺少 bundle_id；请用 boss.bundle.save_bundle 重新打包"
        )
    if actual_id != meta.bundle_id:
        raise BundleError(
            f"模型包内容指纹不符：{model_path.name} 或 {METADATA_FILENAME} 被改写过"
            f"（包内 {meta.bundle_id[:16]}…，实际 {actual_id[:16]}…）"
        )

    model = joblib.load(io.BytesIO(model_bytes))
    if not hasattr(model, "predict"):
        raise BundleError(f"模型包里的对象没有 predict：{type(model).__name__}")
    return Bundle(model=model, metadata=meta, path=root, background=background)


def _read_background(root: Path, meta: BundleMetadata) -> tuple[Any, bytes]:
    """读包内背景数据（解释用）；声明了但文件缺失、列或行数不符都拒绝。"""

    if meta.background is None:
        return None, b""

    import pandas as pd  # 只在需要解释的包上拉起 pandas

    path = root / meta.background.filename
    if not path.is_file():
        raise BundleError(
            f"{METADATA_FILENAME} 声明了背景数据但文件不存在：{path.name}"
            f"（rows={meta.background.rows}）；请用 save_bundle(..., background=...) 重新打包"
        )
    payload = path.read_bytes()
    try:
        frame = pd.read_parquet(io.BytesIO(payload))
    except (ValueError, OSError, TypeError, ImportError, MemoryError) as exc:
        raise BundleError(f"背景数据 {path.name} 不是合法 parquet：{exc}") from exc
    if list(frame.columns) != list(meta.features):
        raise BundleError(
            f"背景数据的列与 metadata.features 不一致："
            f"背景 {list(frame.columns)} / features {list(meta.features)}"
        )
    if len(frame) != meta.background.rows:
        raise BundleError(
            f"背景数据行数与 metadata 不符：文件 {len(frame)} 行 / 声明 {meta.background.rows} 行"
        )
    return frame, payload


def _read_metadata(root: Path) -> BundleMetadata:
    """读并校验 metadata.json；JSON 坏了或字段不对都指出文件与字段。"""

    metadata_path = root / METADATA_FILENAME
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{metadata_path} 读不出合法 JSON：{exc}") from exc
    if not isinstance(raw, dict):
        raise BundleError(f"{metadata_path} 顶层必须是对象")
    try:
        return BundleMetadata.model_validate(raw)
    except ValidationError as exc:
        raise BundleError(
            f"{metadata_path} 字段不合法（缺字段、拼错键或类型不对）：\n{exc}"
        ) from exc


def _assert_schema_version(meta: BundleMetadata, root: Path) -> None:
    major = meta.schema_version.split(".", 1)[0]
    if major != str(SUPPORTED_SCHEMA_MAJOR):
        raise BundleError(
            f"模型包格式版本 {meta.schema_version!r} 不受支持"
            f"（本程序支持 {SUPPORTED_SCHEMA_MAJOR}.x）：{root}"
        )


def assert_features(meta: BundleMetadata, expected: Sequence[str]) -> None:
    """逐列比对特征清单；不一致时列出缺的列、多的列，或顺序差异。"""

    packed = list(meta.features)
    wanted = list(expected)
    if packed == wanted:
        return
    missing = [name for name in wanted if name not in packed]
    extra = [name for name in packed if name not in wanted]
    details: list[str] = []
    if missing:
        details.append(f"包内缺少列 {missing}")
    if extra:
        details.append(f"包内多出列 {extra}")
    if not missing and not extra:
        details.append(f"列顺序不同：包内 {packed}，当前 {wanted}")
    raise BundleError("模型包特征清单与当前 cfg 不一致：" + "；".join(details))


def assert_dependencies(meta: BundleMetadata, runtime: Mapping[str, str] | None = None) -> None:
    """逐个依赖比对主次版本；patch 不比对，差异表列出「包内 / 当前」。"""

    current = dict(runtime or collect_dependencies())
    mismatches: list[str] = []
    for name in REQUIRED_DEPENDENCIES:
        packed = meta.dependencies.get(name, "")
        live = current.get(name, "")
        if not packed or not live:
            mismatches.append(f"{name}: 包内 {packed or '缺失'} / 当前 {live or '缺失'}")
            continue
        if _major_minor(packed) != _major_minor(live):
            mismatches.append(f"{name}: 包内 {packed} / 当前 {live}")
    if mismatches:
        raise BundleError(
            "模型包依赖与当前环境不符（主次版本必须一致，patch 不比对）：\n  - "
            + "\n  - ".join(mismatches)
        )


def _major_minor(version: str) -> str:
    return ".".join(version.split(".")[:2])
