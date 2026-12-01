"""C：模型包元数据契约（bundle schema 1.0，任务 M7）。

一个模型包是一个目录，两个文件缺一不可：
- ``model.joblib``：已拟合的 sklearn Pipeline（预处理器 + 模型），训练与推理共用；
- ``metadata.json``：训练时的口径快照，D 的服务只读它，不解析训练产物。

设计约束：
- ``extra="forbid"``：字段名拼错、缺字段当场报错，不静默丢字段；
- 特征清单、决策规则、贡献单位、指纹、依赖版本都进包：既是 ``/health`` 的展示来源，
  也是启动核对的依据（见 ``docs/specs/serve.md`` 的「启动核对」六项）；
- 包里不放时间戳：同样的模型与元数据两次保存得到同一个 ``bundle_id``，
  任何人不依赖时钟就能判断「这个包是不是被改过」。
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from boss.features.names import readable_name

#: 包格式版本；主版本不同直接拒绝加载
BUNDLE_SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_MAJOR = 1

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"
#: SHAP 背景数据（训练集采样）：解释必须可复现，所以随包带走，不在推理时现采
BACKGROUND_FILENAME = "background.parquet"

#: 启动核对要用的依赖（serve.md）：python 比主次版本，其余也比主次版本，patch 不比对
REQUIRED_DEPENDENCIES: tuple[str, ...] = ("python", "scikit-learn", "pandas", "numpy", "shap")

#: 贡献单位：回归任务直接是月薪（元/月），与 base.yaml 的 label.unit 一致
CONTRIBUTION_UNIT = "cny_per_month"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class BundleError(RuntimeError):
    """模型包缺失、被改坏，或与当前特征清单/依赖不符。

    信息里必须写清是哪一处不符：文件名、字段名、列名、包内版本与当前版本，
    让 D 的服务启动失败时能直接打印差异表，而不是一句「加载失败」。
    """


class DecisionInfo(BaseModel):
    """决策规则：回归任务直接输出点预测，不设阈值、不输出概率。"""

    model_config = ConfigDict(extra="forbid")

    rule: str
    unit: str = CONTRIBUTION_UNIT


class MetricsSnapshot(BaseModel):
    """训练时的评估快照；允许 B 追加字段（如 ``kind``），但三项必须在。"""

    model_config = ConfigDict(extra="allow")

    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    slices: dict[str, Any]


class BackgroundInfo(BaseModel):
    """包内 SHAP 背景数据的说明；背景本身在 ``background.parquet``，不塞进 JSON。"""

    model_config = ConfigDict(extra="forbid")

    filename: str = BACKGROUND_FILENAME
    rows: int
    columns: list[str]
    source: str = "train"


class BundleMetadata(BaseModel):
    """``metadata.json`` 的完整契约；字段含义见 docs/specs/bundle.md 第 3 节。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = BUNDLE_SCHEMA_VERSION
    bundle_id: str = ""
    # 构建版本；train 写 <模型名>-<配置指纹前8位>-<数据指纹前8位>，注册表另有 vN
    version: str = "unversioned"
    model_name: str
    model_kind: str | None = None
    features: list[str]
    feature_readable: dict[str, str]
    decision: DecisionInfo
    contribution_unit: str
    primary_metric: str
    metrics: MetricsSnapshot
    config_fingerprint: str
    data_fingerprint: str = ""
    dependencies: dict[str, str]
    background: BackgroundInfo | None = None

    @model_validator(mode="after")
    def _check_invariants(self) -> BundleMetadata:
        """包内自洽性：特征清单、可读名、指纹格式、依赖齐全。"""

        if not self.model_name.strip():
            raise ValueError("model_name 不能为空")
        if not self.features:
            raise ValueError("features 不能为空：模型列清单是启动核对的唯一依据")
        duplicates = sorted({name for name in self.features if self.features.count(name) > 1})
        if duplicates:
            raise ValueError(f"features 有重复列：{duplicates}")
        unknown = [name for name in self.features if name not in self.feature_readable]
        if unknown:
            raise ValueError(f"feature_readable 缺少这些可读名：{unknown}")
        # 多余的 feature_readable 键容忍：删一列 features 时要能看到「缺少列」的差异表，
        # 而不是先被可读名集合卡住（见 docs/specs/bundle.md 第 5 节核对顺序）。
        if self.bundle_id and not _SHA256_PATTERN.match(self.bundle_id):
            raise ValueError("bundle_id 必须是 64 位小写十六进制")
        if not _SHA256_PATTERN.match(self.config_fingerprint):
            raise ValueError(
                "config_fingerprint 必须是 64 位小写十六进制（用 config_fingerprint() 生成）"
            )
        if self.data_fingerprint and not all(
            _SHA256_PATTERN.match(part) for part in self.data_fingerprint.split("|")
        ):
            raise ValueError("data_fingerprint 必须是 sha256 用 '|' 连接，或空串")
        missing = [name for name in REQUIRED_DEPENDENCIES if not self.dependencies.get(name)]
        if missing:
            raise ValueError(f"dependencies 缺少这些版本字符串：{missing}")
        if self.background is not None:
            if self.background.rows <= 0:
                raise ValueError("background.rows 必须为正数")
            if list(self.background.columns) != list(self.features):
                raise ValueError(
                    "background.columns 必须与 features 逐列一致："
                    f"background {list(self.background.columns)} / features {list(self.features)}"
                )
        return self


def collect_dependencies() -> dict[str, str]:
    """采集当前环境的版本，写进模型包供启动核对（主次版本比对，patch 不比对）。"""

    import numpy as np
    import pandas as pd
    import shap
    import sklearn

    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "shap": shap.__version__,
    }


def build_metadata(
    raw: Mapping[str, Any] | BundleMetadata, *, version: str = "unversioned"
) -> BundleMetadata:
    """把 ``train`` 传进来的字典补成完整契约；缺字段、拼错键、类型错都抛 BundleError。

    B 只需要给 8 个键（model_name / features / decision / contribution_unit /
    primary_metric / metrics / config_fingerprint / data_fingerprint），
    其余由这里补齐，B 的调用点不随包格式变化而改。
    """

    if isinstance(raw, BundleMetadata):
        return raw

    data: dict[str, Any] = dict(raw)
    data.setdefault("schema_version", BUNDLE_SCHEMA_VERSION)
    data.setdefault("version", version)
    data.setdefault("bundle_id", "")
    data.setdefault("dependencies", collect_dependencies())

    features = [str(name) for name in data.get("features", [])]
    data["features"] = features
    if "feature_readable" not in data:
        try:
            data["feature_readable"] = {name: readable_name(name) for name in features}
        except KeyError as exc:
            raise BundleError(
                f"特征清单里有未登记可读名的列：{exc}；请同步 features/names.py"
            ) from exc

    metrics = data.get("metrics")
    if isinstance(metrics, Mapping) and not data.get("model_kind"):
        kind = metrics.get("kind")
        if isinstance(kind, str) and kind:
            data["model_kind"] = kind

    try:
        return BundleMetadata.model_validate(data)
    except ValidationError as exc:
        raise BundleError(f"模型包元数据不合法（缺字段、拼错键或类型不对）：\n{exc}") from exc


def canonical_payload(meta: BundleMetadata) -> str:
    """参与指纹计算的那份元数据：去掉 bundle_id 自身，键排序、无空白。"""

    data = meta.model_dump(mode="json")
    data["bundle_id"] = ""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_bundle_id(
    model_bytes: bytes, meta: BundleMetadata, background_bytes: bytes = b""
) -> str:
    """模型字节 + 背景数据 + 元数据的 sha256；加载时重算，不符即视为包被改写。"""

    digest = hashlib.sha256()
    digest.update(canonical_payload(meta).encode("utf-8"))
    digest.update(b"\0")
    digest.update(background_bytes)
    digest.update(b"\0")
    digest.update(model_bytes)
    return digest.hexdigest()
