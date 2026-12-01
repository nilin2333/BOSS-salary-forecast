"""特征清单的只读契约（predict 与服务共用，不碰训练路径）。

``configs/features.yaml`` 的唯一真相仍是 ``data/schema.py``（prepare 校验用）。
但推理侧（``predict``、``/schema`` 与请求模型）不许 import ``data``（分层契约），
所以这里只读 A 声明的那几段：

- ``input_fields``：预测时点可得的原始字段（字段名、类型、是否必填、取值域）；
- ``banned_features``：禁用列与原因（输入里出现就拒绝）；
- ``model_features``：模型列名与顺序（与模型包 metadata 的特征清单比对）。

两处加载器必须给出同一份口径：``tests/unit/test_predict_validation.py`` 里有对照测试，
A 改 ``features.yaml`` 的结构时该测试会变红提醒同步。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from boss.config import DEFAULT_FEATURES_CONFIG, ConfigError, resolve_path

#: features.yaml 允许的字段类型
ALLOWED_DTYPES: frozenset[str] = frozenset({"string", "categorical", "int"})


class InputFieldSpec(BaseModel):
    """一个原始输入字段；``required`` 只表示「列必须存在」，不表示值不可为空。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: str
    required: bool = True
    allowed: list[str] | None = None
    allowed_tokens: list[str] | None = None
    label: str | None = None
    note: str | None = None


class BannedFeatureSpec(BaseModel):
    """不得进入模型输入的列；``reason`` 会原样出现在报错里。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    reason: str


class ModelFeatureSpec(BaseModel):
    """``build_features`` 的输出列（真正进模型的列）。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    source: str | None = None
    dtype: str | None = None
    label: str | None = None
    note: str | None = None


class FeaturesContract(BaseModel):
    """推理侧需要的最小特征契约；缺失的段按空列表处理。"""

    model_config = ConfigDict(extra="forbid")

    input_fields: list[InputFieldSpec]
    banned_features: list[BannedFeatureSpec] = []
    model_features: list[ModelFeatureSpec]

    @model_validator(mode="after")
    def _check(self) -> FeaturesContract:
        names = [field.name for field in self.input_fields]
        if len(set(names)) != len(names):
            raise ValueError(f"input_fields 有重复字段：{names}")
        if not self.model_features:
            raise ValueError("model_features 不能为空：模型列清单是推理侧的唯一依据")
        bad = [f"{field.name}:{field.dtype}" for field in self.input_fields]
        bad += [
            f"{feature.name}:{feature.dtype}" for feature in self.model_features if feature.dtype
        ]
        bad = [item for item in bad if item.split(":", 1)[1] not in ALLOWED_DTYPES]
        if bad:
            raise ValueError(f"features.yaml 的 dtype 非法：{bad}；允许 {sorted(ALLOWED_DTYPES)}")
        return self

    @property
    def input_names(self) -> list[str]:
        return [field.name for field in self.input_fields]

    @property
    def model_names(self) -> list[str]:
        return [feature.name for feature in self.model_features]

    @property
    def banned_reasons(self) -> dict[str, str]:
        return {feature.name: feature.reason for feature in self.banned_features}

    def field(self, name: str) -> InputFieldSpec:
        for spec in self.input_fields:
            if spec.name == name:
                return spec
        raise ConfigError(
            f"features.yaml 的 input_fields 里没有字段 {name!r}；实际有 {self.input_names}"
        )


_TOKEN_SPLIT = re.compile(r"[，,\s]+")


def split_tokens(value: str) -> list[str]:
    """按中文/英文逗号或空白切分技能标签，忽略空串。"""

    return [token for token in _TOKEN_SPLIT.split(value.strip()) if token]


def unknown_tokens(field: InputFieldSpec, value: str) -> list[str]:
    """返回不在 ``allowed_tokens`` 里的标签（大小写不敏感）；空值不算错。"""

    if not field.allowed_tokens:
        return []
    vocabulary = {token.lower() for token in field.allowed_tokens}
    return [token for token in split_tokens(value) if token.lower() not in vocabulary]


def load_features_contract(path: str | Path = DEFAULT_FEATURES_CONFIG) -> FeaturesContract:
    """读 features.yaml 并校验；拼错键 / 类型不对抛 ConfigError 并指出字段。"""

    resolved = resolve_path(str(path))
    if not resolved.exists():
        raise ConfigError(f"特征配置不存在：{resolved}")
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"features.yaml 顶层必须是映射：{resolved}")
    payload: dict[str, Any] = {
        "input_fields": raw.get("input_fields") or [],
        "banned_features": raw.get("banned_features") or [],
        "model_features": raw.get("model_features") or [],
    }
    try:
        return FeaturesContract.model_validate(payload)
    except ValidationError as exc:
        raise ConfigError(f"features.yaml 校验失败（拼错的键或错误的类型）：\n{exc}") from exc
