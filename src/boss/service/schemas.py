"""请求/响应契约（serve.md「接口规格」）。

请求模型在运行时由 ``features.yaml`` 的 ``input_fields`` 生成（``extra="forbid"``），
允许取值由同一个契约校验；``/schema`` 的控件也从它推导：服务与前端都不抄第二份字段表。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from boss.features.contract import FeaturesContract, InputFieldSpec, unknown_tokens

#: create_model 的动态字段在类型存根里只接受静态 TypeForm，这里按 Any 调用
_CREATE_MODEL: Any = create_model


class PayloadInvalid(ValueError):
    """一条输入不合法；``field`` 是 JSON 路径（批量时为 ``items[3].地区``）。"""

    def __init__(self, field: str | None, message: str) -> None:
        super().__init__(message)
        self.field = field
        self.message = message


def build_request_model(contract: FeaturesContract) -> type[BaseModel]:
    """按 input_fields 生成 pydantic 请求模型；键集合必须恰好等于字段表。"""

    fields: dict[str, Any] = {}
    for spec in contract.input_fields:
        fields[spec.name] = (str, ... if spec.required else "")
    return cast(
        type[BaseModel],
        _CREATE_MODEL(
            "PredictRequest",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        ),
    )


def validate_record(
    model: type[BaseModel],
    payload: Mapping[str, Any],
    contract: FeaturesContract,
    *,
    prefix: str = "",
) -> dict[str, str]:
    """校验一条输入并归一成字符串；失败抛 ``PayloadInvalid``（带 JSON 路径）。"""

    try:
        instance = model.model_validate(payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = [str(part) for part in first.get("loc", ())]
        field = ".".join(location) if location else None
        message = str(first.get("msg", "校验失败"))
        if field:
            message = f"字段「{field}」{message}"
        raise PayloadInvalid(_prefixed(prefix, field), message) from exc

    data = instance.model_dump(mode="json")
    record = {str(key): str(value) for key, value in data.items()}
    for spec in contract.input_fields:
        value = record.get(spec.name, "")
        if spec.allowed and value not in spec.allowed:
            raise PayloadInvalid(
                _prefixed(prefix, spec.name),
                f"字段「{spec.name}」取值 {value!r} 不在允许范围：{spec.allowed}",
            )
        bad = unknown_tokens(spec, value)
        if bad:
            raise PayloadInvalid(
                _prefixed(prefix, spec.name),
                f"字段「{spec.name}」包含未收录的技能标签 {bad[:3]}；"
                f"仅接受 features.yaml 词表内的 {len(spec.allowed_tokens or [])} 个真实标签",
            )
    return record


def schema_payload(
    contract: FeaturesContract,
    *,
    target_name: str,
    target_unit: str,
    model_version: str,
    batch_limit: int,
) -> dict[str, Any]:
    """``GET /schema`` 的响应体：字段、控件、允许值、批量上限全部运行时推导。"""

    return {
        "target": {"name": target_name, "unit": target_unit},
        "model_version": model_version,
        "batch_limit": batch_limit,
        "fields": [_field_payload(field) for field in contract.input_fields],
    }


def _field_payload(field: InputFieldSpec) -> dict[str, Any]:
    widget = "select" if field.dtype == "categorical" and field.allowed else "text"
    return {
        "name": field.name,
        "label": field.label or field.name,
        "dtype": field.dtype,
        "required": field.required,
        "widget": widget,
        "allowed": field.allowed,
        "help": field.note or "",
    }


def _prefixed(prefix: str, field: str | None) -> str | None:
    if field is None:
        return prefix.rstrip(".") or None
    return f"{prefix}{field}"
