"""推理入口（契约见 ``docs/specs/predict.md``）。

- 输入是原始字段（``features.yaml`` 的 ``input_fields``），特征工程复用 ``build_features``；
- 缺列、类型错、取值越界、禁用列、空批量一律抛 ``PredictError``（带 ``code`` 与 ``field``），
  不静默填默认值；
- 一次调用返回 ``prediction + decision + explanation``，背景数据来自模型包
  （``background.parquet``），推理时不现采、不碰训练集。

本模块只 import ``bundle`` / ``features`` / ``explain``，
不碰 ``data`` / ``models`` / ``evaluation``。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from boss.bundle import Bundle, BundleError
from boss.explain import explain_one
from boss.features.build import build_features
from boss.features.contract import (
    FeaturesContract,
    InputFieldSpec,
    load_features_contract,
    unknown_tokens,
)

#: 批量条数上限由服务读 base.yaml 的 service.max_batch_size 控制，这里不管
PREDICTION_ERROR_CODES: tuple[str, ...] = (
    "invalid_input",
    "missing_field",
    "unknown_field",
    "banned_feature",
    "type_error",
    "out_of_range",
    "empty_batch",
    "explain_unavailable",
)


class PredictError(RuntimeError):
    """输入不合规或无法解释；``code`` 与 ``field`` 供服务映射 HTTP 状态码与字段高亮。"""

    def __init__(self, code: str, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.message = message


def predict_one(
    bundle: Bundle,
    record: Mapping[str, Any],
    *,
    explain: bool = True,
    background: Any = None,
    contract: FeaturesContract | None = None,
) -> dict[str, Any]:
    """预测单条并（默认）给出解释；输入不合规抛 ``PredictError``。"""

    spec = contract or load_features_contract()
    rows = [_validate_record(record, spec)]
    return _predict_rows(bundle, spec, rows, explain=explain, background=background)[0]


def predict_many(
    bundle: Bundle,
    records: Sequence[Mapping[str, Any]],
    *,
    explain: bool = False,
    background: Any = None,
    contract: FeaturesContract | None = None,
) -> list[dict[str, Any]]:
    """批量预测；``explain=False`` 时不做 SHAP（批量逐条解释会拖慢接口）。"""

    spec = contract or load_features_contract()
    items = list(records)
    if not items:
        raise PredictError("empty_batch", "predict_many 至少需要 1 条输入", None)
    rows = [_validate_record(record, spec) for record in items]
    return _predict_rows(bundle, spec, rows, explain=explain, background=background)


def _predict_rows(
    bundle: Bundle,
    spec: FeaturesContract,
    rows: list[dict[str, str]],
    *,
    explain: bool,
    background: Any,
) -> list[dict[str, Any]]:
    features = _to_features(rows, spec, bundle)
    predictions = [float(value) for value in bundle.model.predict(features)]
    decision = bundle.metadata.decision.model_dump(mode="json")

    results: list[dict[str, Any]] = []
    for index, prediction in enumerate(predictions):
        item: dict[str, Any] = {
            "prediction": prediction,
            "decision": decision,
            "explanation": None,
        }
        if explain:
            item["explanation"] = _explain_row(bundle, features.iloc[[index]], background)
        results.append(item)
    return results


def _to_features(
    rows: list[dict[str, str]], spec: FeaturesContract, bundle: Bundle
) -> pd.DataFrame:
    """原始字段 → 模型输入；列必须与模型包里的特征清单逐列一致（口径漂移即报错）。"""

    frame = pd.DataFrame(rows, columns=spec.input_names)
    features = build_features(frame).reset_index(drop=True)
    packed = list(bundle.metadata.features)
    if list(features.columns) != packed:
        raise BundleError(
            "推理侧特征列与模型包不一致："
            f"build_features 输出 {list(features.columns)} / 包内 {packed}"
        )
    return features


def _validate_record(record: Mapping[str, Any], spec: FeaturesContract) -> dict[str, str]:
    """校验一条输入并归一成字符串；所有错误都指明字段名，不静默修补。"""

    if not isinstance(record, Mapping):
        raise PredictError(
            "invalid_input", f"每条输入必须是字段→值的映射，收到 {type(record).__name__}", None
        )

    missing = [
        field.name for field in spec.input_fields if field.required and field.name not in record
    ]
    if missing:
        raise PredictError(
            "missing_field",
            f"缺少必需字段 {missing}；需要这些字段：{spec.input_names}",
            missing[0],
        )

    unknown = [str(key) for key in record if str(key) not in spec.input_names]
    banned = spec.banned_reasons
    banned_hit = [key for key in unknown if key in banned]
    if banned_hit:
        reasons = "；".join(f"{key}（{banned[key]}）" for key in banned_hit)
        raise PredictError("banned_feature", f"输入包含禁用字段：{reasons}", banned_hit[0])
    if unknown:
        raise PredictError(
            "unknown_field",
            f"输入包含未知字段 {unknown}；允许的字段：{spec.input_names}",
            unknown[0],
        )

    normalized = {
        field.name: _coerce_text(field, record[field.name]) for field in spec.input_fields
    }
    for field in spec.input_fields:
        bad = unknown_tokens(field, normalized[field.name])
        if bad:
            raise PredictError(
                "out_of_range",
                f"字段「{field.name}」包含未收录的技能标签 {bad[:3]}；"
                f"仅接受 features.yaml 词表内的 {len(field.allowed_tokens or [])} 个真实标签",
                field.name,
            )
    return normalized


def _coerce_text(field: InputFieldSpec, raw: Any) -> str:
    """按 features.yaml 的声明校验一个值：空值、类型、取值域分别报不同的错。"""

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if field.allowed:
            raise PredictError(
                "out_of_range",
                f"字段「{field.name}」不能为空；允许的取值：{field.allowed}",
                field.name,
            )
        return ""

    if not isinstance(raw, str):
        raise PredictError(
            "type_error",
            f"字段「{field.name}」需要字符串，收到 {type(raw).__name__}：{raw!r}",
            field.name,
        )

    value = raw.strip()
    if field.allowed and value not in field.allowed:
        raise PredictError(
            "out_of_range",
            f"字段「{field.name}」取值 {value!r} 不在允许范围：{field.allowed}",
            field.name,
        )
    return value


def _explain_row(bundle: Bundle, row: pd.DataFrame, background: Any) -> dict[str, Any]:
    """单行 SHAP 归因；背景数据缺失时明确报错，而不是给一个没有基准值的「解释」。"""

    frame = bundle.background if background is None else background
    if frame is None:
        raise PredictError(
            "explain_unavailable",
            "该模型包没有背景数据（background.parquet），无法给出解释；"
            "请用带背景的包重新训练，或传 explain=False",
            None,
        )

    result = explain_one(
        bundle.model,
        row,
        background=frame,
        unit=bundle.metadata.contribution_unit,
    )
    contributions = result["contributions"]
    if not isinstance(contributions, dict):
        raise PredictError(
            "explain_unavailable",
            f"解释返回了 {result['n_rows']} 条结果，期望单条；请逐行调用 predict_one",
            None,
        )

    ordered = [
        {
            "feature": name,
            "readable": bundle.metadata.feature_readable.get(name, name),
            "value": float(contributions[name]),
        }
        for name in bundle.metadata.features
    ]
    return {
        "expected_value": float(result["expected_value"]),
        "unit": bundle.metadata.contribution_unit,
        "contributions": ordered,
    }
