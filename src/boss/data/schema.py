"""A：数据集契约与防泄漏断言（任务 M4 + 扩展 A9）。

三条断言（docs/design.md 第 7 节）：
1. 禁用列不得进入模型输入（按列名 + 关键词双查）；
2. 同一实体 `(公司名称, 职位, 地区)` 不得跨切分；
3. 标签必须与月薪阈值口径一致（防止手改标签/口径漂移）。

数据没有时间字段，原计划的「特征时间 ≤ 预测时点」断言不适用：
任务书扩展项允许「实体不跨切分」作为防泄漏证据，理由见 docs/adr/0001-split.md。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

# 薪资/标签派生列的关键词：用来抓住「换个名字混进来」的列（如 average_salary）
BANNED_NAME_PATTERNS: tuple[str, ...] = (
    "薪酬",
    "薪水",
    "最低",
    "最高",
    "平均",
    "结转",
    "salary",
    "income",
    "wage",
    "bonus",
    "pay",
)


class SchemaError(RuntimeError):
    """数据形状不符合契约（列缺失、类型不符等）。"""


class LeakageError(RuntimeError):
    """防泄漏断言失败：禁用列进输入、实体跨切分、标签口径不一致。"""

    def __init__(
        self,
        rule: str,
        detail: str,
        *,
        columns: Sequence[str] | None = None,
        rows: Sequence[object] | None = None,
    ) -> None:
        self.rule = rule
        self.columns: list[str] = [str(c) for c in (columns or [])]
        self.rows: list[object] = list(rows or [])

        parts = [f"[{rule}] {detail}"]
        if self.columns:
            parts.append(f"列={self.columns}")
        if self.rows:
            parts.append(f"样例={self.rows[:10]}")
        super().__init__("；".join(parts))


def assert_columns_present(df: pd.DataFrame, required: Sequence[str], *, what: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{what} 缺少列 {missing}；实际列 {list(df.columns)}")


def assert_no_banned_features(
    feature_names: Sequence[str],
    banned_names: Sequence[str],
    *,
    patterns: Sequence[str] = BANNED_NAME_PATTERNS,
) -> None:
    """禁用列 / 薪资派生列不得出现在模型输入清单里。"""
    banned = set(banned_names)
    offenders: list[str] = []
    for name in feature_names:
        lowered = str(name).lower()
        if name in banned or any(p.lower() in lowered for p in patterns):
            offenders.append(str(name))
    if offenders:
        raise LeakageError(
            "禁用列进输入",
            "以下列来自薪资/标签派生，不得作为模型输入",
            columns=offenders,
        )


def assert_entities_disjoint(
    splits: Mapping[str, pd.DataFrame],
    entity_keys: Sequence[str],
) -> None:
    """各切分之间实体键两两不相交。"""
    keyed: dict[str, set[tuple[str, ...]]] = {}
    for split_name, frame in splits.items():
        missing = [k for k in entity_keys if k not in frame.columns]
        if missing:
            raise SchemaError(f"切分 {split_name} 缺少实体键列 {missing}")
        values = frame[list(entity_keys)].astype("string").fillna("").to_numpy()
        keyed[split_name] = {tuple(row) for row in values}

    names = list(keyed)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = keyed[left] & keyed[right]
            if overlap:
                raise LeakageError(
                    "实体跨切分",
                    f"{left} 与 {right} 存在同一岗位实体",
                    columns=list(entity_keys),
                    rows=sorted(overlap),
                )


def assert_label_consistency(
    df: pd.DataFrame,
    threshold_cny: float,
    *,
    label_col: str = "high_salary",
    salary_col: str = "monthly_salary",
) -> None:
    """标签必须严格等于「月薪中位数 >= 阈值」，不允许手工改标签。

    先检查标签原始取值只能是 0/1，再用 astype 比较：
    否则 1.9 / 0.9 这类小数会被静默截断成 1 / 0，把脏标签放过去。
    """
    assert_columns_present(df, [label_col, salary_col], what="标签一致性检查")
    if df[salary_col].isna().any():
        bad_rows = df.index[df[salary_col].isna()].tolist()
        raise LeakageError(
            "标签口径",
            "存在缺失月薪的行，标签不可信",
            columns=[salary_col],
            rows=bad_rows,
        )

    raw_labels = df[label_col]
    invalid = raw_labels.isna() | ~raw_labels.isin([0, 1])
    if bool(invalid.any()):
        raise LeakageError(
            "标签口径",
            f"{label_col} 的取值只能为 0/1，出现非整数或缺失值",
            columns=[label_col],
            rows=df.index[invalid].tolist(),
        )

    expected = (df[salary_col].astype("float64") >= threshold_cny).astype("int8")
    actual = raw_labels.astype("int8")
    mismatch = expected != actual
    if bool(mismatch.any()):
        raise LeakageError(
            "标签口径",
            f"标签与「{salary_col} >= {threshold_cny:g}」不一致",
            columns=[label_col, salary_col],
            rows=df.index[mismatch].tolist(),
        )


# ---------------------------------------------------------------------------
# A9：用 pydantic 描述 features.yaml 与数据 schema（coerce=False：只校验，不转换）
# ---------------------------------------------------------------------------


class InputFieldSpec(BaseModel):
    """预测时点可得的原始字段；required 只表示「列必须存在」。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    dtype: str
    required: bool = True
    label: str | None = None
    allowed: list[str] | None = None
    note: str | None = None


class FeatureSpec(BaseModel):
    """build_features 的输出列，即真正进模型的列。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    source: str
    dtype: str
    label: str
    note: str | None = None


class BannedSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    reason: str


class SliceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source: str
    label: str | None = None
    note: str | None = None
    groups: dict[str, list[str]]


class FeaturesConfig(BaseModel):
    """features.yaml 的结构契约；extra="forbid" 让拼错的键当场报错。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    input_fields: list[InputFieldSpec]
    model_features: list[FeatureSpec]
    banned_features: list[BannedSpec]
    slices: dict[str, SliceSpec]


ALLOWED_DTYPES = {"string", "categorical", "int"}


def _duplicates(names: Sequence[str]) -> list[str]:
    return sorted({name for name in names if names.count(name) > 1})


def load_features_config(raw: Mapping[str, Any]) -> FeaturesConfig:
    try:
        config = FeaturesConfig.model_validate(raw)
    except ValidationError as exc:
        raise SchemaError(f"features.yaml 不符合 schema（检查键名/结构/类型）：{exc}") from exc

    bad_dtypes: list[str] = []
    for spec in config.input_fields:
        if spec.dtype not in ALLOWED_DTYPES:
            bad_dtypes.append(f"{spec.name}:{spec.dtype}")
    for feature in config.model_features:
        if feature.dtype not in ALLOWED_DTYPES:
            bad_dtypes.append(f"{feature.name}:{feature.dtype}")
    if bad_dtypes:
        raise SchemaError(
            f"features.yaml 的 dtype 非法：{bad_dtypes}；允许 {sorted(ALLOWED_DTYPES)}"
        )

    for section, names in (
        ("input_fields", [f.name for f in config.input_fields]),
        ("model_features", [f.name for f in config.model_features]),
        ("banned_features", [f.name for f in config.banned_features]),
    ):
        duplicates = _duplicates(names)
        if duplicates:
            raise SchemaError(f"features.yaml 的 {section} 有重复 name：{duplicates}")

    input_names = {f.name for f in config.input_fields}
    bad_sources = [
        f"{spec.name} -> {spec.source}"
        for spec in config.model_features
        if spec.source not in input_names
    ]
    if bad_sources:
        raise SchemaError(f"model_features 的 source 必须来自 input_fields：{bad_sources}")

    allowed_by_field = {f.name: set(f.allowed) for f in config.input_fields if f.allowed}
    for slice_name, slice_spec in config.slices.items():
        if slice_spec.source not in input_names:
            raise SchemaError(
                f"slices.{slice_name}.source={slice_spec.source} 不在 input_fields 中"
            )
        allowed = allowed_by_field.get(slice_spec.source)
        if allowed is None:
            continue
        grouped = {value for values in slice_spec.groups.values() for value in values}
        ungrouped = sorted(allowed - grouped)
        unknown = sorted(grouped - allowed)
        if ungrouped or unknown:
            raise SchemaError(
                f"slices.{slice_name} 未覆盖/越界 source={slice_spec.source} 的 allowed："
                f"未覆盖 {ungrouped}，越界 {unknown}"
            )
    return config


def _is_string_like(series: pd.Series) -> bool:
    non_null = series.dropna()
    if not len(non_null):
        return True
    return bool(non_null.map(lambda v: isinstance(v, str)).all())


def validate_frame(df: pd.DataFrame, config: FeaturesConfig) -> None:
    """按 features.yaml 的 input_fields 校验清洗后的数据。

    coerce=False：只检查，不做任何 astype 或填充；类型不对就抛 SchemaError。
    """
    for spec in config.input_fields:
        if spec.name not in df.columns:
            raise SchemaError(f"数据缺少输入列「{spec.name}」")
        if not spec.required and df[spec.name].isna().all():
            continue

        series = df[spec.name]
        if spec.dtype in ("string", "categorical") and not _is_string_like(series):
            bad = series.dropna()[~series.dropna().map(lambda v: isinstance(v, str))]
            raise SchemaError(
                f"列「{spec.name}」应为字符串，实际出现类型 "
                f"{sorted({type(v).__name__ for v in bad})[:5]}"
            )
        if spec.dtype == "int" and not pd.api.types.is_integer_dtype(series):
            raise SchemaError(f"列「{spec.name}」应为整数 dtype，实际为 {series.dtype}")

        if spec.allowed:
            allowed = set(spec.allowed)
            non_null = series.dropna()
            bad_values = non_null[~non_null.astype(str).isin(allowed)]
            if len(bad_values):
                sample = sorted(set(bad_values.astype(str)))[:5]
                raise SchemaError(
                    f"列「{spec.name}」出现允许集合外的值：{sample}；允许集合见 features.yaml"
                )


def validate_model_features(df: pd.DataFrame, config: FeaturesConfig) -> None:
    """build_features 的输出必须与 model_features 名称、顺序、类型完全一致。"""
    expected = [spec.name for spec in config.model_features]
    actual = [str(c) for c in df.columns]
    if actual != expected:
        raise SchemaError(f"模型输入列与 features.yaml 不一致：期望 {expected}，实际 {actual}")
    for spec in config.model_features:
        series = df[spec.name]
        if spec.dtype == "int" and not pd.api.types.is_integer_dtype(series):
            raise SchemaError(f"模型列「{spec.name}」应为整数 dtype，实际为 {series.dtype}")
        if spec.dtype in ("string", "categorical") and not _is_string_like(series):
            raise SchemaError(f"模型列「{spec.name}」应为字符串 dtype")
