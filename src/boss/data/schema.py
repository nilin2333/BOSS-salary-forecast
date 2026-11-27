"""A：数据集契约与防泄漏断言（任务 M4 + 扩展 A9）。

三条断言（docs/design.md 第 7 节）：
1. 禁用列不得进入模型输入（按列名 + 关键词双查）；
2. 同一实体 `(公司名称, 职位, 地区)` 不得跨切分；
3. 标签必须与月薪阈值口径一致（防止手改标签/口径漂移）。

数据没有时间字段，原计划的「特征时间 ≤ 预测时点」断言不适用，理由见 docs/adr/0001-split.md。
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
        parts = [f"[{rule}] {detail}"]
        if columns:
            parts.append(f"列={list(columns)}")
        if rows:
            sample = list(rows)[:10]
            parts.append(f"样例={sample}")
        super().__init__("；".join(parts))
        self.rule = rule


def assert_columns_present(
    df: pd.DataFrame, required: Sequence[str], *, what: str
) -> None:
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
    """标签必须严格等于「月薪中位数 >= 阈值」，不允许手工改标签。"""
    assert_columns_present(df, [label_col, salary_col], what="标签一致性检查")
    if df[salary_col].isna().any():
        bad_rows = df.index[df[salary_col].isna()].tolist()
        raise LeakageError(
            "标签口径",
            "存在缺失月薪的行，标签不可信",
            columns=[salary_col],
            rows=bad_rows,
        )

    expected = (df[salary_col].astype("float64") >= threshold_cny).astype("int8")
    actual = df[label_col].astype("int8")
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


class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    source: str | None = None
    dtype: str
    required: bool = True
    label: str | None = None
    allowed: list[str] | None = None
    note: str | None = None


class BannedSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    reason: str


class SliceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    label: str | None = None
    note: str | None = None
    groups: dict[str, list[str]]


class FeaturesConfig(BaseModel):
    """features.yaml 的结构契约；extra="forbid" 让拼错的键当场报错。"""

    model_config = ConfigDict(extra="forbid")

    model_features: list[FeatureSpec]
    banned_features: list[BannedSpec]
    slices: dict[str, SliceSpec]


ALLOWED_DTYPES = {"string", "categorical", "int"}


def load_features_config(raw: Mapping[str, Any]) -> FeaturesConfig:
    try:
        config = FeaturesConfig.model_validate(raw)
    except ValidationError as exc:
        raise SchemaError(
            f"features.yaml 不符合 schema（检查键名/结构）：{exc}"
        ) from exc

    bad_dtypes = [
        f.name for f in config.model_features if f.dtype not in ALLOWED_DTYPES
    ]
    if bad_dtypes:
        raise SchemaError(
            f"features.yaml 的 dtype 非法：{bad_dtypes}；允许 {sorted(ALLOWED_DTYPES)}"
        )

    names = [f.name for f in config.model_features]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SchemaError(f"features.yaml 的 model_features 有重复 name：{duplicates}")
    return config


def validate_frame(
    df: pd.DataFrame,
    config: FeaturesConfig,
    *,
    allow_missing_optional: bool = False,
) -> None:
    """按 features.yaml 校验数据：列存在、dtype 相符、分类值在 allowed 内。

    coerce=False：只检查，不做任何 astype 或填充；类型不对就抛 SchemaError。
    """
    for spec in config.model_features:
        source = spec.source or spec.name
        if source not in df.columns:
            if spec.required or not allow_missing_optional:
                raise SchemaError(
                    f"数据缺少特征列「{source}」（features.yaml 的 {spec.name}）"
                )
            continue

        series = df[source]
        non_null = series.dropna()

        if spec.dtype in ("string", "categorical") and len(non_null):
            bad_type = non_null[~non_null.map(lambda v: isinstance(v, str))]
            if len(bad_type):
                raise SchemaError(
                    f"列「{source}」应为字符串，实际出现类型 {sorted({type(v).__name__ for v in bad_type})[:5]}"
                )
        elif spec.dtype == "int" and not pd.api.types.is_integer_dtype(series):
            raise SchemaError(f"列「{source}」应为整数 dtype，实际为 {series.dtype}")

        if spec.allowed and len(non_null):
            allowed = set(spec.allowed)
            bad_values = non_null[~non_null.astype(str).isin(allowed)]
            if len(bad_values):
                sample = sorted(set(bad_values.astype(str)))[:5]
                raise SchemaError(
                    f"列「{source}」出现允许集合外的值：{sample}；允许集合见 features.yaml"
                )
